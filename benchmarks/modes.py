"""Ablation mode runners across VeriDiff's 5-way evaluation matrix."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from benchmarks.datasets import BenchmarkCase
from benchmarks.metrics import (
    ClassificationMetrics,
    align_ragtruth_claims,
    compute_binary_metrics,
    estimate_cost_per_1k_claims,
    percentile,
)
from veridiff.decompose import decompose_claims
from veridiff.engine import (
    DEFAULT_BM25_REL_FLOOR,
    NliScorerProtocol,
    _has_conflicting_spans,
    _select_most_decisive,
    decide_claim_verdict,
)
from veridiff.ingest import ingest_text
from veridiff.layers.llm_judge import LlmJudgeProtocol
from veridiff.layers.nli_onnx import _needs_context, get_peak_rss_mb
from veridiff.layers.numeric import check_numeric_consistency
from veridiff.retrieve import BM25Retriever
from veridiff.schemas import (
    LanguageProfile,
    NumericSignal,
    Verdict,
    VerificationConfig,
)

ModeName = Literal[
    "bm25_only", "layer1_only", "layer2_only", "local_hybrid", "full_hybrid", "llm_only"
]


@dataclass(frozen=True, slots=True)
class ClaimPrediction:
    """Single claim prediction emitted during benchmark evaluation."""

    case_id: str
    task_type: str
    claim_id: str
    claim_text: str
    evidence_text: str
    gold_hallucinated: int
    pred_hallucinated: int
    hallucination_prob: float
    strict_pred_hallucinated: int
    strict_hallucination_prob: float
    verdict: Verdict
    escalated: bool
    gate_reason: str
    numeric_mismatch: bool
    numeric_conflict: bool
    num_evidence_spans: int
    latency_ms: float


@dataclass(frozen=True, slots=True)
class ResponsePrediction:
    """Response-level aggregated prediction emitted during benchmark evaluation."""

    case_id: str
    task_type: str
    gold_hallucinated: int
    pred_hallucinated: int
    hallucination_prob: float
    strict_pred_hallucinated: int
    strict_hallucination_prob: float
    actual_verdict: Verdict
    expected_verdict: Verdict | None
    escalated: bool
    latency_ms: float


@dataclass(frozen=True, slots=True)
class ModeResult:
    """Full metrics snapshot for a single ablation mode on one dataset."""

    mode: ModeName
    dataset: str
    total_responses: int
    total_claims: int
    response_metrics: ClassificationMetrics
    claim_metrics: ClassificationMetrics | None
    strict_response_metrics: ClassificationMetrics
    strict_claim_metrics: ClassificationMetrics | None
    verdict_accuracy_3class: float | None
    p50_latency_ms: float
    p95_latency_ms: float
    peak_ram_mb: float
    escalation_rate: float
    cost_per_1k_claims_usd: float
    cost_is_projected: bool
    response_predictions: tuple[ResponsePrediction, ...]
    claim_predictions: tuple[ClaimPrediction, ...]
    input_tokens: int = 0
    output_tokens: int = 0
    actual_total_cost_usd: float = 0.0


def _judge_to_probs(verdict: Verdict, confidence: float) -> tuple[int, float, int, float]:
    conf = max(0.0, min(1.0, float(confidence)))
    pred_h = 1 if verdict is Verdict.CONTRADICTED else 0
    if verdict is Verdict.CONTRADICTED:
        prob_h = conf
    elif verdict is Verdict.SUPPORTED:
        prob_h = 1.0 - conf
    else:
        prob_h = 0.5 * conf
    strict_pred = 0 if verdict is Verdict.SUPPORTED else 1
    strict_prob = (1.0 - conf) if verdict is Verdict.SUPPORTED else conf
    return pred_h, prob_h, strict_pred, strict_prob


def _aggregate_verdict(verdicts: Sequence[Verdict]) -> Verdict:
    if not verdicts:
        return Verdict.UNSUPPORTED
    if any(v is Verdict.CONTRADICTED for v in verdicts):
        return Verdict.CONTRADICTED
    if all(v is Verdict.SUPPORTED for v in verdicts):
        return Verdict.SUPPORTED
    return Verdict.UNSUPPORTED


def evaluate_mode(
    cases: Sequence[BenchmarkCase],
    *,
    mode: ModeName,
    dataset_name: str,
    nli_scorer: NliScorerProtocol | None = None,
    llm_judge: LlmJudgeProtocol | None = None,
    language: LanguageProfile = LanguageProfile.EN,
    tau_low: float | None = None,
    tau_high: float | None = None,
    bm25_threshold: float = 3.0,
    top_k: int = 3,
    bm25_rel_floor: float = DEFAULT_BM25_REL_FLOOR,
    sentence_window: bool = False,
    selective_bm25_context: bool = True,
) -> ModeResult:
    """Run one ablation mode over ``cases`` computing both primary and strict triage metrics."""
    config = VerificationConfig.for_profile(
        language,
        top_k=top_k,
        tau_low=tau_low,
        tau_high=tau_high,
        enable_llm_judge=False,
    )
    eff_tau_low = config.tau_low
    empty_numeric = NumericSignal()
    has_claim_gold = any(bool(c.hallucination_spans) for c in cases)
    has_expected_verdicts = any(c.expected_verdict is not None for c in cases)

    resp_preds: list[ResponsePrediction] = []
    claim_preds: list[ClaimPrediction] = []
    resp_latencies: list[float] = []
    total_claims = 0
    escalated_claims = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_actual_cost_usd = 0.0

    for case in cases:
        t0 = time.perf_counter()
        chunks = ingest_text(case.source, source_id=case.case_id)
        claims = decompose_claims(case.answer, include_context=True, split_clauses=True)
        retriever = BM25Retriever(chunks)

        if has_claim_gold:
            gold_claim_labels = align_ragtruth_claims(claims, case.hallucination_spans)
        else:
            gold_claim_labels = tuple(1 if case.hallucinated else 0 for _ in claims)

        case_primary_preds: list[int] = []
        case_primary_probs: list[float] = []
        case_strict_preds: list[int] = []
        case_strict_probs: list[float] = []
        case_verdicts: list[Verdict] = []
        case_escalated = False

        for claim, gold_c in zip(claims, gold_claim_labels, strict=True):
            ct0 = time.perf_counter()
            ctx_for_ret = (
                claim.context_prefix
                if (not selective_bm25_context or _needs_context(claim.text))
                else None
            )

            spans = retriever.retrieve(claim.text, top_k=top_k, context_prefix=ctx_for_ret)
            if bm25_rel_floor > 0.0 and spans and spans[0].retrieval_score > 0.0:
                min_score = spans[0].retrieval_score * bm25_rel_floor
                spans = tuple(s for s in spans if s.retrieval_score >= min_score) or (spans[0],)

            evidence_text = spans[0].text if spans else ""
            numeric = check_numeric_consistency(claim.text, spans)

            if mode == "bm25_only":
                top_s = spans[0].retrieval_score if spans else 0.0
                pred_h = 1 if top_s < bm25_threshold else 0
                prob_h = 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, top_s - bm25_threshold))))
                strict_pred = pred_h
                strict_prob = prob_h
                verdict = Verdict.UNSUPPORTED if pred_h == 1 else Verdict.SUPPORTED
                escalated = False
                gate_reason = "bm25_threshold"
            elif mode == "layer1_only":
                pred_h = 1 if numeric.mismatch_detected else 0
                prob_h = (
                    0.85
                    if numeric.conflicting_pairs
                    else (0.65 if numeric.mismatch_detected else 0.15)
                )
                strict_pred = pred_h
                strict_prob = prob_h
                verdict = (
                    Verdict.CONTRADICTED
                    if numeric.conflicting_pairs
                    else (Verdict.UNSUPPORTED if numeric.mismatch_detected else Verdict.SUPPORTED)
                )
                escalated = False
                gate_reason = "layer1_only"
            elif mode == "llm_only":
                if llm_judge is None:
                    raise ValueError("Mode 'llm_only' requires an llm_judge.")
                if spans:
                    span_texts = tuple(s.text for s in spans)
                    judge_dec = llm_judge.judge(
                        claim.text,
                        span_texts,
                        context_prefix=claim.context_prefix,
                    )
                    verdict = judge_dec.verdict
                    pred_h, prob_h, strict_pred, strict_prob = _judge_to_probs(
                        verdict, judge_dec.confidence
                    )
                    total_input_tokens += judge_dec.input_tokens
                    total_output_tokens += judge_dec.output_tokens
                    total_actual_cost_usd += judge_dec.estimated_cost_usd
                    escalated = True
                    gate_reason = "llm_only"
                    evidence_text = span_texts[0]
                else:
                    verdict = Verdict.UNSUPPORTED
                    pred_h = 0
                    prob_h = 0.15
                    strict_pred = 1
                    strict_prob = 0.65
                    escalated = False
                    gate_reason = "no_evidence"
            else:
                if nli_scorer is None:
                    raise ValueError(f"Mode '{mode}' requires an nli_scorer.")
                span_inputs = _maybe_window_spans(claim.text, spans, enabled=sentence_window)
                if span_inputs:
                    span_probs = nli_scorer.score_claim_spans(
                        claim.text,
                        span_inputs,
                        context_prefix=claim.context_prefix,
                    )
                    best_nli, best_idx = _select_most_decisive(span_probs)
                    evidence_text = span_inputs[best_idx]
                else:
                    span_probs = ()
                    best_nli = None

                sig = empty_numeric if mode == "layer2_only" else numeric
                decision = decide_claim_verdict(sig, best_nli, config, span_probs=span_probs)
                verdict = decision.verdict
                escalated = decision.should_escalate if mode == "full_hybrid" else False
                gate_reason = decision.reason

                if mode == "full_hybrid" and escalated and llm_judge is not None and span_inputs:
                    judge_dec = llm_judge.judge(
                        claim.text,
                        span_inputs,
                        context_prefix=claim.context_prefix,
                        numeric_note=numeric.note,
                        nli_probs=best_nli,
                    )
                    verdict = judge_dec.verdict
                    pred_h, prob_h, strict_pred, strict_prob = _judge_to_probs(
                        verdict, judge_dec.confidence
                    )
                    total_input_tokens += judge_dec.input_tokens
                    total_output_tokens += judge_dec.output_tokens
                    total_actual_cost_usd += judge_dec.estimated_cost_usd
                    gate_reason = f"llm_escalated:{decision.reason}"
                else:
                    # Strict grounding triage operating point (flags any non-SUPPORTED claim).
                    strict_pred = 0 if verdict is Verdict.SUPPORTED else 1
                    if best_nli is not None:
                        strict_prob = max(0.0, min(1.0, 1.0 - best_nli.entailment))
                        if mode != "layer2_only" and numeric.conflicting_pairs:
                            strict_prob = max(strict_prob, 0.85)
                        if _has_conflicting_spans(span_probs, eff_tau_low):
                            strict_prob = max(strict_prob, 0.55)
                    else:
                        strict_prob = 0.65

                    # Primary balanced operating point (contradiction + Layer 1 numeric conflict).
                    has_num_conflict = (mode != "layer2_only") and bool(numeric.conflicting_pairs)
                    pred_h = 1 if (verdict is Verdict.CONTRADICTED or has_num_conflict) else 0
                    if best_nli is not None:
                        prob_h = max(best_nli.contradiction, 0.85 if has_num_conflict else 0.0)
                    else:
                        prob_h = 0.85 if has_num_conflict else 0.15

            clat_ms = (time.perf_counter() - ct0) * 1000.0
            total_claims += 1
            if escalated:
                escalated_claims += 1
                case_escalated = True

            case_primary_preds.append(pred_h)
            case_primary_probs.append(prob_h)
            case_strict_preds.append(strict_pred)
            case_strict_probs.append(strict_prob)
            case_verdicts.append(verdict)
            claim_preds.append(
                ClaimPrediction(
                    case_id=case.case_id,
                    task_type=case.task_type,
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    evidence_text=evidence_text,
                    gold_hallucinated=gold_c,
                    pred_hallucinated=pred_h,
                    hallucination_prob=round(prob_h, 6),
                    strict_pred_hallucinated=strict_pred,
                    strict_hallucination_prob=round(strict_prob, 6),
                    verdict=verdict,
                    escalated=escalated,
                    gate_reason=gate_reason,
                    numeric_mismatch=numeric.mismatch_detected,
                    numeric_conflict=bool(numeric.conflicting_pairs),
                    num_evidence_spans=len(spans),
                    latency_ms=round(clat_ms, 3),
                )
            )

        lat_ms = (time.perf_counter() - t0) * 1000.0
        resp_latencies.append(lat_ms)
        resp_preds.append(
            ResponsePrediction(
                case_id=case.case_id,
                task_type=case.task_type,
                gold_hallucinated=1 if case.hallucinated else 0,
                pred_hallucinated=1 if any(p == 1 for p in case_primary_preds) else 0,
                hallucination_prob=round(max(case_primary_probs) if case_primary_probs else 0.0, 6),
                strict_pred_hallucinated=1 if any(p == 1 for p in case_strict_preds) else 0,
                strict_hallucination_prob=round(
                    max(case_strict_probs) if case_strict_probs else 0.5, 6
                ),
                actual_verdict=_aggregate_verdict(case_verdicts),
                expected_verdict=case.expected_verdict,
                escalated=case_escalated,
                latency_ms=round(lat_ms, 3),
            )
        )

    resp_metrics = compute_binary_metrics(
        [r.gold_hallucinated for r in resp_preds],
        [r.pred_hallucinated for r in resp_preds],
        [r.hallucination_prob for r in resp_preds],
    )
    strict_resp_metrics = compute_binary_metrics(
        [r.gold_hallucinated for r in resp_preds],
        [r.strict_pred_hallucinated for r in resp_preds],
        [r.strict_hallucination_prob for r in resp_preds],
    )
    claim_metrics = (
        compute_binary_metrics(
            [c.gold_hallucinated for c in claim_preds],
            [c.pred_hallucinated for c in claim_preds],
            [c.hallucination_prob for c in claim_preds],
        )
        if has_claim_gold
        else None
    )
    strict_claim_metrics = (
        compute_binary_metrics(
            [c.gold_hallucinated for c in claim_preds],
            [c.strict_pred_hallucinated for c in claim_preds],
            [c.strict_hallucination_prob for c in claim_preds],
        )
        if has_claim_gold
        else None
    )

    verdict_acc: float | None = None
    if has_expected_verdicts:
        labeled = [r for r in resp_preds if r.expected_verdict is not None]
        if labeled:
            correct = sum(1 for r in labeled if r.actual_verdict is r.expected_verdict)
            verdict_acc = round(correct / len(labeled), 6)

    esc_rate = (escalated_claims / total_claims) if total_claims > 0 else 0.0
    is_live_llm = mode in {"full_hybrid", "llm_only"} and llm_judge is not None
    if is_live_llm:
        cost_1k = (
            round((total_actual_cost_usd / total_claims) * 1000.0, 4) if total_claims > 0 else 0.0
        )
        cost_is_projected = False
    elif mode == "full_hybrid":
        cost_1k = estimate_cost_per_1k_claims(esc_rate)
        cost_is_projected = True
    else:
        cost_1k = 0.0
        cost_is_projected = False

    return ModeResult(
        mode=mode,
        dataset=dataset_name,
        total_responses=len(resp_preds),
        total_claims=total_claims,
        response_metrics=resp_metrics,
        claim_metrics=claim_metrics,
        strict_response_metrics=strict_resp_metrics,
        strict_claim_metrics=strict_claim_metrics,
        verdict_accuracy_3class=verdict_acc,
        p50_latency_ms=round(percentile(resp_latencies, 50.0), 2),
        p95_latency_ms=round(percentile(resp_latencies, 95.0), 2),
        peak_ram_mb=round(get_peak_rss_mb(), 2),
        escalation_rate=round(esc_rate, 6),
        cost_per_1k_claims_usd=cost_1k,
        cost_is_projected=cost_is_projected,
        response_predictions=tuple(resp_preds),
        claim_predictions=tuple(claim_preds),
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        actual_total_cost_usd=round(total_actual_cost_usd, 8),
    )


def _maybe_window_spans(
    claim_text: str,
    spans: Sequence[object],
    *,
    enabled: bool,
) -> tuple[str, ...]:
    from veridiff.schemas import EvidenceSpan

    texts = tuple(s.text if isinstance(s, EvidenceSpan) else str(s) for s in spans)
    if not enabled:
        return texts

    claim_tokens = set(re.findall(r"[0-9a-zçğıöşü]+", claim_text.lower()))
    windowed: list[str] = []
    for text in texts:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(sentences) <= 1:
            windowed.append(text)
            continue
        best_sent = max(
            sentences,
            key=lambda s: len(claim_tokens & set(re.findall(r"[0-9a-zçğıöşü]+", s.lower()))),
        )
        windowed.append(best_sent)
    return tuple(windowed)
