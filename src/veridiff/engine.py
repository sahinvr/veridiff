"""3-layer hybrid hallucination verification engine and ``verify()`` Python SDK."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Protocol

from veridiff.decompose import decompose_claims
from veridiff.ingest import SourceInput, ingest_sources
from veridiff.layers.llm_judge import (
    HttpLlmJudge,
    LlmJudgeConfig,
    LlmJudgeProtocol,
    redact_pii_text,
)
from veridiff.layers.nli_onnx import OnnxNliScorer, _needs_context, get_peak_rss_mb
from veridiff.layers.numeric import check_numeric_consistency
from veridiff.retrieve import BM25Retriever
from veridiff.schemas import (
    ClaimResult,
    DecomposeMode,
    EvidenceSpan,
    LayerSignals,
    NliProbabilities,
    NumericSignal,
    RetrievalMode,
    Verdict,
    VerificationConfig,
    VerificationReport,
)

DEFAULT_BM25_REL_FLOOR = 0.35


class NliScorerProtocol(Protocol):
    """Protocol implemented by ``OnnxNliScorer`` or deterministic test doubles."""

    @property
    def model_id(self) -> str:
        """Identifier of the backing NLI model."""
        ...

    def score_claim_spans(
        self,
        claim_text: str,
        evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
        *,
        context_prefix: str | None = None,
        use_context: bool | None = None,
    ) -> tuple[NliProbabilities, ...]:
        """Score a claim against every retrieved evidence span."""
        ...


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Outcome of the 3-zone calibration gate before optional Layer 3 escalation."""

    verdict: Verdict
    confidence: float
    should_escalate: bool
    reason: str


def _select_most_decisive(
    span_probs: Sequence[NliProbabilities],
) -> tuple[NliProbabilities, int]:
    best_idx = 0
    best_decisive = -1.0
    for idx, probs in enumerate(span_probs):
        decisive = max(probs.entailment, probs.contradiction)
        if decisive > best_decisive:
            best_decisive = decisive
            best_idx = idx
    return span_probs[best_idx], best_idx


def _has_conflicting_spans(span_probs: Sequence[NliProbabilities], tau_low: float) -> bool:
    if len(span_probs) < 2:
        return False
    return any(
        i != j and p_i.entailment >= tau_low and p_j.contradiction >= tau_low
        for i, p_i in enumerate(span_probs)
        for j, p_j in enumerate(span_probs)
    )


def decide_claim_verdict(
    numeric: NumericSignal,
    nli_probs: NliProbabilities | None,
    config: VerificationConfig,
    *,
    span_probs: Sequence[NliProbabilities] = (),
) -> GateDecision:
    """Apply the locked 3-zone calibration gate combining Layer 1 and Layer 2 signals."""
    if nli_probs is None:
        return GateDecision(
            verdict=Verdict.UNSUPPORTED,
            confidence=0.5,
            should_escalate=False,
            reason="no_evidence",
        )

    has_numeric_conflict = bool(numeric.conflicting_pairs)
    has_numeric_risk = numeric.mismatch_detected
    has_span_conflict = _has_conflicting_spans(span_probs, config.tau_low)

    ent = nli_probs.entailment
    neu = nli_probs.neutral
    con = nli_probs.contradiction

    # Zone 1: high-confidence local resolution when signals agree.
    if ent >= config.tau_high and not has_numeric_risk and not has_span_conflict:
        return GateDecision(
            verdict=Verdict.SUPPORTED,
            confidence=ent,
            should_escalate=False,
            reason="high_confidence_entailment",
        )
    if con >= config.tau_high and not has_span_conflict:
        return GateDecision(
            verdict=Verdict.CONTRADICTED,
            confidence=con,
            should_escalate=False,
            reason="high_confidence_contradiction",
        )

    # Zone 2: clearly ungrounded low-signal neutral (no numeric or span conflict).
    if max(ent, con) < config.tau_low and not has_numeric_conflict and not has_span_conflict:
        return GateDecision(
            verdict=Verdict.UNSUPPORTED,
            confidence=neu,
            should_escalate=False,
            reason="low_signal_neutral",
        )

    # Zone 3: gray zone (ambiguous NLI, numeric risk, or conflicting evidence spans).
    if has_numeric_conflict and not has_span_conflict and con >= config.tau_low:
        return GateDecision(
            verdict=Verdict.CONTRADICTED,
            confidence=max(con, 0.5),
            should_escalate=True,
            reason="gray_zone_numeric_conflict",
        )

    conservative_conf = min(1.0, max(0.0, max(neu, 1.0 - max(ent, con))))
    return GateDecision(
        verdict=Verdict.UNSUPPORTED,
        confidence=conservative_conf,
        should_escalate=True,
        reason="gray_zone_ambiguous",
    )


class VerificationEngine:
    """Orchestrates ingestion, decomposition, retrieval, Layers 1-2, and optional Layer 3."""

    def __init__(
        self,
        config: VerificationConfig | None = None,
        *,
        nli_scorer: NliScorerProtocol | None = None,
        llm_judge: LlmJudgeProtocol | None = None,
        llm_config: LlmJudgeConfig | None = None,
        cache_dir: Path | None = None,
        model_dir: Path | None = None,
        local_files_only: bool = False,
        strict_ram_guard: bool = False,
        fallback_on_llm_error: bool = False,
    ) -> None:
        self._config = config if config is not None else VerificationConfig()

        if self._config.decompose_mode is DecomposeMode.LLM:
            raise NotImplementedError(
                "decompose_mode='llm' is scheduled for v0.2.2; use 'deterministic' in v0.1."
            )
        if self._config.retrieval_mode is RetrievalMode.HYBRID:
            raise NotImplementedError(
                "retrieval_mode='hybrid' is scheduled for v0.2.2; use 'bm25' in v0.1."
            )
        if self._config.enable_llm_judge and llm_judge is None and llm_config is None:
            raise ValueError(
                "enable_llm_judge=True requires either llm_judge or llm_config to be provided."
            )

        self._cache_dir = cache_dir
        self._model_dir = model_dir
        self._local_files_only = local_files_only
        self._strict_ram_guard = strict_ram_guard
        self._fallback_on_llm_error = fallback_on_llm_error

        self._nli_scorer: NliScorerProtocol | None = nli_scorer
        self._owns_nli_scorer = False

        # Strictly honor privacy contract: never instantiate Layer 3 when disabled.
        self._llm_judge: LlmJudgeProtocol | None = None
        self._owns_llm_judge = False
        if self._config.enable_llm_judge:
            if llm_judge is not None:
                self._llm_judge = llm_judge
            elif llm_config is not None:
                self._llm_judge = HttpLlmJudge(
                    llm_config,
                    redact_pii=self._config.redact_pii,
                )
                self._owns_llm_judge = True

    def _get_nli_scorer(self) -> NliScorerProtocol:
        if self._nli_scorer is None:
            self._nli_scorer = OnnxNliScorer(
                language=self._config.language,
                cache_dir=self._cache_dir,
                model_dir=self._model_dir,
                local_files_only=self._local_files_only,
                max_ram_mb=self._config.max_ram_mb,
                strict_ram_guard=self._strict_ram_guard,
            )
            self._owns_nli_scorer = True
        return self._nli_scorer

    def verify(
        self,
        answer: str,
        sources: SourceInput,
        *,
        split_clauses: bool = True,
        include_context: bool = True,
        chunk_size: int = 600,
        chunk_overlap: int = 80,
        report_id: str | None = None,
    ) -> VerificationReport:
        """Verify ``answer`` against ``sources`` and return a strict ``VerificationReport``."""
        run_start = time.perf_counter()

        chunks = ingest_sources(
            sources,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        claims = decompose_claims(
            answer,
            include_context=include_context,
            split_clauses=split_clauses,
        )
        if not claims:
            total_ms = (time.perf_counter() - run_start) * 1000.0
            return VerificationReport.from_claims(
                (),
                config=self._config,
                total_latency_ms=round(total_ms, 3),
                peak_ram_mb=round(get_peak_rss_mb(), 2),
                estimated_cost_usd=0.0,
                report_id=report_id,
            )

        retriever = BM25Retriever(chunks)
        claim_results: list[ClaimResult] = []
        total_cost_usd = 0.0

        for claim in claims:
            claim_start = time.perf_counter()
            ret_ctx = (
                claim.context_prefix if (include_context and _needs_context(claim.text)) else None
            )
            spans = retriever.retrieve(
                claim.text,
                top_k=self._config.top_k,
                context_prefix=ret_ctx,
            )
            if spans and spans[0].retrieval_score > 0.0:
                min_score = spans[0].retrieval_score * DEFAULT_BM25_REL_FLOOR
                spans = tuple(s for s in spans if s.retrieval_score >= min_score) or (spans[0],)
            numeric_signal = check_numeric_consistency(claim.text, spans)

            span_probs: tuple[NliProbabilities, ...] = ()
            best_nli: NliProbabilities | None = None
            nli_model_id: str | None = None
            if spans:
                scorer = self._get_nli_scorer()
                span_probs = scorer.score_claim_spans(
                    claim.text,
                    spans,
                    context_prefix=claim.context_prefix if include_context else None,
                )
                best_nli, _ = _select_most_decisive(span_probs)
                nli_model_id = scorer.model_id

            decision = decide_claim_verdict(
                numeric_signal,
                best_nli,
                self._config,
                span_probs=span_probs,
            )

            verdict = decision.verdict
            confidence = decision.confidence
            gate_reason = decision.reason
            llm_escalated = False
            llm_model: str | None = None
            llm_rationale: str | None = None

            if (
                decision.should_escalate
                and self._config.enable_llm_judge
                and self._llm_judge is not None
            ):
                judge_claim = claim.text
                judge_evidence = [span.text for span in spans]
                judge_ctx = claim.context_prefix if include_context else None
                judge_num_note = numeric_signal.note
                if self._config.redact_pii:
                    # Enforce PII redaction for both built-in and custom injected judges.
                    judge_claim = redact_pii_text(judge_claim)
                    judge_evidence = [redact_pii_text(ev) for ev in judge_evidence]
                    if judge_ctx is not None:
                        judge_ctx = redact_pii_text(judge_ctx)
                    if judge_num_note is not None:
                        judge_num_note = check_numeric_consistency(judge_claim, judge_evidence).note

                try:
                    judge_decision = self._llm_judge.judge(
                        judge_claim,
                        judge_evidence,
                        context_prefix=judge_ctx,
                        numeric_note=judge_num_note,
                        nli_probs=best_nli,
                    )
                except (RuntimeError, ValueError):
                    if not self._fallback_on_llm_error:
                        raise
                    gate_reason = "llm_fallback_on_error"
                else:
                    verdict = judge_decision.verdict
                    confidence = judge_decision.confidence
                    llm_escalated = True
                    llm_model = judge_decision.model
                    llm_rationale = judge_decision.rationale
                    total_cost_usd += judge_decision.estimated_cost_usd

            claim_ms = (time.perf_counter() - claim_start) * 1000.0
            claim_results.append(
                ClaimResult(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    context_prefix=claim.context_prefix,
                    verdict=verdict,
                    confidence=confidence,
                    evidence_spans=spans,
                    signals=LayerSignals(
                        numeric=numeric_signal,
                        nli_probs=best_nli,
                        nli_model=nli_model_id,
                        gate_reason=gate_reason,
                        llm_escalated=llm_escalated,
                        llm_model=llm_model,
                        llm_rationale=llm_rationale,
                    ),
                    latency_ms=round(claim_ms, 3),
                )
            )

        total_ms = (time.perf_counter() - run_start) * 1000.0
        return VerificationReport.from_claims(
            claim_results,
            config=self._config,
            total_latency_ms=round(total_ms, 3),
            peak_ram_mb=round(get_peak_rss_mb(), 2),
            estimated_cost_usd=round(total_cost_usd, 8),
            report_id=report_id,
        )

    def close(self) -> None:
        """Close any ONNX scorer or HTTP client instances owned by this engine."""
        if self._owns_nli_scorer and isinstance(self._nli_scorer, OnnxNliScorer):
            self._nli_scorer.close()
            self._nli_scorer = None
        if self._owns_llm_judge and isinstance(self._llm_judge, HttpLlmJudge):
            self._llm_judge.close()
            self._llm_judge = None

    def __enter__(self) -> VerificationEngine:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


def verify(
    answer: str,
    sources: SourceInput,
    *,
    config: VerificationConfig | None = None,
    nli_scorer: NliScorerProtocol | None = None,
    llm_judge: LlmJudgeProtocol | None = None,
    llm_config: LlmJudgeConfig | None = None,
    cache_dir: Path | None = None,
    model_dir: Path | None = None,
    local_files_only: bool = False,
    strict_ram_guard: bool = False,
    fallback_on_llm_error: bool = False,
    split_clauses: bool = True,
    include_context: bool = True,
    chunk_size: int = 600,
    chunk_overlap: int = 80,
    report_id: str | None = None,
) -> VerificationReport:
    """Verify an AI output against source documents using VeriDiff's 3-layer pipeline."""
    with VerificationEngine(
        config=config,
        nli_scorer=nli_scorer,
        llm_judge=llm_judge,
        llm_config=llm_config,
        cache_dir=cache_dir,
        model_dir=model_dir,
        local_files_only=local_files_only,
        strict_ram_guard=strict_ram_guard,
        fallback_on_llm_error=fallback_on_llm_error,
    ) as engine:
        return engine.verify(
            answer,
            sources,
            split_clauses=split_clauses,
            include_context=include_context,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            report_id=report_id,
        )
