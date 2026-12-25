"""Offline deterministic tests for VeriDiff benchmark metrics, alignment, and leakage guards."""

from __future__ import annotations

import pytest
from benchmarks.datasets import load_ragtruth_dev, load_tr_field_dataset
from benchmarks.metrics import (
    align_ragtruth_claims,
    compute_auroc,
    compute_binary_metrics,
    compute_ece,
    estimate_cost_per_1k_claims,
    parse_ragtruth_spans,
)

from veridiff.constants import RESERVED_TEST_SEEDS
from veridiff.schemas import ExtractedClaim, Verdict


def test_auroc_ece_and_binary_metrics() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.35, 0.9]
    auroc = compute_auroc(labels, scores)
    assert auroc == pytest.approx(0.75)

    # Ties handled via average rank -> 0.5 for identical scores.
    assert compute_auroc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    # Single-class edge case returns None cleanly.
    assert compute_auroc([1, 1, 1], [0.2, 0.5, 0.9]) is None

    # Perfectly calibrated extremes -> ECE = 0.0.
    assert compute_ece([0, 1], [0.0, 1.0]) == pytest.approx(0.0)

    metrics = compute_binary_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.8, 0.9])
    assert metrics.tp == 2
    assert metrics.fp == 1
    assert metrics.tn == 1
    assert metrics.fn == 0
    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.auroc == pytest.approx(1.0)
    assert estimate_cost_per_1k_claims(0.0) == 0.0
    assert estimate_cost_per_1k_claims(1.0) > 0.0


def test_ragtruth_span_parsing_and_claim_alignment() -> None:
    spans = parse_ragtruth_spans('[{"start": 10, "end": 25, "label_type": "Evident Conflict"}]')
    assert spans == ((10, 25, "Evident Conflict"),)
    # Python-literal single-quoted fallback & invalid span filtering.
    assert parse_ragtruth_spans(
        "[{'start': 2, 'end': 8, 'label_type': 'Baseless Info'}, "
        "{'start': 10, 'end': 10}, {'start': True, 'end': 5}]"
    ) == ((2, 8, "Baseless Info"),)
    assert parse_ragtruth_spans("[]") == ()
    assert parse_ragtruth_spans(None) == ()

    claims = (
        ExtractedClaim(claim_id="c1", text="Safe.", start_char=0, end_char=5, sentence_index=0),
        ExtractedClaim(
            claim_id="c2", text="Conflict.", start_char=12, end_char=21, sentence_index=1
        ),
        ExtractedClaim(claim_id="c3", text="After.", start_char=30, end_char=36, sentence_index=2),
    )
    assert align_ragtruth_claims(claims, spans) == (0, 1, 0)


def test_dev_loader_blocks_reserved_test_seeds() -> None:
    for seed in sorted(RESERVED_TEST_SEEDS):
        with pytest.raises(ValueError, match="reserved"):
            load_ragtruth_dev(limit=10, seed=seed)


def test_tr_field_dataset_has_balanced_verdicts() -> None:
    cases = load_tr_field_dataset()
    assert len(cases) >= 25
    verdicts = {c.expected_verdict for c in cases}
    assert verdicts == {Verdict.SUPPORTED, Verdict.UNSUPPORTED, Verdict.CONTRADICTED}
    assert any(c.hallucinated for c in cases)
    assert any(not c.hallucinated for c in cases)


def test_tr_dev_and_field_datasets_are_strictly_disjoint() -> None:
    from pathlib import Path

    dev_path = Path(__file__).resolve().parent.parent / "benchmarks" / "data" / "tr_dev_12.jsonl"
    dev_cases = load_tr_field_dataset(dev_path)
    field_cases = load_tr_field_dataset()
    assert len(dev_cases) == 12
    assert {c.expected_verdict for c in dev_cases} == {
        Verdict.SUPPORTED,
        Verdict.UNSUPPORTED,
        Verdict.CONTRADICTED,
    }
    dev_ids = {c.case_id for c in dev_cases}
    field_ids = {c.case_id for c in field_cases}
    assert dev_ids.isdisjoint(field_ids)
    dev_answers = {c.answer.strip().lower() for c in dev_cases}
    field_answers = {c.answer.strip().lower() for c in field_cases}
    assert dev_answers.isdisjoint(field_answers)


def test_failure_taxonomy_and_dual_operating_points() -> None:
    from benchmarks.datasets import BenchmarkCase
    from benchmarks.modes import ClaimPrediction, evaluate_mode
    from benchmarks.run_benchmark import build_failure_taxonomy

    from veridiff.schemas import NliProbabilities

    class _StubNli:
        @property
        def model_id(self) -> str:
            return "bench-stub"

        def score_claim_spans(
            self,
            claim_text: str,
            evidence_spans: object,
            *,
            context_prefix: str | None = None,
            use_context: bool | None = None,
        ) -> tuple[NliProbabilities, ...]:
            assert isinstance(evidence_spans, (list, tuple))
            if "paraphrase" in claim_text:
                p = NliProbabilities(entailment=0.2, neutral=0.7, contradiction=0.1)
            else:
                p = NliProbabilities(entailment=0.92, neutral=0.05, contradiction=0.03)
            return tuple(p for _ in evidence_spans)

    cases = (
        BenchmarkCase(
            case_id="c1",
            dataset="synth",
            task_type="summary",
            source="Returns are valid for 14 days.",
            answer="This is a safe paraphrase of the returns policy.",
            hallucinated=False,
            expected_verdict=Verdict.UNSUPPORTED,
        ),
    )
    res = evaluate_mode(cases, mode="local_hybrid", dataset_name="synth", nli_scorer=_StubNli())
    # Primary (contradiction-based) treats neutral paraphrase as non-contradiction (TN),
    # whereas strict grounding triage flags non-SUPPORTED as hallucinated (FP).
    assert res.response_metrics.tn == 1
    assert res.strict_response_metrics.fp == 1
    assert res.verdict_accuracy_3class == pytest.approx(1.0)

    taxonomy = build_failure_taxonomy(
        {
            "ragtruth_test": (
                ClaimPrediction(
                    case_id="r1",
                    task_type="summary",
                    claim_id="c1",
                    claim_text="He sold 30 items.",
                    evidence_text="He sold 10 items.",
                    gold_hallucinated=1,
                    pred_hallucinated=0,
                    hallucination_prob=0.1,
                    strict_pred_hallucinated=1,
                    strict_hallucination_prob=0.8,
                    verdict=Verdict.UNSUPPORTED,
                    escalated=False,
                    gate_reason="gray_zone_ambiguous",
                    numeric_mismatch=True,
                    numeric_conflict=True,
                    num_evidence_spans=1,
                    latency_ms=5.0,
                ),
            ),
            "tr_field_28": (
                ClaimPrediction(
                    case_id="tr-1",
                    task_type="price",
                    claim_id="c1",
                    claim_text="Fiyat 100 TL.",
                    evidence_text="Fiyat 200 TL.",
                    gold_hallucinated=1,
                    pred_hallucinated=0,
                    hallucination_prob=0.2,
                    strict_pred_hallucinated=1,
                    strict_hallucination_prob=0.8,
                    verdict=Verdict.UNSUPPORTED,
                    escalated=False,
                    gate_reason="gray_zone_ambiguous",
                    numeric_mismatch=False,
                    numeric_conflict=False,
                    num_evidence_spans=1,
                    latency_ms=8.0,
                ),
            ),
        }
    )
    assert taxonomy["total_errors"] == 2
    assert taxonomy["categories"]["numeric_unit_or_rounding"]["false_negatives"] == 1
    assert taxonomy["categories"]["turkish_nli_boundary"]["false_negatives"] == 1


def test_judge_to_probs_and_live_llm_modes() -> None:
    from benchmarks.datasets import BenchmarkCase
    from benchmarks.modes import _judge_to_probs, evaluate_mode

    from veridiff.layers.llm_judge import LlmJudgeDecision
    from veridiff.schemas import NliProbabilities

    assert _judge_to_probs(Verdict.CONTRADICTED, 0.9) == pytest.approx((1, 0.9, 1, 0.9))
    assert _judge_to_probs(Verdict.SUPPORTED, 0.8) == pytest.approx((0, 0.2, 0, 0.2))
    assert _judge_to_probs(Verdict.UNSUPPORTED, 0.6) == pytest.approx((0, 0.3, 1, 0.6))
    # Out-of-range confidence is clamped cleanly to [0, 1].
    assert _judge_to_probs(Verdict.CONTRADICTED, 1.5) == (1, 1.0, 1, 1.0)
    assert _judge_to_probs(Verdict.SUPPORTED, -0.5) == (0, 1.0, 0, 1.0)

    class _GrayStubNli:
        @property
        def model_id(self) -> str:
            return "gray-bench-stub"

        def score_claim_spans(
            self,
            claim_text: str,
            evidence_spans: object,
            *,
            context_prefix: str | None = None,
            use_context: bool | None = None,
        ) -> tuple[NliProbabilities, ...]:
            assert isinstance(evidence_spans, (list, tuple))
            return tuple(
                NliProbabilities(entailment=0.40, neutral=0.35, contradiction=0.25)
                for _ in evidence_spans
            )

    class _StubJudge:
        def __init__(self) -> None:
            self.calls = 0

        def judge(
            self,
            claim_text: str,
            evidence_texts: object,
            *,
            context_prefix: str | None = None,
            numeric_note: str | None = None,
            nli_probs: NliProbabilities | None = None,
        ) -> LlmJudgeDecision:
            self.calls += 1
            verdict = Verdict.CONTRADICTED if "30 days" in claim_text else Verdict.SUPPORTED
            return LlmJudgeDecision(
                verdict=verdict,
                confidence=0.92,
                rationale="stubbed decision",
                model="stub-judge",
                estimated_cost_usd=0.0002,
                input_tokens=150,
                output_tokens=25,
            )

    cases = (
        BenchmarkCase(
            case_id="c1",
            dataset="synth",
            task_type="summary",
            source="Returns are valid for 14 days.",
            answer="Returns take 30 days.",
            hallucinated=True,
            expected_verdict=Verdict.CONTRADICTED,
        ),
        BenchmarkCase(
            case_id="c2",
            dataset="synth",
            task_type="summary",
            source="Shipping is free on all orders.",
            answer="Shipping is free on all orders.",
            hallucinated=False,
            expected_verdict=Verdict.SUPPORTED,
        ),
    )

    llm_judge = _StubJudge()
    llm_res = evaluate_mode(
        cases,
        mode="llm_only",
        dataset_name="synth",
        llm_judge=llm_judge,
    )
    assert llm_res.cost_is_projected is False
    assert llm_res.input_tokens == 300
    assert llm_res.output_tokens == 50
    assert llm_res.actual_total_cost_usd == pytest.approx(0.0004)
    assert llm_res.cost_per_1k_claims_usd == pytest.approx(0.2)
    assert llm_res.response_metrics.tp == 1
    assert llm_res.response_metrics.tn == 1
    assert llm_judge.calls == 2

    hyb_judge = _StubJudge()
    hyb_res = evaluate_mode(
        cases,
        mode="full_hybrid",
        dataset_name="synth",
        nli_scorer=_GrayStubNli(),
        llm_judge=hyb_judge,
    )
    assert hyb_res.cost_is_projected is False
    assert hyb_res.input_tokens == 300
    assert hyb_res.output_tokens == 50
    assert hyb_res.actual_total_cost_usd == pytest.approx(0.0004)
    assert hyb_res.cost_per_1k_claims_usd == pytest.approx(0.2)
    assert hyb_res.escalation_rate == pytest.approx(1.0)
    assert hyb_judge.calls == 2
