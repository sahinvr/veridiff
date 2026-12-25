"""Offline contract tests for VeriDiff strict Pydantic v2 schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from veridiff import (
    CaseRegression,
    ClaimResult,
    DecomposeMode,
    EvalDiffReport,
    EvidenceSpan,
    LanguageProfile,
    LayerSignals,
    NliProbabilities,
    NumericSignal,
    RetrievalMode,
    Verdict,
    VerificationConfig,
    VerificationReport,
    __version__,
)


def test_package_version() -> None:
    assert __version__ == "0.1.11"


def test_verification_config_privacy_and_local_defaults() -> None:
    cfg = VerificationConfig()
    assert cfg.language is LanguageProfile.EN
    assert cfg.decompose_mode is DecomposeMode.DETERMINISTIC
    assert cfg.retrieval_mode is RetrievalMode.BM25
    assert cfg.enable_llm_judge is False
    assert cfg.redact_pii is False
    assert cfg.max_ram_mb == 500
    assert cfg.tau_low < cfg.tau_high


def test_verification_config_for_profile_defaults_and_overrides() -> None:
    en = VerificationConfig.for_profile(LanguageProfile.EN)
    assert (en.tau_low, en.tau_high, en.max_ram_mb) == (0.35, 0.50, 500)

    # Direct constructor applies profile defaults when omitted, yet preserves explicit values.
    direct_acc = VerificationConfig(language=LanguageProfile.EN_ACCURATE)
    assert (direct_acc.tau_low, direct_acc.tau_high, direct_acc.max_ram_mb) == (0.20, 0.45, 700)
    direct_multi = VerificationConfig(language=LanguageProfile.MULTILINGUAL)
    assert (direct_multi.tau_low, direct_multi.tau_high, direct_multi.max_ram_mb) == (
        0.10,
        0.35,
        900,
    )
    historical = VerificationConfig.model_validate_json(
        '{"language":"en_accurate","tau_low":0.35,"tau_high":0.75,"max_ram_mb":500}'
    )
    assert (historical.tau_low, historical.tau_high, historical.max_ram_mb) == (0.35, 0.75, 500)

    acc = VerificationConfig.for_profile(LanguageProfile.EN_ACCURATE)
    assert (acc.tau_low, acc.tau_high, acc.max_ram_mb) == (0.20, 0.45, 700)

    multi = VerificationConfig.for_profile(LanguageProfile.MULTILINGUAL)
    assert (multi.tau_low, multi.tau_high, multi.max_ram_mb) == (0.10, 0.35, 900)

    overridden = VerificationConfig.for_profile(
        LanguageProfile.EN_ACCURATE, tau_high=0.60, top_k=5, tau_low=None
    )
    assert overridden.tau_low == pytest.approx(0.20)
    assert overridden.tau_high == pytest.approx(0.60)
    assert overridden.top_k == 5

    with pytest.raises(ValidationError, match="strictly less than tau_high"):
        VerificationConfig.for_profile(LanguageProfile.EN_ACCURATE, tau_low=0.50)


@pytest.mark.parametrize(("tau_low", "tau_high"), [(0.5, 0.5), (0.8, 0.4), (0.9, 0.9)])
def test_verification_config_rejects_invalid_thresholds(tau_low: float, tau_high: float) -> None:
    with pytest.raises(ValidationError, match="strictly less than tau_high"):
        VerificationConfig(tau_low=tau_low, tau_high=tau_high)


def test_nli_probabilities_sum_to_one_invariant() -> None:
    valid = NliProbabilities(entailment=0.72, neutral=0.20, contradiction=0.08)
    assert valid.entailment == pytest.approx(0.72)

    with pytest.raises(ValidationError, match=r"must sum to 1\.0"):
        NliProbabilities(entailment=0.80, neutral=0.20, contradiction=0.20)

    with pytest.raises(ValidationError, match=r"must sum to 1\.0"):
        NliProbabilities(entailment=0.20, neutral=0.20, contradiction=0.20)


def test_evidence_span_bounds_validation() -> None:
    span = EvidenceSpan(
        source_id="doc-1",
        text="Refunds are valid within 14 days.",
        start_char=10,
        end_char=43,
        page_num=2,
        retrieval_score=1.42,
    )
    assert span.page_num == 2

    with pytest.raises(ValidationError, match="end_char"):
        EvidenceSpan(source_id="doc-1", text="bad", start_char=20, end_char=10)

    with pytest.raises(ValidationError):
        EvidenceSpan(source_id="doc-1", text="bad", start_char=0, end_char=3, page_num=0)


def test_strict_extra_forbid_and_frozen_immutability() -> None:
    with pytest.raises(ValidationError):
        NumericSignal(unexpected_field=True)  # type: ignore[call-arg]

    cfg = VerificationConfig()
    with pytest.raises(ValidationError):
        cfg.enable_llm_judge = True  # type: ignore[misc]


def test_verification_report_empty_claims_never_fabricates_perfect_score() -> None:
    report = VerificationReport.from_claims([])
    assert report.claims == ()
    assert report.faithfulness_score == 0.0
    assert report.contradiction_rate == 0.0
    assert report.unsupported_rate == 0.0

    with pytest.raises(ValidationError, match="Empty reports must set"):
        VerificationReport(
            claims=(),
            faithfulness_score=1.0,
            contradiction_rate=0.0,
            unsupported_rate=0.0,
        )


def test_verification_report_from_claims_and_json_roundtrip() -> None:
    evidence = EvidenceSpan(
        source_id="policy.md",
        text="Returns are accepted within 14 days.",
        start_char=0,
        end_char=36,
        page_num=1,
        retrieval_score=2.5,
    )
    claims = [
        ClaimResult(
            claim_id="c1",
            claim_text="Returns are accepted within 14 days.",
            verdict=Verdict.SUPPORTED,
            confidence=0.92,
            evidence_spans=(evidence,),
            signals=LayerSignals(
                nli_probs=NliProbabilities(entailment=0.92, neutral=0.06, contradiction=0.02),
                nli_model="Xenova/nli-deberta-v3-small",
            ),
            latency_ms=14.2,
        ),
        ClaimResult(
            claim_id="c2",
            claim_text="Returns are accepted within 30 days.",
            verdict=Verdict.CONTRADICTED,
            confidence=0.88,
            evidence_spans=(evidence,),
            signals=LayerSignals(
                numeric=NumericSignal(
                    has_numeric_claim=True,
                    mismatch_detected=True,
                    conflicting_pairs=(("30 days", "14 days"),),
                ),
                nli_probs=NliProbabilities(entailment=0.03, neutral=0.09, contradiction=0.88),
            ),
            latency_ms=16.5,
        ),
        ClaimResult(
            claim_id="c3",
            claim_text="Shipping is free worldwide.",
            verdict=Verdict.UNSUPPORTED,
            confidence=0.55,
            evidence_spans=(),
            signals=LayerSignals(),
            latency_ms=4.1,
        ),
        ClaimResult(
            claim_id="c4",
            claim_text="Support operates on weekdays.",
            verdict=Verdict.SUPPORTED,
            confidence=0.85,
            evidence_spans=(evidence,),
            signals=LayerSignals(),
            latency_ms=10.0,
        ),
    ]

    report = VerificationReport.from_claims(
        claims,
        total_latency_ms=44.8,
        peak_ram_mb=210.5,
        estimated_cost_usd=0.0,
        report_id="rep-001",
    )
    assert report.faithfulness_score == pytest.approx(0.5)
    assert report.contradiction_rate == pytest.approx(0.25)
    assert report.unsupported_rate == pytest.approx(0.25)

    raw = report.model_dump_json()
    restored = VerificationReport.model_validate_json(raw)
    assert restored == report

    with pytest.raises(ValidationError, match=r"Report rates must sum to 1\.0"):
        VerificationReport(
            claims=(claims[0],),
            faithfulness_score=0.5,
            contradiction_rate=0.5,
            unsupported_rate=0.5,
        )


def test_eval_diff_report_json_roundtrip() -> None:
    diff = EvalDiffReport(
        baseline_tag="v1",
        candidate_tag="v2",
        total_cases=20,
        baseline_faithfulness=0.75,
        candidate_faithfulness=0.90,
        delta_faithfulness=0.15,
        baseline_contradiction_rate=0.15,
        candidate_contradiction_rate=0.05,
        delta_contradiction_rate=-0.10,
        delta_latency_ms=-45.0,
        delta_cost_usd=0.0,
        regressions=(),
        improvements=(
            CaseRegression(
                case_id="case-7",
                baseline_verdict=Verdict.CONTRADICTED,
                candidate_verdict=Verdict.SUPPORTED,
                baseline_faithfulness=0.25,
                candidate_faithfulness=1.0,
                reason="Numeric normalization resolved unit mismatch.",
            ),
        ),
        gate_passed=True,
        gate_reasons=(),
    )
    restored = EvalDiffReport.model_validate_json(diff.model_dump_json())
    assert restored == diff


def test_rejects_nan_inf_and_preserves_evidence_provenance() -> None:
    span = EvidenceSpan(
        source_id="guide.md",
        text="Returns are accepted within 14 days.",
        start_char=0,
        end_char=36,
        page_num=1,
        retrieval_score=1.5,
        chunk_id="guide.md#c0",
        section="Pricing > Refunds",
    )
    assert span.chunk_id == "guide.md#c0"
    assert span.section == "Pricing > Refunds"

    with pytest.raises(ValidationError):
        EvidenceSpan(
            source_id="guide.md",
            text="bad score",
            start_char=0,
            end_char=9,
            retrieval_score=float("inf"),
        )

    with pytest.raises(ValidationError):
        EvalDiffReport(
            baseline_tag="v1",
            candidate_tag="v2",
            total_cases=1,
            baseline_faithfulness=0.5,
            candidate_faithfulness=0.5,
            delta_faithfulness=float("nan"),
            baseline_contradiction_rate=0.0,
            candidate_contradiction_rate=0.0,
            delta_contradiction_rate=0.0,
            delta_latency_ms=0.0,
            delta_cost_usd=0.0,
            gate_passed=True,
        )
