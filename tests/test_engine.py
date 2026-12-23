"""Offline tests for the 3-layer VerificationEngine, Calibration Gate, and verify() SDK."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from veridiff import (
    DecomposeMode,
    EvidenceSpan,
    LlmJudgeDecision,
    NliProbabilities,
    NumericSignal,
    RetrievalMode,
    Verdict,
    VerificationConfig,
    VerificationEngine,
    decide_claim_verdict,
    verify,
)


class _StubNliScorer:
    def __init__(self, responses: dict[str, tuple[NliProbabilities, ...]]) -> None:
        self._responses = responses
        self.calls: list[str] = []

    @property
    def model_id(self) -> str:
        return "stub-nli"

    def score_claim_spans(
        self,
        claim_text: str,
        evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
        *,
        context_prefix: str | None = None,
        use_context: bool | None = None,
    ) -> tuple[NliProbabilities, ...]:
        self.calls.append(claim_text)
        for key, probs in self._responses.items():
            if key in claim_text:
                return probs[: len(evidence_spans)]
        return tuple(
            NliProbabilities(entailment=0.1, neutral=0.8, contradiction=0.1) for _ in evidence_spans
        )


class _StubLlmJudge:
    def __init__(self, decision: LlmJudgeDecision) -> None:
        self._decision = decision
        self.calls: list[str] = []

    def judge(
        self,
        claim_text: str,
        evidence_texts: Sequence[str],
        *,
        context_prefix: str | None = None,
        numeric_note: str | None = None,
        nli_probs: NliProbabilities | None = None,
    ) -> LlmJudgeDecision:
        self.calls.append(claim_text)
        return self._decision


def test_calibration_gate_three_zones() -> None:
    cfg = VerificationConfig(tau_low=0.35, tau_high=0.75)
    clean_num = NumericSignal()
    conflict_num = NumericSignal(
        has_numeric_claim=True,
        mismatch_detected=True,
        conflicting_pairs=(("30 days", "14-day"),),
    )
    missing_num = NumericSignal(
        has_numeric_claim=True,
        mismatch_detected=True,
        missing_values=("2026",),
    )

    # No evidence -> local UNSUPPORTED, never escalates.
    no_ev = decide_claim_verdict(clean_num, None, cfg)
    assert no_ev.verdict is Verdict.UNSUPPORTED
    assert no_ev.should_escalate is False

    # Zone 1: high-confidence entailment & contradiction resolve locally.
    ent = decide_claim_verdict(
        clean_num, NliProbabilities(entailment=0.92, neutral=0.05, contradiction=0.03), cfg
    )
    assert ent.verdict is Verdict.SUPPORTED
    assert ent.should_escalate is False

    con = decide_claim_verdict(
        clean_num, NliProbabilities(entailment=0.02, neutral=0.08, contradiction=0.90), cfg
    )
    assert con.verdict is Verdict.CONTRADICTED
    assert con.should_escalate is False

    # Zone 2: low-signal neutral stays local UNSUPPORTED.
    neu = decide_claim_verdict(
        clean_num, NliProbabilities(entailment=0.10, neutral=0.82, contradiction=0.08), cfg
    )
    assert neu.verdict is Verdict.UNSUPPORTED
    assert neu.should_escalate is False

    # Zone 3a: numeric conflict blocks false NLI entailment (0.98) and flags gray zone.
    blocked_ent = decide_claim_verdict(
        conflict_num, NliProbabilities(entailment=0.98, neutral=0.01, contradiction=0.01), cfg
    )
    assert blocked_ent.verdict is Verdict.UNSUPPORTED
    assert blocked_ent.should_escalate is True

    # Zone 3b: numeric conflict with con >= tau_low yields conservative local CONTRADICTED.
    local_con = decide_claim_verdict(
        conflict_num, NliProbabilities(entailment=0.05, neutral=0.50, contradiction=0.45), cfg
    )
    assert local_con.verdict is Verdict.CONTRADICTED
    assert local_con.should_escalate is True

    # Zone 3c: missing number blocks auto-SUPPORTED.
    blocked_miss = decide_claim_verdict(
        missing_num, NliProbabilities(entailment=0.90, neutral=0.05, contradiction=0.05), cfg
    )
    assert blocked_miss.verdict is Verdict.UNSUPPORTED
    assert blocked_miss.should_escalate is True

    # Zone 3d: conflicting evidence spans trigger gray zone even if winning span is high-conf.
    span_a = NliProbabilities(entailment=0.88, neutral=0.10, contradiction=0.02)
    span_b = NliProbabilities(entailment=0.04, neutral=0.16, contradiction=0.80)
    span_conflict = decide_claim_verdict(clean_num, span_a, cfg, span_probs=(span_a, span_b))
    assert span_conflict.verdict is Verdict.UNSUPPORTED
    assert span_conflict.should_escalate is True


def test_local_default_never_calls_llm_even_in_gray_zone() -> None:
    source = "Standard plans include a 14-day refund window."
    answer = "Standard plans allow refunds within 30 days."
    nli = _StubNliScorer(
        {
            "30 days": (NliProbabilities(entailment=0.98, neutral=0.01, contradiction=0.01),),
        }
    )
    judge = _StubLlmJudge(
        LlmJudgeDecision(
            verdict=Verdict.CONTRADICTED,
            confidence=0.99,
            rationale="Should never be called.",
            model="stub-llm",
            estimated_cost_usd=0.05,
        )
    )
    report = verify(
        answer,
        source,
        config=VerificationConfig(enable_llm_judge=False),
        nli_scorer=nli,
        llm_judge=judge,
        report_id="rep-local",
    )
    assert report.report_id == "rep-local"
    assert judge.calls == []
    assert report.estimated_cost_usd == 0.0
    assert report.claims[0].verdict is Verdict.UNSUPPORTED
    assert report.claims[0].signals.llm_escalated is False
    assert report.claims[0].signals.numeric.conflicting_pairs == (("30 days", "14-day"),)
    assert report.peak_ram_mb is not None and report.peak_ram_mb > 0.0


def test_selective_escalation_only_sends_gray_zone_claims() -> None:
    source = (
        "Acme Corp launched CloudSync in March 2026.\n\n"
        "Standard plans cost $20 per month and include a 14-day refund window."
    )
    answer = (
        "Acme Corp launched CloudSync in 2026. "
        "It allows refunds within 30 days. "
        "CloudSync supports quantum teleportation."
    )
    nli = _StubNliScorer(
        {
            "2026": (NliProbabilities(entailment=0.93, neutral=0.05, contradiction=0.02),),
            "30 days": (NliProbabilities(entailment=0.97, neutral=0.02, contradiction=0.01),),
            "quantum": (NliProbabilities(entailment=0.02, neutral=0.95, contradiction=0.03),),
        }
    )
    judge = _StubLlmJudge(
        LlmJudgeDecision(
            verdict=Verdict.CONTRADICTED,
            confidence=0.96,
            rationale="Evidence specifies a 14-day window, not 30 days.",
            model="gpt-4o-mini",
            estimated_cost_usd=0.0012,
        )
    )
    report = verify(
        answer,
        source,
        config=VerificationConfig(enable_llm_judge=True, top_k=1),
        nli_scorer=nli,
        llm_judge=judge,
    )
    assert len(report.claims) == 3
    # Only the gray-zone numeric conflict claim ("30 days") should escalate.
    assert len(judge.calls) == 1
    assert "30 days" in judge.calls[0]
    assert [c.verdict for c in report.claims] == [
        Verdict.SUPPORTED,
        Verdict.CONTRADICTED,
        Verdict.UNSUPPORTED,
    ]
    assert report.claims[1].signals.llm_escalated is True
    assert report.claims[1].signals.llm_model == "gpt-4o-mini"
    assert report.claims[1].signals.llm_rationale is not None
    assert report.estimated_cost_usd == pytest.approx(0.0012)
    assert report.faithfulness_score == pytest.approx(1 / 3)
    assert report.contradiction_rate == pytest.approx(1 / 3)
    assert report.unsupported_rate == pytest.approx(1 / 3)


def test_empty_answer_and_zero_evidence_skip_nli_load() -> None:
    empty_report = verify("   ", "Some source text.")
    assert empty_report.claims == ()
    assert empty_report.faithfulness_score == 0.0
    assert empty_report.contradiction_rate == 0.0
    assert empty_report.unsupported_rate == 0.0

    # Unrelated source -> zero BM25 hits -> NLI scorer is never loaded/called.
    nli = _StubNliScorer({})
    zero_ev = verify(
        "Quantum entanglement drives revenue.", "Botanical taxonomy notes.", nli_scorer=nli
    )
    assert len(zero_ev.claims) == 1
    assert zero_ev.claims[0].verdict is Verdict.UNSUPPORTED
    assert zero_ev.claims[0].evidence_spans == ()
    assert nli.calls == []


def test_engine_rejects_unimplemented_v02_modes_and_missing_judge_config() -> None:
    with pytest.raises(NotImplementedError, match=r"v0\.2\.2"):
        VerificationEngine(VerificationConfig(decompose_mode=DecomposeMode.LLM))
    with pytest.raises(NotImplementedError, match=r"v0\.2\.2"):
        VerificationEngine(VerificationConfig(retrieval_mode=RetrievalMode.HYBRID))
    with pytest.raises(ValueError, match="llm_judge or llm_config"):
        VerificationEngine(VerificationConfig(enable_llm_judge=True))


def test_single_ambiguous_span_not_confused_with_inter_span_conflict() -> None:
    cfg = VerificationConfig(tau_low=0.35, tau_high=0.75)
    conflict_num = NumericSignal(
        has_numeric_claim=True,
        mismatch_detected=True,
        conflicting_pairs=(("30 days", "14-day"),),
    )
    mixed = NliProbabilities(entailment=0.36, neutral=0.04, contradiction=0.60)
    irrelevant = NliProbabilities(entailment=0.02, neutral=0.96, contradiction=0.02)
    decision = decide_claim_verdict(conflict_num, mixed, cfg, span_probs=(mixed, irrelevant))
    assert decision.verdict is Verdict.CONTRADICTED
    assert decision.reason == "gray_zone_numeric_conflict"
    assert decision.should_escalate is True


def test_custom_judge_receives_redacted_pii_and_gate_reason_persisted() -> None:
    seen: list[tuple[str, list[str], str | None]] = []

    class _RecordingJudge:
        def judge(
            self,
            claim_text: str,
            evidence_texts: Sequence[str],
            *,
            context_prefix: str | None = None,
            numeric_note: str | None = None,
            nli_probs: NliProbabilities | None = None,
        ) -> LlmJudgeDecision:
            seen.append((claim_text, list(evidence_texts), numeric_note))
            return LlmJudgeDecision(
                verdict=Verdict.CONTRADICTED,
                confidence=0.95,
                rationale="Conflict confirmed.",
                model="rec-judge",
            )

    nli = _StubNliScorer(
        {"30 days": (NliProbabilities(entailment=0.95, neutral=0.03, contradiction=0.02),)}
    )
    report = verify(
        "ID 12345678901 allows refunds within 30 days.",
        "ID 12345678901 allows a 14-day refund window.",
        config=VerificationConfig(enable_llm_judge=True, redact_pii=True),
        nli_scorer=nli,
        llm_judge=_RecordingJudge(),
    )
    assert len(seen) == 1
    assert "12345678901" not in seen[0][0]
    assert "12345678901" not in seen[0][1][0]
    assert seen[0][2] is not None and "12345678901" not in seen[0][2]
    assert "30 days vs 14-day" in seen[0][2]
    assert report.claims[0].signals.gate_reason == "gray_zone_ambiguous"


def test_disabled_llm_ignores_llm_config_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from veridiff import LlmJudgeConfig, LlmProvider

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # Must NOT instantiate HttpLlmJudge or raise missing-key ValueError when disabled.
    with VerificationEngine(
        VerificationConfig(enable_llm_judge=False),
        llm_config=LlmJudgeConfig(provider=LlmProvider.OPENAI_COMPAT, model="gpt-4o-mini"),
    ) as engine:
        report = engine.verify("   ", "Some source text.")
    assert report.estimated_cost_usd == 0.0


def test_selective_bm25_context_and_relative_floor_block_distractor_veto() -> None:
    # Claim 1 matches chunk 0 strongly (many tokens); chunk 1 shares only weak token "a".
    # Claim 2 is self-contained (no pronoun), so Claim 1's context_prefix must NOT pull chunk 0.
    source = (
        "VeriDiff executes locally on CPU using quantized INT8 ONNX models under a 500 MB "
        "peak RSS RAM target.\n\n"
        "Traces and tagged evaluation runs persist in a WAL-mode SQLite database with "
        "owner-only file permissions."
    )
    answer = (
        "VeriDiff executes locally on CPU using quantized INT8 ONNX models under a 500 MB "
        "peak RSS RAM target. "
        "Traces and tagged evaluation runs persist in a WAL-mode SQLite database with "
        "owner-only file permissions."
    )

    class _PerSpanStubNli:
        @property
        def model_id(self) -> str:
            return "per-span-stub"

        def score_claim_spans(
            self,
            claim_text: str,
            evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
            *,
            context_prefix: str | None = None,
            use_context: bool | None = None,
        ) -> tuple[NliProbabilities, ...]:
            out: list[NliProbabilities] = []
            for sp in evidence_spans:
                text = sp.text if isinstance(sp, EvidenceSpan) else sp
                if ("ONNX" in claim_text and "ONNX" in text) or (
                    "SQLite" in claim_text and "SQLite" in text
                ):
                    out.append(NliProbabilities(entailment=0.98, neutral=0.01, contradiction=0.01))
                else:
                    # Would falsely veto if distractor survived the relative BM25 floor.
                    out.append(NliProbabilities(entailment=0.0, neutral=0.0, contradiction=1.0))
            return tuple(out)

    report = verify(answer, source, nli_scorer=_PerSpanStubNli())
    assert len(report.claims) == 2
    assert report.claims[0].verdict is Verdict.SUPPORTED
    assert report.claims[1].verdict is Verdict.SUPPORTED
    assert len(report.claims[0].evidence_spans) == 1
    assert len(report.claims[1].evidence_spans) == 1
