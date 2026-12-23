"""Offline tests for eval runner, dataset loading, diff_eval_runs, and CI gates."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from veridiff import (
    EvalCaseInput,
    EvalGateConfig,
    EvidenceSpan,
    LlmJudgeDecision,
    NliProbabilities,
    TraceStore,
    Verdict,
    VerificationConfig,
    VerificationReport,
    aggregate_case_verdict,
    compute_percentile,
    diff_eval_runs,
    format_eval_diff_markdown,
    format_verification_markdown,
    load_eval_dataset,
    run_eval,
    verify,
)


class _KeywordNli:
    @property
    def model_id(self) -> str:
        return "kw-nli"

    def score_claim_spans(
        self,
        claim_text: str,
        evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
        *,
        context_prefix: str | None = None,
        use_context: bool | None = None,
    ) -> tuple[NliProbabilities, ...]:
        lowered = claim_text.lower()
        if "30 days" in lowered:
            p = NliProbabilities(entailment=0.05, neutral=0.10, contradiction=0.85)
        elif "quantum" in lowered:
            p = NliProbabilities(entailment=0.05, neutral=0.90, contradiction=0.05)
        else:
            p = NliProbabilities(entailment=0.92, neutral=0.05, contradiction=0.03)
        return tuple(p for _ in evidence_spans)


def test_load_eval_dataset_jsonl_json_and_errors(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "cases.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "case_id": "c1",
                        "answer": "Returns take 14 days.",
                        "sources": ["Policy allows 14-day refunds."],
                        "expected_verdict": "SUPPORTED",
                    }
                ),
                "",
                json.dumps(
                    {
                        "id": "c2",
                        "answer": "Shipping is free.",
                        "sources": "Orders over 500 TL ship free.",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_eval_dataset(jsonl_path)
    assert len(loaded) == 2
    assert loaded[0].case_id == "c1"
    assert loaded[0].expected_verdict is Verdict.SUPPORTED
    assert loaded[1].case_id == "c2"

    json_path = tmp_path / "cases.json"
    json_path.write_text(
        json.dumps(
            {"cases": [{"case_id": "d1", "answer": "OK.", "sources": [{"text": "Source OK."}]}]}
        ),
        encoding="utf-8",
    )
    assert load_eval_dataset(json_path)[0].case_id == "d1"

    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text(
        '{"case_id": "x", "answer": "a", "sources": ["s"]}\n'
        '{"case_id": "x", "answer": "b", "sources": ["s"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_eval_dataset(dup_path)


def test_compute_percentile_and_aggregate_verdict() -> None:
    assert compute_percentile([], 50.0) == 0.0
    assert compute_percentile([42.0], 95.0) == 42.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)
    with pytest.raises(ValueError, match="pct"):
        compute_percentile([1.0], 101.0)

    assert aggregate_case_verdict(VerificationReport.from_claims([])) is Verdict.UNSUPPORTED


def test_run_eval_fallback_on_llm_error_and_pii_redaction(tmp_path: Path) -> None:
    class _BrokenJudge:
        def judge(
            self,
            claim_text: str,
            evidence_texts: Sequence[str],
            *,
            context_prefix: str | None = None,
            numeric_note: str | None = None,
            nli_probs: NliProbabilities | None = None,
        ) -> LlmJudgeDecision:
            raise RuntimeError("HTTP 429")

    cases = (
        EvalCaseInput(
            case_id="pii-1",
            answer="Refund for alice@example.com takes 30 days.",
            sources=("Policy allows a 14-day refund window for bob@example.com.",),
        ),
    )

    class _GrayNli:
        @property
        def model_id(self) -> str:
            return "gray-nli"

        def score_claim_spans(
            self,
            claim_text: str,
            evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
            *,
            context_prefix: str | None = None,
            use_context: bool | None = None,
        ) -> tuple[NliProbabilities, ...]:
            return tuple(
                NliProbabilities(entailment=0.5, neutral=0.3, contradiction=0.2)
                for _ in evidence_spans
            )

    with TraceStore(tmp_path / "eval.db") as store:
        run = run_eval(
            cases,
            run_tag="resilient",
            config=VerificationConfig(enable_llm_judge=True, redact_pii=True),
            store=store,
            nli_scorer=_GrayNli(),
            llm_judge=_BrokenJudge(),
            fallback_on_llm_error=True,
        )
        assert run.cases[0].report.claims[0].signals.gate_reason == "llm_fallback_on_error"
        assert "alice@example.com" not in run.cases[0].answer
        assert "bob@example.com" not in run.cases[0].sources[0]
        assert "alice@example.com" not in run.cases[0].report.model_dump_json()


def test_diff_eval_runs_detects_regressions_improvements_and_gates() -> None:
    src = ("Policy allows a 14-day refund window for returns.",)
    v1_cases = (
        EvalCaseInput(case_id="case-1", answer="Returns take 14 days.", sources=src),
        EvalCaseInput(case_id="case-2", answer="Quantum billing applies.", sources=src),
    )
    v2_cases = (
        EvalCaseInput(case_id="case-1", answer="Returns take 30 days.", sources=src),
        EvalCaseInput(case_id="case-2", answer="Returns take 14 days.", sources=src),
    )
    nli = _KeywordNli()
    base = run_eval(v1_cases, run_tag="v1", nli_scorer=nli)
    cand = run_eval(v2_cases, run_tag="v2", nli_scorer=nli)

    diff = diff_eval_runs(base, cand)
    assert diff.gate_passed is False
    assert len(diff.regressions) == 1
    assert diff.regressions[0].case_id == "case-1"
    assert diff.regressions[0].baseline_verdict is Verdict.SUPPORTED
    assert diff.regressions[0].candidate_verdict is Verdict.CONTRADICTED
    assert len(diff.improvements) == 1
    assert diff.improvements[0].case_id == "case-2"
    assert any("regression" in r for r in diff.gate_reasons)
    assert any("New contradiction" in r for r in diff.gate_reasons)

    # Relaxing flags allows the gate to pass.
    relaxed = diff_eval_runs(
        base,
        cand,
        gate=EvalGateConfig(
            fail_on_regression=False,
            fail_on_new_contradiction=False,
            max_faithfulness_drop=0.5,
        ),
    )
    assert relaxed.gate_passed is True

    # Threshold breach checks.
    strict_thresh = diff_eval_runs(
        base,
        cand,
        gate=EvalGateConfig(
            fail_on_regression=False,
            fail_on_new_contradiction=False,
            min_faithfulness=0.9,
            max_contradiction_rate=0.1,
        ),
    )
    assert strict_thresh.gate_passed is False
    assert any("min_faithfulness" in r for r in strict_thresh.gate_reasons)
    assert any("max_contradiction_rate" in r for r in strict_thresh.gate_reasons)

    # No shared cases raises ValueError.
    disjoint = run_eval(
        (EvalCaseInput(case_id="other", answer="Returns take 14 days.", sources=src),),
        run_tag="v3",
        nli_scorer=nli,
    )
    with pytest.raises(ValueError, match="No shared case_ids"):
        diff_eval_runs(base, disjoint)

    # Markdown formatters produce readable output.
    diff_md = format_eval_diff_markdown(diff)
    assert "FAILED" in diff_md
    assert "case-1" in diff_md
    verify_md = format_verification_markdown(
        verify("Returns take 14 days.", list(src), nli_scorer=nli)
    )
    assert "SUPPORTED" in verify_md


def test_format_verification_markdown_escapes_newlines_and_pipes() -> None:
    from veridiff import ClaimResult, LayerSignals, NumericSignal

    report = VerificationReport.from_claims(
        [
            ClaimResult(
                claim_id="c1",
                claim_text="Line one\nLine two | piped",
                verdict=Verdict.UNSUPPORTED,
                confidence=0.5,
                signals=LayerSignals(numeric=NumericSignal(note="First\nSecond | note")),
            )
        ]
    )
    md = format_verification_markdown(report)
    data_rows = [line for line in md.splitlines() if line.startswith("| Line one")]
    assert len(data_rows) == 1
    assert "Line one Line two \\| piped" in data_rows[0]
    assert "First Second \\| note" in data_rows[0]
