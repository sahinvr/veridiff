"""Offline tests for @trace decorator and deep report PII redaction."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest

from veridiff import (
    EvidenceSpan,
    NliProbabilities,
    TraceStore,
    redact_report_pii,
    trace,
    verify,
)


class _StubNli:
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
        return tuple(
            NliProbabilities(entailment=0.9, neutral=0.05, contradiction=0.05)
            for _ in evidence_spans
        )


def test_bare_trace_and_exception_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "traces.db"
    monkeypatch.setenv("VERIDIFF_DB_PATH", str(db))

    @trace
    def simple_rag(query: str) -> str:
        return f"Answer for {query}"

    assert simple_rag("refunds") == "Answer for refunds"
    with TraceStore(db) as store:
        rows = store.list_traces()
        assert len(rows) == 1
        assert rows[0].answer == "Answer for refunds"
        assert rows[0].input_query == "refunds"

    @trace(db_path=db, run_tag="err-run")
    def failing_rag(query: str) -> str:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        failing_rag("test")
    with TraceStore(db) as store:
        assert store.list_traces(run_tag="err-run") == ()


def test_trace_inline_verify_and_deep_sqlite_pii_redaction(tmp_path: Path) -> None:
    db = tmp_path / "private.db"

    @trace(
        db_path=db,
        run_tag="pii-check",
        redact_pii=True,
        verify_output=True,
        nli_scorer=_StubNli(),
        metadata={"owner": "alice@example.com"},
    )
    def rag_fn(query: str, sources: list[str], case_id: str) -> dict[str, object]:
        return {
            "answer": (
                "Refund 30 days for alice@example.com, "
                "IBAN TR33 0006 1005 1978 6457 8413 26, "
                "ID 12345678901, card 4111-2222-3333-4444, phone +90 555 999 88 77."
            ),
            "sources": sources,
        }

    result = rag_fn(
        query="Check alice@example.com",
        sources=["Policy allows 14-day refunds for bob@example.com."],
        case_id="case-pii",
    )
    # Return value to the caller must remain unaltered.
    assert "alice@example.com" in str(result["answer"])

    # Inspect raw SQLite file contents directly: ZERO raw or split PII digits may persist.
    conn = sqlite3.connect(str(db))
    raw_dump = " ".join(str(row) for row in conn.execute("SELECT * FROM traces").fetchall())
    conn.close()

    for leaked in (
        "alice@example.com",
        "bob@example.com",
        "0006",
        "1005",
        "1978",
        "6457",
        "8413",
        "12345678901",
        "4111",
        "2222",
        "3333",
        "4444",
        "999 88 77",
    ):
        assert leaked not in raw_dump
    assert "[REDACTED_EMAIL]" in raw_dump
    assert "[REDACTED_IBAN]" in raw_dump
    assert "[REDACTED_ID]" in raw_dump
    assert "[REDACTED_PHONE]" in raw_dump
    assert "30 days vs 14-day" in raw_dump


def test_redact_report_pii_direct() -> None:
    report = verify(
        "Card 4111-2222-3333-4444 allows refunds within 30 days.",
        "Policy allows a 14-day refund window for alice@example.com.",
        nli_scorer=_StubNli(),
    )
    redacted = redact_report_pii(report)
    dumped = redacted.model_dump_json()
    assert "4111" not in dumped
    assert "2222" not in dumped
    assert "alice@example.com" not in dumped
    assert "30 days vs 14-day" in dumped


def test_trace_nested_metadata_and_explicit_config_redact_pii(tmp_path: Path) -> None:
    from veridiff import LlmJudgeDecision, VerificationConfig

    db = tmp_path / "nested.db"
    seen_claims: list[str] = []

    class _SpyJudge:
        def judge(
            self,
            claim_text: str,
            evidence_texts: Sequence[str],
            *,
            context_prefix: str | None = None,
            numeric_note: str | None = None,
            nli_probs: NliProbabilities | None = None,
        ) -> LlmJudgeDecision:
            seen_claims.append(claim_text)
            from veridiff import Verdict

            return LlmJudgeDecision(
                verdict=Verdict.UNSUPPORTED,
                confidence=0.6,
                rationale="Reviewed.",
                model="spy",
            )

    class _GrayNli:
        @property
        def model_id(self) -> str:
            return "gray"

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

    @trace(
        db_path=db,
        redact_pii=True,
        verify_output=True,
        config=VerificationConfig(enable_llm_judge=False, redact_pii=False),
        nli_scorer=_GrayNli(),
        metadata={
            "nested": {"email": "nested@example.com", "ids": ["12345678901"]},
            "raw": b"secret@example.com",
        },
    )
    def nested_rag(case_id: str, sources: list[str]) -> str:
        return "Refunds take 30 days for alice@example.com."

    nested_rag(case_id="bob@example.com", sources=["Policy allows 14-day refunds."])

    conn = sqlite3.connect(str(db))
    raw_dump = " ".join(str(row) for row in conn.execute("SELECT * FROM traces").fetchall())
    conn.close()
    assert "nested@example.com" not in raw_dump
    assert "secret@example.com" not in raw_dump
    assert "12345678901" not in raw_dump
    assert "bob@example.com" not in raw_dump
    assert "alice@example.com" not in raw_dump
    # Ensure explicit config without redact_pii=True still propagates redaction in @trace.
    with TraceStore(db) as store:
        rows = store.list_traces()
        assert rows[0].report is not None
        assert rows[0].report.config.redact_pii is True
    assert seen_claims == []
