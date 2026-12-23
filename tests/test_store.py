"""Offline tests for local SQLite TraceStore persistence and permissions."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from veridiff import (
    ClaimResult,
    StoredEvalCase,
    StoredEvalRun,
    TraceRecord,
    TraceStore,
    Verdict,
    VerificationReport,
    default_db_path,
)


def _sample_report(verdict: Verdict = Verdict.SUPPORTED) -> VerificationReport:
    return VerificationReport.from_claims(
        [
            ClaimResult(
                claim_id="c1",
                claim_text="Returns are accepted within 14 days.",
                verdict=verdict,
                confidence=0.92,
                latency_ms=10.5,
            )
        ],
        total_latency_ms=10.5,
        peak_ram_mb=250.0,
        estimated_cost_usd=0.0,
    )


def test_store_permissions_wal_and_env_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom = tmp_path / "custom" / "traces.db"
    monkeypatch.setenv("VERIDIFF_DB_PATH", str(custom))
    assert default_db_path() == custom

    with TraceStore() as store:
        assert store.path == custom
        assert custom.exists()
        if os.name == "posix":
            mode = stat.S_IMODE(custom.stat().st_mode)
            assert mode == 0o600


def test_store_traces_roundtrip_and_filtering(tmp_path: Path) -> None:
    db = tmp_path / "traces.db"
    report = _sample_report()
    with TraceStore(db) as store:
        id1 = store.save_trace(
            TraceRecord(
                func_name="ask",
                answer="Returns take 14 days.",
                sources=("Policy allows 14-day refunds.",),
                run_tag="r1",
                case_id="case-1",
                input_query="Refund window?",
                metadata={"env": "dev"},
                report=report,
                latency_ms=12.3,
            )
        )
        id2 = store.save_trace(TraceRecord(func_name="ask", answer="Second answer.", run_tag="r2"))
        assert id2 > id1

        all_traces = store.list_traces()
        assert len(all_traces) == 2
        assert all_traces[0].answer == "Second answer."

        paged_traces = store.list_traces(limit=1, offset=1)
        assert len(paged_traces) == 1
        assert paged_traces[0].trace_id == id1

        fetched = store.get_trace(id1)
        assert fetched.trace_id == id1
        assert fetched.report == report

        with pytest.raises(KeyError, match="not found"):
            store.get_trace(999999)

        r1_traces = store.list_traces(run_tag="r1")
        assert len(r1_traces) == 1
        assert r1_traces[0].report == report
        assert r1_traces[0].metadata == {"env": "dev"}

        with pytest.raises(ValueError, match="limit"):
            store.list_traces(limit=0)
        with pytest.raises(ValueError, match="offset"):
            store.list_traces(offset=-1)


def test_store_eval_runs_crud_duplicate_and_overwrite(tmp_path: Path) -> None:
    db = tmp_path / "traces.db"
    report = _sample_report(Verdict.SUPPORTED)
    run = StoredEvalRun(
        run_tag="v1",
        dataset_name="smoke.jsonl",
        cases=(
            StoredEvalCase(
                case_id="c1",
                answer="Returns take 14 days.",
                sources=("Policy allows 14-day refunds.",),
                expected_verdict=Verdict.SUPPORTED,
                actual_verdict=Verdict.SUPPORTED,
                faithfulness=1.0,
                contradiction_rate=0.0,
                unsupported_rate=0.0,
                latency_ms=10.5,
                cost_usd=0.0,
                report=report,
            ),
        ),
        mean_faithfulness=1.0,
        mean_contradiction_rate=0.0,
        mean_unsupported_rate=0.0,
        p50_latency_ms=10.5,
        p95_latency_ms=10.5,
        total_cost_usd=0.0,
        peak_ram_mb=250.0,
    )

    with TraceStore(db) as store:
        store.save_eval_run(run)
        loaded = store.get_eval_run("v1")
        assert loaded.run_tag == "v1"
        assert loaded.cases[0].report == report
        assert loaded.cases[0].expected_verdict is Verdict.SUPPORTED

        with pytest.raises(ValueError, match="already exists"):
            store.save_eval_run(run, overwrite=False)

        store.save_eval_run(run, overwrite=True)
        assert len(store.list_eval_runs()) == 1

        summaries = store.list_eval_run_summaries()
        assert len(summaries) == 1
        assert summaries[0].run_tag == "v1"
        assert summaries[0].total_cases == 1
        assert summaries[0].mean_faithfulness == pytest.approx(1.0)
        assert summaries[0].dataset_name == "smoke.jsonl"

        # Prove list_eval_run_summaries() never reads or deserializes eval_cases.report_json.
        store._conn.execute(
            "UPDATE eval_cases SET report_json = '{corrupt' WHERE run_tag = ?", ("v1",)
        )
        store._conn.commit()
        assert store.list_eval_run_summaries()[0].run_tag == "v1"

        assert store.delete_eval_run("v1") is True
        assert store.delete_eval_run("v1") is False

        with pytest.raises(KeyError, match="not found"):
            store.get_eval_run("missing")


def test_store_read_only_mode_and_reopen_sidecar_permissions(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.db"
    with pytest.raises(FileNotFoundError, match="not found"):
        TraceStore(missing, read_only=True)
    assert not missing.exists()

    db = tmp_path / "ro.db"
    with TraceStore(db) as store:
        store.save_trace(TraceRecord(func_name="ask", answer="Hello."))

    # Reopening in writable mode must tighten loose WAL/SHM sidecars to 0o600.
    wal_sidecar = Path(f"{db}-wal")
    if os.name == "posix":
        wal_sidecar.touch()
        wal_sidecar.chmod(0o644)
    with TraceStore(db) as store:
        if os.name == "posix" and wal_sidecar.exists():
            assert stat.S_IMODE(wal_sidecar.stat().st_mode) == 0o600
        assert len(store.list_traces()) == 1

    if os.name == "posix":
        db.chmod(0o444)
    try:
        with TraceStore(db, read_only=True) as ro_store:
            assert len(ro_store.list_traces()) == 1
            assert ro_store.list_eval_run_summaries() == ()
    finally:
        if os.name == "posix":
            db.chmod(0o600)
