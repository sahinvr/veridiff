"""Offline tests for the ``veridiff`` CLI (verify, eval run, eval diff exit codes)."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from veridiff import EvidenceSpan, NliProbabilities
from veridiff.cli import main


class _CliStubNli:
    @property
    def model_id(self) -> str:
        return "cli-stub-nli"

    def score_claim_spans(
        self,
        claim_text: str,
        evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
        *,
        context_prefix: str | None = None,
        use_context: bool | None = None,
    ) -> tuple[NliProbabilities, ...]:
        if "30 days" in claim_text.lower():
            p = NliProbabilities(entailment=0.05, neutral=0.05, contradiction=0.90)
        else:
            p = NliProbabilities(entailment=0.94, neutral=0.04, contradiction=0.02)
        return tuple(p for _ in evidence_spans)


def test_cli_verify_formats_and_fail_on_contradiction(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    out_md = tmp_path / "report.md"
    code = main(
        [
            "verify",
            "--answer",
            "Returns take 14 days.",
            "--source-text",
            "Policy allows 14-day refunds.",
            "--format",
            "markdown",
            "--output",
            str(out_md),
        ],
        _nli_scorer=_CliStubNli(),
    )
    assert code == 0
    assert "SUPPORTED" in out_md.read_text(encoding="utf-8")

    code_fail = main(
        [
            "verify",
            "--answer",
            "Returns are allowed within 30 days.",
            "--source-text",
            "Returns are accepted within 14 days.",
            "--fail-on-contradiction",
            "--format",
            "json",
        ],
        _nli_scorer=_CliStubNli(),
    )
    assert code_fail == 1
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["contradiction_rate"] == pytest.approx(1.0)

    # Missing source returns exit code 2.
    assert main(["verify", "--answer", "Hello."], _nli_scorer=_CliStubNli()) == 2

    # Profile-calibrated defaults apply automatically when --tau-low/--tau-high are omitted.
    assert (
        main(
            [
                "verify",
                "--answer",
                "Returns take 14 days.",
                "--source-text",
                "Policy allows 14-day refunds.",
                "--language",
                "en_accurate",
                "--format",
                "json",
            ],
            _nli_scorer=_CliStubNli(),
        )
        == 0
    )
    acc_out = json.loads(capsys.readouterr().out)
    assert acc_out["config"]["language"] == "en_accurate"
    assert acc_out["config"]["tau_low"] == pytest.approx(0.20)
    assert acc_out["config"]["tau_high"] == pytest.approx(0.45)
    assert acc_out["config"]["max_ram_mb"] == 700

    assert (
        main(
            [
                "verify",
                "--answer",
                "Iade 14 gun.",
                "--source-text",
                "Iade 14 gun.",
                "--language",
                "multilingual",
                "--format",
                "json",
            ],
            _nli_scorer=_CliStubNli(),
        )
        == 0
    )
    tr_out = json.loads(capsys.readouterr().out)
    assert tr_out["config"]["tau_low"] == pytest.approx(0.10)
    assert tr_out["config"]["tau_high"] == pytest.approx(0.35)
    assert tr_out["config"]["max_ram_mb"] == 900


def test_cli_eval_run_and_diff_exit_codes(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    db = tmp_path / "traces.db"
    v1_file = tmp_path / "v1.jsonl"
    v2_file = tmp_path / "v2.jsonl"
    v1_file.write_text(
        json.dumps(
            {
                "case_id": "refund",
                "answer": "Returns take 14 days.",
                "sources": ["Policy allows 14-day refunds."],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    v2_file.write_text(
        json.dumps(
            {
                "case_id": "refund",
                "answer": "Returns take 30 days.",
                "sources": ["Policy allows 14-day refunds."],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert (
        main(
            [
                "eval",
                "run",
                "--dataset",
                str(v1_file),
                "--tag",
                "v1",
                "--db",
                str(db),
                "--format",
                "json",
            ],
            _nli_scorer=_CliStubNli(),
        )
        == 0
    )
    v1_out = json.loads(capsys.readouterr().out)
    assert v1_out["mean_faithfulness"] == pytest.approx(1.0)

    # Same run vs itself passes gate (exit 0).
    assert main(["eval", "diff", "v1", "v1", "--db", str(db)]) == 0
    assert "[PASSED]" in capsys.readouterr().out

    assert (
        main(
            [
                "eval",
                "run",
                "--dataset",
                str(v2_file),
                "--tag",
                "v2",
                "--db",
                str(db),
            ],
            _nli_scorer=_CliStubNli(),
        )
        == 0
    )
    capsys.readouterr()

    # Regression v1 -> v2 triggers CI exit code 1.
    assert main(["eval", "diff", "v1", "v2", "--db", str(db), "--format", "json"]) == 1
    diff_payload = json.loads(capsys.readouterr().out)
    assert diff_payload["gate_passed"] is False
    assert diff_payload["regressions"][0]["case_id"] == "refund"

    # Missing tag returns exit code 2.
    assert main(["eval", "diff", "v1", "does-not-exist", "--db", str(db)]) == 2

    # Missing --db path returns exit code 2 without creating an empty database file.
    missing_db = tmp_path / "never-created.db"
    assert main(["eval", "diff", "v1", "v1", "--db", str(missing_db)]) == 2
    assert not missing_db.exists()

    # Directory passed as --db returns exit code 2 (not uncaught traceback exit 1).
    assert main(["eval", "diff", "v1", "v1", "--db", str(tmp_path)]) == 2


def test_cli_console_entrypoint_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "veridiff", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "veridiff" in proc.stdout
    assert "eval" in proc.stdout
    assert "ui" in proc.stdout


def test_cli_ui_validates_port_and_invokes_uvicorn(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    assert main(["ui", "--port", "0"]) == 2
    assert main(["ui", "--port", "70000"]) == 2

    captured: dict[str, object] = {}

    def _fake_run(app: object, *, host: str, port: int, log_level: str) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port
        captured["log_level"] = log_level

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", _fake_run)
    db = tmp_path / "ui.db"
    code = main(["ui", "--host", "127.0.0.1", "--port", "8799", "--db", str(db), "--offline"])
    assert code == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8799
    assert captured["log_level"] == "info"
    assert "http://127.0.0.1:8799" in capsys.readouterr().out

    code_v6 = main(["ui", "--host", "::1", "--port", "8799", "--db", str(db), "--offline"])
    assert code_v6 == 0
    assert "http://[::1]:8799" in capsys.readouterr().out
