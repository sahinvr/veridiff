"""Offline contract, security, and API tests for the VeriDiff FastAPI server and static UI."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from veridiff import (
    EvidenceSpan,
    NliProbabilities,
    TraceStore,
    Verdict,
    create_app,
    run_eval,
)
from veridiff.eval import EvalCaseInput


class _ServerStubNli:
    @property
    def model_id(self) -> str:
        return "server-stub-nli"

    def score_claim_spans(
        self,
        claim_text: str,
        evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
        *,
        context_prefix: str | None = None,
        use_context: bool | None = None,
    ) -> tuple[NliProbabilities, ...]:
        lowered = claim_text.lower()
        if "30 days" in lowered or "$29" in lowered:
            p = NliProbabilities(entailment=0.04, neutral=0.06, contradiction=0.90)
        elif "phone support" in lowered:
            p = NliProbabilities(entailment=0.10, neutral=0.80, contradiction=0.10)
        else:
            p = NliProbabilities(entailment=0.93, neutral=0.05, contradiction=0.02)
        return tuple(p for _ in evidence_spans)


def _minimal_pdf_bytes(text: str) -> bytes:
    """Build a tiny valid single-page text PDF in pure Python for upload testing."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def test_static_assets_and_security_headers(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "none.db", nli_scorer=_ServerStubNli())
    with TestClient(app) as client:
        for path in ("/", "/static/theme-init.js", "/static/styles.css", "/static/app.js"):
            resp = client.get(path)
            assert resp.status_code == 200
            assert resp.headers["x-content-type-options"] == "nosniff"
            assert resp.headers["x-frame-options"] == "DENY"
            assert resp.headers["referrer-policy"] == "no-referrer"
            csp = resp.headers["content-security-policy"]
            assert "frame-ancestors 'none'" in csp
            assert "object-src 'none'" in csp
            assert "'unsafe-inline'" not in csp

        index_html = client.get("/").text
        assert "VeriDiff" in index_html
        assert 'meta name="color-scheme" content="light dark"' in index_html

        # Ensure OpenAPI / Swagger docs remain disabled on the local workbench.
        assert client.get("/openapi.json").status_code == 404
        assert client.get("/docs").status_code == 404


def test_static_js_has_no_unsafe_dom_sinks() -> None:
    static_dir = Path(__file__).resolve().parent.parent / "src" / "veridiff" / "static"
    forbidden = re.compile(
        r"\b(innerHTML|outerHTML|insertAdjacentHTML|document\.write)\b|\beval\s*\(|\bnew\s+Function\b"
    )
    for filename in ("app.js", "theme-init.js"):
        source = (static_dir / filename).read_text(encoding="utf-8")
        assert forbidden.search(source) is None, f"Unsafe DOM sink found in {filename}"


def test_health_and_demos_endpoints(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "missing.db",
        nli_scorer=_ServerStubNli(),
        local_files_only=True,
    )
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["local_files_only"] is True
        assert hdata["db_exists"] is False
        assert isinstance(hdata["peak_ram_mb"], float)
        assert isinstance(hdata["en_accurate_model_cached"], bool)

        demos = client.get("/api/demos")
        assert demos.status_code == 200
        ids = [item["id"] for item in demos.json()["demos"]]
        assert ids == ["pfandora-tr", "ragtruth-en", "clean-summary"]


def test_verify_endpoint_redaction_and_validation(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "v.db", nli_scorer=_ServerStubNli())
    with TestClient(app) as client:
        resp = client.post(
            "/api/verify",
            json={
                "answer": (
                    "Refunds take 30 days for alice@example.com. "
                    "Enterprise plans include 99.9% uptime."
                ),
                "sources": [
                    {
                        "source_id": "policy.md",
                        "format": "markdown",
                        "text": (
                            "# Policy\n\n"
                            "Refunds are accepted within 14 days for bob@example.com. "
                            "Enterprise plans include 99.9% uptime."
                        ),
                    }
                ],
                "redact_pii": True,
            },
        )
        assert resp.status_code == 200
        body = resp.text
        assert "alice@example.com" not in body
        assert "bob@example.com" not in body
        assert "[REDACTED_EMAIL]" in body

        payload = resp.json()
        assert payload["source_chunks"][0]["source_id"] == "policy.md"
        verdicts = [c["verdict"] for c in payload["report"]["claims"]]
        assert Verdict.CONTRADICTED.value in verdicts
        assert Verdict.SUPPORTED.value in verdicts

        # Invalid thresholds (tau_low >= tau_high) rejected with 422.
        bad_tau = client.post(
            "/api/verify",
            json={
                "answer": "Hello.",
                "sources": ["Hello world."],
                "tau_low": 0.8,
                "tau_high": 0.4,
            },
        )
        assert bad_tau.status_code == 422

        # en_accurate profile resolves calibrated defaults (0.20 / 0.45 / 700 MB).
        acc_resp = client.post(
            "/api/verify",
            json={
                "answer": "Returns take 14 days.",
                "sources": ["Returns are accepted within 14 days."],
                "language": "en_accurate",
            },
        )
        assert acc_resp.status_code == 200
        acc_cfg = acc_resp.json()["report"]["config"]
        assert acc_cfg["language"] == "en_accurate"
        assert acc_cfg["tau_low"] == pytest.approx(0.20)
        assert acc_cfg["tau_high"] == pytest.approx(0.45)
        assert acc_cfg["max_ram_mb"] == 700

        # Single-bound override conflicting with profile default rejected with 422.
        bad_single_tau = client.post(
            "/api/verify",
            json={
                "answer": "Hello.",
                "sources": ["Hello world."],
                "language": "multilingual",
                "tau_low": 0.50,
            },
        )
        assert bad_single_tau.status_code == 422

        # Unknown fields rejected (extra="forbid").
        extra = client.post(
            "/api/verify",
            json={
                "answer": "Hello.",
                "sources": ["Hello world."],
                "enable_llm_judge": True,
            },
        )
        assert extra.status_code == 422

        # Oversized combined sources rejected with 413.
        too_big = client.post(
            "/api/verify",
            json={
                "answer": "Test claim.",
                "sources": ["a" * (2 * 1024 * 1024 + 10)],
            },
        )
        assert too_big.status_code == 413


def test_verify_endpoint_offline_missing_model_returns_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _raise_missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("Model not cached locally.")

    import veridiff.server as server_mod

    monkeypatch.setattr(server_mod, "OnnxNliScorer", _raise_missing)
    app = create_app(db_path=tmp_path / "offline.db", local_files_only=True)
    with TestClient(app) as client:
        resp = client.post(
            "/api/verify",
            json={"answer": "Returns take 14 days.", "sources": ["Returns take 14 days."]},
        )
        assert resp.status_code == 503
        assert "not cached" in resp.json()["detail"].lower()


def test_verify_upload_formats_sanitization_and_limits(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "u.db",
        nli_scorer=_ServerStubNli(),
        max_upload_bytes=64 * 1024,
    )
    with TestClient(app) as client:
        # Path traversal filename must be stripped to basename.
        md_resp = client.post(
            "/api/verify/upload",
            data={"answer": "Returns take 14 days."},
            files=[
                (
                    "files",
                    (
                        "../../etc/policy.md",
                        b"# Returns\n\nReturns are accepted within 14 days.",
                        "text/markdown",
                    ),
                )
            ],
        )
        assert md_resp.status_code == 200
        assert md_resp.json()["source_chunks"][0]["source_id"] == "policy.md"

        # JSON chunk upload.
        json_bytes = json.dumps(
            [{"source_id": "kb.json", "text": "Returns are accepted within 14 days."}]
        ).encode("utf-8")
        json_resp = client.post(
            "/api/verify/upload",
            data={"answer": "Returns take 14 days."},
            files=[("files", ("chunks.json", json_bytes, "application/json"))],
        )
        assert json_resp.status_code == 200
        assert json_resp.json()["source_chunks"][0]["source_id"] == "kb.json"

        # Valid text PDF upload.
        pdf_bytes = _minimal_pdf_bytes("Returns are accepted within 14 days.")
        pdf_resp = client.post(
            "/api/verify/upload",
            data={"answer": "Returns take 14 days."},
            files=[("files", ("guide.pdf", pdf_bytes, "application/pdf"))],
        )
        assert pdf_resp.status_code == 200
        assert pdf_resp.json()["source_chunks"][0]["page_num"] == 1

        # Unsupported extension rejected with 400.
        bad_ext = client.post(
            "/api/verify/upload",
            data={"answer": "Returns take 14 days."},
            files=[("files", ("malware.exe", b"MZ", "application/octet-stream"))],
        )
        assert bad_ext.status_code == 400

        # Invalid UTF-8 rejected with 400.
        bad_utf8 = client.post(
            "/api/verify/upload",
            data={"answer": "Returns take 14 days."},
            files=[("files", ("notes.txt", b"\xff\xfe", "text/plain"))],
        )
        assert bad_utf8.status_code == 400

        # Oversized upload rejected with 413.
        too_large = client.post(
            "/api/verify/upload",
            data={"answer": "Returns take 14 days."},
            files=[("files", ("big.txt", b"x" * (65 * 1024), "text/plain"))],
        )
        assert too_large.status_code == 413

        # Combined multi-file upload exceeding max_upload_bytes rejected with 413.
        combined_large = client.post(
            "/api/verify/upload",
            data={"answer": "Returns take 14 days."},
            files=[
                ("files", ("a.txt", b"x" * (40 * 1024), "text/plain")),
                ("files", ("b.txt", b"y" * (40 * 1024), "text/plain")),
            ],
        )
        assert combined_large.status_code == 413

        # NaN thresholds and inverted tau_low >= tau_high rejected with 422 (never 500).
        nan_tau = client.post(
            "/api/verify/upload",
            data={"answer": "Returns take 14 days.", "tau_low": "nan"},
            files=[("files", ("ok.txt", b"Returns take 14 days.", "text/plain"))],
        )
        assert nan_tau.status_code == 422

        bad_tau = client.post(
            "/api/verify/upload",
            data={"answer": "Returns take 14 days.", "tau_low": "0.8", "tau_high": "0.4"},
            files=[("files", ("ok.txt", b"Returns take 14 days.", "text/plain"))],
        )
        assert bad_tau.status_code == 422

        # Upload endpoint honors multilingual calibrated defaults when tau omitted.
        multi_up = client.post(
            "/api/verify/upload",
            data={"answer": "Iade suresi 14 gun.", "language": "multilingual"},
            files=[("files", ("tr.txt", b"Iade suresi 14 gun.", "text/plain"))],
        )
        assert multi_up.status_code == 200
        multi_cfg = multi_up.json()["report"]["config"]
        assert multi_cfg["tau_low"] == pytest.approx(0.10)
        assert multi_cfg["tau_high"] == pytest.approx(0.35)
        assert multi_cfg["max_ram_mb"] == 900

        # Upload endpoint honors redact_pii=True on both report and source_chunks.
        pii_resp = client.post(
            "/api/verify/upload",
            data={"answer": "Contact alice@example.com for 14-day returns.", "redact_pii": "true"},
            files=[
                (
                    "files",
                    ("pii.txt", b"Contact bob@example.com for 14-day returns.", "text/plain"),
                )
            ],
        )
        assert pii_resp.status_code == 200
        assert "alice@example.com" not in pii_resp.text
        assert "bob@example.com" not in pii_resp.text
        assert "[REDACTED_EMAIL]" in pii_resp.text


def test_eval_runs_diff_demo_and_markdown_export(tmp_path: Path) -> None:
    db = tmp_path / "eval.db"
    app = create_app(db_path=db, nli_scorer=_ServerStubNli())
    with TestClient(app) as client:
        # Missing DB yields empty list cleanly without creating an empty DB file.
        empty = client.get("/api/eval/runs")
        assert empty.status_code == 200
        assert empty.json() == {"runs": []}
        assert not db.exists()
        assert client.get("/api/eval/runs/missing").status_code == 404

        # Demo diff works even with zero stored runs.
        demo_diff = client.get("/api/eval/demo-diff")
        assert demo_diff.status_code == 200
        dd = demo_diff.json()
        assert dd["is_demo"] is True
        assert dd["diff"]["gate_passed"] is False
        assert len(dd["cases"]) == 3

        # Seed real v1 & v2 runs into SQLite.
        with TraceStore(db) as store:
            run_eval(
                [
                    EvalCaseInput(
                        case_id="refund",
                        answer="Returns take 14 days.",
                        sources=("Returns are accepted within 14 days.",),
                    )
                ],
                run_tag="v1",
                store=store,
                nli_scorer=_ServerStubNli(),
            )
            run_eval(
                [
                    EvalCaseInput(
                        case_id="refund",
                        answer="Returns take 30 days.",
                        sources=("Returns are accepted within 14 days.",),
                    )
                ],
                run_tag="v2",
                store=store,
                nli_scorer=_ServerStubNli(),
            )

        runs_resp = client.get("/api/eval/runs")
        assert runs_resp.status_code == 200
        tags = {item["run_tag"] for item in runs_resp.json()["runs"]}
        assert tags == {"v1", "v2"}

        detail_resp = client.get("/api/eval/runs/v1")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["summary"]["run_tag"] == "v1"
        assert len(detail_resp.json()["cases"]) == 1

        diff_resp = client.get("/api/eval/diff", params={"baseline": "v1", "candidate": "v2"})
        assert diff_resp.status_code == 200
        diff_data = diff_resp.json()
        assert diff_data["is_demo"] is False
        assert diff_data["diff"]["gate_passed"] is False
        assert diff_data["cases"][0]["status"] == "regression"

        assert (
            client.get(
                "/api/eval/diff", params={"baseline": "v1", "candidate": "unknown"}
            ).status_code
            == 404
        )

        # NaN query params rejected with 422 (never unhandled HTTP 500).
        assert (
            client.get(
                "/api/eval/diff",
                params={"baseline": "v1", "candidate": "v2", "min_faithfulness": "nan"},
            ).status_code
            == 422
        )
        assert (
            client.get(
                "/api/eval/diff",
                params={"baseline": "v1", "candidate": "v2", "max_faithfulness_drop": "nan"},
            ).status_code
            == 422
        )

        # Markdown export for both verify report and eval diff.
        v_resp = client.post(
            "/api/verify",
            json={"answer": "Returns take 14 days.", "sources": ["Returns take 14 days."]},
        )
        assert v_resp.status_code == 200
        md_verify = client.post(
            "/api/export/markdown",
            json={"kind": "verify", "report": v_resp.json()["report"]},
        )
        assert md_verify.status_code == 200
        assert "veridiff-report.md" in md_verify.headers["content-disposition"]
        assert "# VeriDiff Verification Report" in md_verify.text

        md_diff = client.post(
            "/api/export/markdown",
            json={"kind": "eval_diff", "diff": diff_data["diff"]},
        )
        assert md_diff.status_code == 200
        assert "veridiff-eval-diff.md" in md_diff.headers["content-disposition"]
        assert "# VeriDiff Eval Diff" in md_diff.text

        # Mismatched export payload rejected with 422.
        assert client.post("/api/export/markdown", json={"kind": "verify"}).status_code == 422
        # Supplying both report and diff together is rejected (strict XOR).
        assert (
            client.post(
                "/api/export/markdown",
                json={
                    "kind": "verify",
                    "report": v_resp.json()["report"],
                    "diff": diff_data["diff"],
                },
            ).status_code
            == 422
        )


def test_security_origin_guard_preparse_cap_readonly_db_and_memory_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from veridiff.schemas import LanguageProfile
    from veridiff.server import _ScorerPool

    db = tmp_path / "ro_server.db"
    with TraceStore(db) as store:
        run_eval(
            [
                EvalCaseInput(
                    case_id="c1",
                    answer="Returns take 14 days.",
                    sources=("Returns take 14 days.",),
                )
            ],
            run_tag="ro-v1",
            store=store,
            nli_scorer=_ServerStubNli(),
        )

    if os.name == "posix":
        db.chmod(0o444)
    try:
        app = create_app(db_path=db, nli_scorer=_ServerStubNli())
        with TestClient(app) as client:
            # Read-only DB works cleanly via ?mode=ro.
            assert client.get("/api/eval/runs").status_code == 200
            assert client.get("/api/eval/runs/ro-v1").status_code == 200

            # Cross-origin POST blocked with 403 (security headers preserved).
            csrf = client.post(
                "/api/verify",
                headers={"Origin": "https://evil.example"},
                json={"answer": "Test.", "sources": ["Test."]},
            )
            assert csrf.status_code == 403
            assert csrf.headers["x-frame-options"] == "DENY"

            # Same-origin POST allowed.
            same = client.post(
                "/api/verify",
                headers={"Origin": "http://testserver"},
                json={"answer": "Returns take 14 days.", "sources": ["Returns take 14 days."]},
            )
            assert same.status_code == 200

            # Oversized Content-Length rejected pre-parse with 413.
            big = client.post(
                "/api/verify",
                headers={
                    "Content-Length": str(5 * 1024 * 1024),
                    "Content-Type": "application/json",
                },
                content=b"{}",
            )
            assert big.status_code == 413
    finally:
        if os.name == "posix":
            db.chmod(0o600)

    # MemoryError maps to HTTP 507.
    class _OomNli(_ServerStubNli):
        def score_claim_spans(
            self,
            claim_text: str,
            evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
            *,
            context_prefix: str | None = None,
            use_context: bool | None = None,
        ) -> tuple[NliProbabilities, ...]:
            raise MemoryError("RAM cap exceeded")

    oom_app = create_app(db_path=tmp_path / "oom.db", nli_scorer=_OomNli())
    with TestClient(oom_app) as client:
        oom_resp = client.post(
            "/api/verify",
            json={"answer": "Returns take 14 days.", "sources": ["Returns take 14 days."]},
        )
        assert oom_resp.status_code == 507

    # _ScorerPool closes previous owned scorer when switching language profiles.
    created: list[_FakeOwnedScorer] = []

    class _FakeOwnedScorer:
        def __init__(self, *, language: LanguageProfile, **_: object) -> None:
            self.language = language
            self.closed = False
            created.append(self)

        @property
        def model_id(self) -> str:
            return f"fake-{self.language.value}"

        def score_claim_spans(
            self, *args: object, **kwargs: object
        ) -> tuple[NliProbabilities, ...]:
            return ()

        def close(self) -> None:
            self.closed = True

    import veridiff.server as server_mod

    monkeypatch.setattr(server_mod, "OnnxNliScorer", _FakeOwnedScorer)
    pool = _ScorerPool(injected_scorer=None, local_files_only=True, strict_ram_guard=False)
    with pool.lock:
        s1 = pool.get_locked(LanguageProfile.EN, 500)
        s2 = pool.get_locked(LanguageProfile.MULTILINGUAL, 500)
    assert s1 is not s2
    assert created[0].closed is True
    assert created[1].closed is False
    pool.close()
    assert created[1].closed is True


def test_verify_endpoint_handles_concurrent_requests(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    app = create_app(db_path=tmp_path / "concurrent.db", nli_scorer=_ServerStubNli())
    with TestClient(app) as client:

        def _call(idx: int) -> tuple[int, dict[str, object]]:
            resp = client.post(
                "/api/verify",
                json={
                    "answer": f"Refunds take 14 days for order {idx}.",
                    "sources": ["Policy allows a 14-day refund window."],
                },
            )
            return resp.status_code, resp.json()

        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(executor.map(_call, range(6)))

    assert len(results) == 6
    for status, payload in results:
        assert status == 200
        report = payload["report"]
        assert isinstance(report, dict)
        assert isinstance(report["claims"], list)
        assert len(report["claims"]) >= 1
