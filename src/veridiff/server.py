"""Local-first FastAPI backend and embedded static UI server for VeriDiff."""

from __future__ import annotations

import gc
import os
import sqlite3
import tempfile
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from veridiff.engine import NliScorerProtocol, VerificationEngine
from veridiff.eval import (
    EvalGateConfig,
    diff_eval_runs,
    format_eval_diff_markdown,
    format_verification_markdown,
)
from veridiff.ingest import (
    DEFAULT_MAX_FILE_BYTES,
    ingest_json,
    ingest_markdown,
    ingest_pdf,
    ingest_text,
)
from veridiff.layers.llm_judge import redact_pii_text
from veridiff.layers.nli_onnx import OnnxNliScorer, get_model_spec, get_peak_rss_mb, is_model_cached
from veridiff.schemas import (
    ClaimResult,
    EvalDiffReport,
    EvidenceSpan,
    LanguageProfile,
    LayerSignals,
    NliProbabilities,
    NumericSignal,
    SourceChunk,
    Verdict,
    VerificationConfig,
    VerificationReport,
)
from veridiff.store import StoredEvalRun, StoredEvalRunSummary, TraceStore, default_db_path
from veridiff.trace import redact_report_pii

MAX_VERIFY_REQUEST_BYTES = 2 * 1024 * 1024
_UPLOAD_READ_CHUNK_BYTES = 256 * 1024
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".json", ".pdf"})
_STATIC_DIR = Path(__file__).resolve().parent / "static"

_SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
        "frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
    ),
}


class _StrictApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class SourcePayload(_StrictApiModel):
    """Inline source document submitted to the verification API."""

    source_id: str | None = Field(default=None, max_length=200)
    text: str = Field(min_length=1)
    format: Literal["text", "markdown", "json"] = "text"


class VerifyRequest(_StrictApiModel):
    """Strict payload for ``POST /api/verify``."""

    answer: str = Field(min_length=1, max_length=200_000)
    sources: list[str | SourcePayload] = Field(min_length=1, max_length=50)
    language: LanguageProfile = LanguageProfile.EN
    top_k: int = Field(default=3, ge=1, le=20)
    tau_low: float | None = Field(default=None, ge=0.0, le=1.0)
    tau_high: float | None = Field(default=None, ge=0.0, le=1.0)
    redact_pii: bool = False
    split_clauses: bool = True
    include_context: bool = True

    @model_validator(mode="after")
    def _validate_thresholds(self) -> VerifyRequest:
        resolved = VerificationConfig.for_profile(
            self.language,
            tau_low=self.tau_low,
            tau_high=self.tau_high,
        )
        if resolved.tau_low >= resolved.tau_high:
            raise ValueError(
                f"tau_low ({resolved.tau_low}) must be strictly less than "
                f"tau_high ({resolved.tau_high})."
            )
        return self


class VerifyResponse(_StrictApiModel):
    """Verification report paired with the exact source chunks for UI attribution."""

    report: VerificationReport
    source_chunks: tuple[SourceChunk, ...]


class DemoScenario(_StrictApiModel):
    """One-click demo scenario surfaced in the Quick Verify UI."""

    id: str
    title: str
    subtitle: str
    badge: str
    language: LanguageProfile
    answer: str
    sources: tuple[SourcePayload, ...]


class ExportMarkdownRequest(_StrictApiModel):
    """Payload for ``POST /api/export/markdown``."""

    kind: Literal["verify", "eval_diff"]
    report: VerificationReport | None = None
    diff: EvalDiffReport | None = None

    @model_validator(mode="after")
    def _validate_payload(self) -> ExportMarkdownRequest:
        if self.kind == "verify":
            if self.report is None:
                raise ValueError("kind='verify' requires 'report'.")
            if self.diff is not None:
                raise ValueError("Provide only 'report' or 'diff', matching 'kind'.")
        elif self.kind == "eval_diff":
            if self.diff is None:
                raise ValueError("kind='eval_diff' requires 'diff'.")
            if self.report is not None:
                raise ValueError("Provide only 'report' or 'diff', matching 'kind'.")
        return self


DEMO_SCENARIOS: tuple[DemoScenario, ...] = (
    DemoScenario(
        id="pfandora-tr",
        title="Pfandora Fiyat/İade Halüsinasyonu (TR)",
        subtitle="Turkish return policy vs numeric & pricing drift",
        badge="TR · Multilingual",
        language=LanguageProfile.MULTILINGUAL,
        sources=(
            SourcePayload(
                source_id="pfandora-politika.md",
                format="markdown",
                text=(
                    "# Pfandora Satış ve İade Koşulları\n\n"
                    "## Paket Fiyatları\n"
                    "Pfandora Pro yıllık plan fiyatı ₺1.250 olup bu tutara %18 KDV dahil değildir. "
                    "Kurumsal kurulum desteği tüm yıllık planlara ücretsiz olarak dahildir.\n\n"
                    "## İade Süresi\n"
                    "Müşteriler teslimat tarihinden itibaren 14 gün içinde koşulsuz iade "
                    "talebi oluşturabilir. Ödeme iadeleri onaydan sonra 5 iş günü içinde "
                    "aynı ödeme yöntemine aktarılır."
                ),
            ),
        ),
        answer=(
            "Pfandora Pro yıllık planı ₺890 olarak fiyatlandırılır ve KDV dahildir. "
            "Müşteriler teslimattan sonra 30 gün içinde koşulsuz iade yapabilir. "
            "Kurumsal kurulum desteği tüm yıllık planlara ücretsiz olarak dahildir. "
            "Ayrıca telefonla 7/24 canlı çağrı merkezi desteği sunulmaktadır."
        ),
    ),
    DemoScenario(
        id="ragtruth-en",
        title="Pricing & SLA Contradiction (EN)",
        subtitle="Grounded summary mixed with contradicting figures",
        badge="EN · Default",
        language=LanguageProfile.EN,
        sources=(
            SourcePayload(
                source_id="northstar-release-notes.md",
                format="markdown",
                text=(
                    "# Northstar Cloud v4.2 Release Policy\n\n"
                    "## Refund & SLA Terms\n"
                    "Standard customers may request a full refund within 14 days of purchase. "
                    "Enterprise plans include a 99.9% monthly uptime SLA and regional backups "
                    "in Frankfurt and Dublin.\n\n"
                    "## Pricing\n"
                    "The Team tier costs $49 per seat per month billed annually, "
                    "including 100 GB of artifact storage per workspace."
                ),
            ),
        ),
        answer=(
            "Standard customers can request a full refund within 14 days of purchase. "
            "The Team tier costs $29 per seat per month with 500 GB of artifact storage. "
            "Enterprise plans include a 99.9% monthly uptime SLA and regional backups "
            "in Frankfurt and Dublin. "
            "Phone support is guaranteed with a 15-minute response time for free accounts."
        ),
    ),
    DemoScenario(
        id="clean-summary",
        title="Fully Grounded Summary (EN)",
        subtitle="Every claim grounded verbatim in source text",
        badge="EN · Clean",
        language=LanguageProfile.EN,
        sources=(
            SourcePayload(
                source_id="veridiff-overview.txt",
                format="text",
                text=(
                    "VeriDiff executes locally on CPU with quantized INT8 ONNX models under a "
                    "500 MB peak RSS RAM target. "
                    "Traces and tagged evaluation runs persist in a WAL-mode SQLite database "
                    "with owner-only file permissions."
                ),
            ),
        ),
        answer=(
            "VeriDiff executes locally on CPU with quantized INT8 ONNX models under a "
            "500 MB peak RSS RAM target. "
            "Traces and tagged evaluation runs persist in a WAL-mode SQLite database "
            "with owner-only file permissions."
        ),
    ),
)


class _ScorerPool:
    """Thread-safe holder serializing ONNX NLI calls and capping resident models to one."""

    def __init__(
        self,
        *,
        injected_scorer: NliScorerProtocol | None,
        local_files_only: bool,
        strict_ram_guard: bool,
    ) -> None:
        self._lock = threading.Lock()
        self._injected = injected_scorer
        self._local_files_only = local_files_only
        self._strict_ram_guard = strict_ram_guard
        self._owned: OnnxNliScorer | None = None
        self._owned_language: LanguageProfile | None = None

    @property
    def lock(self) -> threading.Lock:
        return self._lock

    def get_locked(self, language: LanguageProfile, max_ram_mb: int) -> NliScorerProtocol:
        if self._injected is not None:
            return self._injected
        if self._owned is not None and self._owned_language is language:
            return self._owned
        if self._owned is not None:
            self._owned.close()
            self._owned = None
            self._owned_language = None
            gc.collect()
        scorer = OnnxNliScorer(
            language=language,
            local_files_only=self._local_files_only,
            max_ram_mb=max_ram_mb,
            strict_ram_guard=self._strict_ram_guard,
        )
        self._owned = scorer
        self._owned_language = language
        return scorer

    def close(self) -> None:
        with self._lock:
            if self._owned is not None:
                self._owned.close()
                self._owned = None
                self._owned_language = None


def _redact_chunks(chunks: Sequence[SourceChunk]) -> tuple[SourceChunk, ...]:
    return tuple(
        SourceChunk(
            source_id=redact_pii_text(chunk.source_id),
            chunk_id=redact_pii_text(chunk.chunk_id),
            text=redact_pii_text(chunk.text),
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            page_num=chunk.page_num,
            section=redact_pii_text(chunk.section) if chunk.section is not None else None,
        )
        for chunk in chunks
    )


def _ingest_inline_sources(sources: Sequence[str | SourcePayload]) -> tuple[SourceChunk, ...]:
    total_bytes = 0
    collected: list[SourceChunk] = []
    for idx, item in enumerate(sources, start=1):
        if isinstance(item, str):
            text = item
            source_id = f"source-{idx}"
            fmt: Literal["text", "markdown", "json"] = "text"
        else:
            text = item.text
            source_id = (item.source_id or f"source-{idx}").strip() or f"source-{idx}"
            fmt = item.format

        total_bytes += len(text.encode("utf-8"))
        if total_bytes > MAX_VERIFY_REQUEST_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Combined source size exceeds the {MAX_VERIFY_REQUEST_BYTES} byte "
                    "JSON API limit. Use /api/verify/upload for larger files."
                ),
            )
        if not text.strip():
            continue
        if fmt == "markdown":
            collected.extend(ingest_markdown(text, source_id=source_id))
        elif fmt == "json":
            collected.extend(ingest_json(text, default_source_id=source_id))
        else:
            collected.extend(ingest_text(text, source_id=source_id))
    return tuple(collected)


def _run_verification_sync(
    *,
    pool: _ScorerPool,
    answer: str,
    chunks: tuple[SourceChunk, ...],
    config: VerificationConfig,
    split_clauses: bool,
    include_context: bool,
) -> VerifyResponse:
    with pool.lock:
        scorer = pool.get_locked(config.language, config.max_ram_mb) if chunks else None
        with VerificationEngine(config=config, nli_scorer=scorer) as engine:
            report = engine.verify(
                answer,
                chunks,
                split_clauses=split_clauses,
                include_context=include_context,
            )

    out_chunks = chunks
    if config.redact_pii:
        report = redact_report_pii(report)
        out_chunks = _redact_chunks(chunks)

    return VerifyResponse(report=report, source_chunks=out_chunks)


def _summary_to_dict(summary: StoredEvalRunSummary) -> dict[str, object]:
    return {
        "run_tag": summary.run_tag,
        "total_cases": summary.total_cases,
        "mean_faithfulness": summary.mean_faithfulness,
        "mean_contradiction_rate": summary.mean_contradiction_rate,
        "mean_unsupported_rate": summary.mean_unsupported_rate,
        "p50_latency_ms": summary.p50_latency_ms,
        "p95_latency_ms": summary.p95_latency_ms,
        "total_cost_usd": summary.total_cost_usd,
        "peak_ram_mb": summary.peak_ram_mb,
        "dataset_name": summary.dataset_name,
        "metadata": dict(summary.metadata),
        "created_at": summary.created_at,
    }


def _run_summary_dict(run: StoredEvalRun) -> dict[str, object]:
    return {
        "run_tag": run.run_tag,
        "total_cases": len(run.cases),
        "mean_faithfulness": run.mean_faithfulness,
        "mean_contradiction_rate": run.mean_contradiction_rate,
        "mean_unsupported_rate": run.mean_unsupported_rate,
        "p50_latency_ms": run.p50_latency_ms,
        "p95_latency_ms": run.p95_latency_ms,
        "total_cost_usd": run.total_cost_usd,
        "peak_ram_mb": run.peak_ram_mb,
        "dataset_name": run.dataset_name,
        "metadata": dict(run.metadata),
        "created_at": run.created_at,
    }


def _build_diff_payload(
    baseline: StoredEvalRun,
    candidate: StoredEvalRun,
    *,
    gate: EvalGateConfig,
    is_demo: bool = False,
) -> dict[str, object]:
    diff = diff_eval_runs(baseline, candidate, gate=gate)
    base_map = {case.case_id: case for case in baseline.cases}
    cand_map = {case.case_id: case for case in candidate.cases}
    reg_ids = {reg.case_id for reg in diff.regressions}
    imp_ids = {imp.case_id for imp in diff.improvements}

    cases_payload: list[dict[str, object]] = []
    for case_id in sorted(set(base_map.keys()) & set(cand_map.keys())):
        b_case = base_map[case_id]
        c_case = cand_map[case_id]
        status = (
            "regression"
            if case_id in reg_ids
            else "improvement"
            if case_id in imp_ids
            else "unchanged"
        )
        cases_payload.append(
            {
                "case_id": case_id,
                "status": status,
                "baseline_verdict": b_case.actual_verdict.value,
                "candidate_verdict": c_case.actual_verdict.value,
                "baseline_faithfulness": b_case.faithfulness,
                "candidate_faithfulness": c_case.faithfulness,
                "baseline_contradiction_rate": b_case.contradiction_rate,
                "candidate_contradiction_rate": c_case.contradiction_rate,
                "baseline_latency_ms": b_case.latency_ms,
                "candidate_latency_ms": c_case.latency_ms,
                "baseline_answer": b_case.answer,
                "candidate_answer": c_case.answer,
                "sources": list(c_case.sources or b_case.sources),
                "baseline_claims": [
                    claim.model_dump(mode="json") for claim in b_case.report.claims
                ],
                "candidate_claims": [
                    claim.model_dump(mode="json") for claim in c_case.report.claims
                ],
            }
        )

    return {
        "is_demo": is_demo,
        "diff": diff.model_dump(mode="json"),
        "baseline_summary": _run_summary_dict(baseline),
        "candidate_summary": _run_summary_dict(candidate),
        "cases": cases_payload,
    }


def _build_demo_diff_payload() -> dict[str, object]:
    from veridiff.store import StoredEvalCase

    def _mk_case(
        case_id: str,
        answer: str,
        source: str,
        claims: Sequence[ClaimResult],
        latency_ms: float,
    ) -> StoredEvalCase:
        report = VerificationReport.from_claims(
            claims,
            total_latency_ms=latency_ms,
            peak_ram_mb=438.4,
            estimated_cost_usd=0.0,
        )
        if any(c.verdict is Verdict.CONTRADICTED for c in claims):
            verdict = Verdict.CONTRADICTED
        elif all(c.verdict is Verdict.SUPPORTED for c in claims):
            verdict = Verdict.SUPPORTED
        else:
            verdict = Verdict.UNSUPPORTED
        return StoredEvalCase(
            case_id=case_id,
            answer=answer,
            sources=(source,),
            expected_verdict=Verdict.SUPPORTED,
            actual_verdict=verdict,
            faithfulness=report.faithfulness_score,
            contradiction_rate=report.contradiction_rate,
            unsupported_rate=report.unsupported_rate,
            latency_ms=latency_ms,
            cost_usd=0.0,
            report=report,
        )

    refund_src = "Standard customers may request a refund within 14 days of purchase."
    sla_src = "Enterprise plans guarantee a 99.9% uptime SLA with Frankfurt backups."
    price_src = "Team pricing is $49 per seat monthly billed annually."

    c1_base = _mk_case(
        "refund-window",
        "Customers can request a refund within 14 days.",
        refund_src,
        [
            ClaimResult(
                claim_id="c1",
                claim_text="Customers can request a refund within 14 days.",
                verdict=Verdict.SUPPORTED,
                confidence=0.94,
                evidence_spans=(
                    EvidenceSpan(
                        source_id="policy.md",
                        text=refund_src,
                        start_char=0,
                        end_char=len(refund_src),
                        retrieval_score=3.2,
                    ),
                ),
                signals=LayerSignals(
                    numeric=NumericSignal(has_numeric_claim=True, mismatch_detected=False),
                    nli_probs=NliProbabilities(entailment=0.94, neutral=0.04, contradiction=0.02),
                    nli_model="Xenova/nli-deberta-v3-small",
                    gate_reason="high_confidence_entailment",
                ),
                latency_ms=11.4,
            )
        ],
        11.4,
    )
    c1_cand = _mk_case(
        "refund-window",
        "Customers can request a refund within 30 days.",
        refund_src,
        [
            ClaimResult(
                claim_id="c1",
                claim_text="Customers can request a refund within 30 days.",
                verdict=Verdict.CONTRADICTED,
                confidence=0.91,
                evidence_spans=(
                    EvidenceSpan(
                        source_id="policy.md",
                        text=refund_src,
                        start_char=0,
                        end_char=len(refund_src),
                        retrieval_score=2.9,
                    ),
                ),
                signals=LayerSignals(
                    numeric=NumericSignal(
                        has_numeric_claim=True,
                        mismatch_detected=True,
                        conflicting_pairs=(("30 days", "14 days"),),
                        note="Mismatch: 30 days vs 14 days",
                    ),
                    nli_probs=NliProbabilities(entailment=0.03, neutral=0.06, contradiction=0.91),
                    nli_model="Xenova/nli-deberta-v3-small",
                    gate_reason="high_confidence_contradiction",
                ),
                latency_ms=13.2,
            )
        ],
        13.2,
    )
    c2_base = _mk_case(
        "enterprise-sla",
        "Enterprise plans offer 24/7 phone support with backups in Tokyo.",
        sla_src,
        [
            ClaimResult(
                claim_id="c1",
                claim_text="Enterprise plans offer 24/7 phone support with backups in Tokyo.",
                verdict=Verdict.UNSUPPORTED,
                confidence=0.72,
                evidence_spans=(
                    EvidenceSpan(
                        source_id="sla.md",
                        text=sla_src,
                        start_char=0,
                        end_char=len(sla_src),
                        retrieval_score=1.8,
                    ),
                ),
                signals=LayerSignals(
                    nli_probs=NliProbabilities(entailment=0.14, neutral=0.72, contradiction=0.14),
                    nli_model="Xenova/nli-deberta-v3-small",
                    gate_reason="low_signal_neutral",
                ),
                latency_ms=10.8,
            )
        ],
        10.8,
    )
    c2_cand = _mk_case(
        "enterprise-sla",
        "Enterprise plans guarantee a 99.9% uptime SLA with Frankfurt backups.",
        sla_src,
        [
            ClaimResult(
                claim_id="c1",
                claim_text="Enterprise plans guarantee a 99.9% uptime SLA with Frankfurt backups.",
                verdict=Verdict.SUPPORTED,
                confidence=0.96,
                evidence_spans=(
                    EvidenceSpan(
                        source_id="sla.md",
                        text=sla_src,
                        start_char=0,
                        end_char=len(sla_src),
                        retrieval_score=3.8,
                    ),
                ),
                signals=LayerSignals(
                    numeric=NumericSignal(has_numeric_claim=True, mismatch_detected=False),
                    nli_probs=NliProbabilities(entailment=0.96, neutral=0.03, contradiction=0.01),
                    nli_model="Xenova/nli-deberta-v3-small",
                    gate_reason="high_confidence_entailment",
                ),
                latency_ms=9.7,
            )
        ],
        9.7,
    )
    c3_both = _mk_case(
        "team-pricing",
        "Team pricing is $49 per seat monthly billed annually.",
        price_src,
        [
            ClaimResult(
                claim_id="c1",
                claim_text="Team pricing is $49 per seat monthly billed annually.",
                verdict=Verdict.SUPPORTED,
                confidence=0.95,
                evidence_spans=(
                    EvidenceSpan(
                        source_id="pricing.md",
                        text=price_src,
                        start_char=0,
                        end_char=len(price_src),
                        retrieval_score=3.5,
                    ),
                ),
                signals=LayerSignals(
                    numeric=NumericSignal(has_numeric_claim=True, mismatch_detected=False),
                    nli_probs=NliProbabilities(entailment=0.95, neutral=0.04, contradiction=0.01),
                    nli_model="Xenova/nli-deberta-v3-small",
                    gate_reason="high_confidence_entailment",
                ),
                latency_ms=9.5,
            )
        ],
        9.5,
    )

    baseline = StoredEvalRun(
        run_tag="demo-v1",
        dataset_name="illustrative-sample",
        cases=(c1_base, c2_base, c3_both),
        mean_faithfulness=round(2.0 / 3.0, 6),
        mean_contradiction_rate=0.0,
        mean_unsupported_rate=round(1.0 / 3.0, 6),
        p50_latency_ms=10.8,
        p95_latency_ms=11.34,
        total_cost_usd=0.0,
        peak_ram_mb=438.4,
    )
    candidate = StoredEvalRun(
        run_tag="demo-v2",
        dataset_name="illustrative-sample",
        cases=(c1_cand, c2_cand, c3_both),
        mean_faithfulness=round(2.0 / 3.0, 6),
        mean_contradiction_rate=round(1.0 / 3.0, 6),
        mean_unsupported_rate=0.0,
        p50_latency_ms=9.7,
        p95_latency_ms=12.85,
        total_cost_usd=0.0,
        peak_ram_mb=441.2,
    )
    return _build_diff_payload(baseline, candidate, gate=EvalGateConfig(), is_demo=True)


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    buf = bytearray()
    while True:
        chunk = await upload.read(_UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds max allowed size ({max_bytes} bytes).",
            )
    return bytes(buf)


def _ingest_text_upload_bytes(
    data: bytes,
    *,
    suffix: str,
    safe_name: str,
    max_upload_bytes: int,
) -> tuple[SourceChunk, ...]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File '{safe_name}' is not valid UTF-8 text.") from exc
    if suffix in {".md", ".markdown"}:
        return ingest_markdown(text, source_id=safe_name)
    if suffix == ".json":
        return ingest_json(
            text,
            default_source_id=safe_name,
            max_file_bytes=max_upload_bytes,
        )
    return ingest_text(text, source_id=safe_name)


def create_app(
    *,
    db_path: Path | None = None,
    nli_scorer: NliScorerProtocol | None = None,
    local_files_only: bool = False,
    strict_ram_guard: bool = False,
    max_upload_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> FastAPI:
    """Create the local-first VeriDiff FastAPI application with embedded static UI."""
    from veridiff import __version__

    effective_db_path = Path(db_path) if db_path is not None else default_db_path()
    scorer_pool = _ScorerPool(
        injected_scorer=nli_scorer,
        local_files_only=local_files_only,
        strict_ram_guard=strict_ram_guard,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            scorer_pool.close()

    app = FastAPI(
        title="VeriDiff Local Verification UI",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response: Response
        origin = request.headers.get("origin")
        if request.method == "POST" and origin:
            origin_host = urlparse(origin).netloc.lower()
            req_host = request.headers.get("host", "").lower()
            if not origin_host or origin_host != req_host:
                response = JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-origin POST requests are forbidden."},
                )
                for header, value in _SECURITY_HEADERS.items():
                    response.headers[header] = value
                return response

        if request.method == "POST" and request.url.path in {"/api/verify", "/api/export/markdown"}:
            raw_len = request.headers.get("content-length")
            if raw_len is not None:
                try:
                    content_length = int(raw_len)
                except ValueError:
                    content_length = -1
                if content_length > MAX_VERIFY_REQUEST_BYTES + 256 * 1024:
                    response = JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload exceeds API size limit."},
                    )
                    for header, value in _SECURITY_HEADERS.items():
                        response.headers[header] = value
                    return response

        response = await call_next(request)
        for header, value in _SECURITY_HEADERS.items():
            response.headers[header] = value
        return response

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Embedded UI assets not found.")
        return FileResponse(index_path)

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "peak_ram_mb": round(get_peak_rss_mb(), 2),
            "local_files_only": local_files_only,
            "en_model_cached": is_model_cached(get_model_spec(LanguageProfile.EN)),
            "en_accurate_model_cached": is_model_cached(
                get_model_spec(LanguageProfile.EN_ACCURATE)
            ),
            "multi_model_cached": is_model_cached(get_model_spec(LanguageProfile.MULTILINGUAL)),
            "db_exists": effective_db_path.is_file(),
        }

    @app.get("/api/demos")
    async def demos() -> dict[str, object]:
        return {"demos": [demo.model_dump(mode="json") for demo in DEMO_SCENARIOS]}

    @app.post("/api/verify", response_model=VerifyResponse)
    async def verify_endpoint(payload: VerifyRequest) -> VerifyResponse:
        if len(payload.answer.encode("utf-8")) > MAX_VERIFY_REQUEST_BYTES:
            raise HTTPException(status_code=413, detail="Answer exceeds API size limit.")
        chunks = _ingest_inline_sources(payload.sources)
        config = VerificationConfig.for_profile(
            payload.language,
            top_k=payload.top_k,
            tau_low=payload.tau_low,
            tau_high=payload.tau_high,
            enable_llm_judge=False,
            redact_pii=payload.redact_pii,
        )
        try:
            return await run_in_threadpool(
                _run_verification_sync,
                pool=scorer_pool,
                answer=payload.answer,
                chunks=chunks,
                config=config,
                split_clauses=payload.split_clauses,
                include_context=payload.include_context,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except MemoryError as exc:
            raise HTTPException(status_code=507, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/verify/upload", response_model=VerifyResponse)
    async def verify_upload_endpoint(
        answer: str = Form(..., min_length=1, max_length=200_000),
        files: list[UploadFile] = File(...),  # noqa: B008
        language: LanguageProfile = Form(LanguageProfile.EN),  # noqa: B008
        top_k: int = Form(3, ge=1, le=20),
        tau_low: float | None = Form(None, ge=0.0, le=1.0, allow_inf_nan=False),
        tau_high: float | None = Form(None, ge=0.0, le=1.0, allow_inf_nan=False),
        redact_pii: bool = Form(False),
        split_clauses: bool = Form(True),
        include_context: bool = Form(True),
    ) -> VerifyResponse:
        if not files:
            raise HTTPException(status_code=400, detail="Upload at least one source file.")
        try:
            config = VerificationConfig.for_profile(
                language,
                top_k=top_k,
                tau_low=tau_low,
                tau_high=tau_high,
                enable_llm_judge=False,
                redact_pii=redact_pii,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        collected: list[SourceChunk] = []
        total_uploaded = 0
        for upload in files:
            raw_name = (upload.filename or "upload.txt").replace("\\", "/")
            safe_name = Path(raw_name).name or "upload.txt"
            suffix = Path(safe_name).suffix.lower()
            if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported file extension '{suffix or '<none>'}'. "
                        f"Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}."
                    ),
                )
            remaining = max_upload_bytes - total_uploaded
            if remaining <= 0:
                raise HTTPException(
                    status_code=413,
                    detail=f"Combined uploads exceed max allowed size ({max_upload_bytes} bytes).",
                )
            data = await _read_upload_limited(upload, remaining)
            total_uploaded += len(data)

            if suffix == ".pdf":
                tmp_path: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                        tmp_path = Path(tmp.name)
                        if os.name == "posix":
                            tmp_path.chmod(0o600)
                        tmp.write(data)
                    chunks = await run_in_threadpool(
                        ingest_pdf,
                        tmp_path,
                        source_id=safe_name,
                        max_file_bytes=max_upload_bytes,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
            else:
                try:
                    chunks = await run_in_threadpool(
                        _ingest_text_upload_bytes,
                        data,
                        suffix=suffix,
                        safe_name=safe_name,
                        max_upload_bytes=max_upload_bytes,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            del data
            collected.extend(chunks)

        try:
            return await run_in_threadpool(
                _run_verification_sync,
                pool=scorer_pool,
                answer=answer,
                chunks=tuple(collected),
                config=config,
                split_clauses=split_clauses,
                include_context=include_context,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except MemoryError as exc:
            raise HTTPException(status_code=507, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/eval/runs")
    async def list_eval_runs() -> dict[str, object]:
        if not effective_db_path.is_file():
            return {"runs": []}

        def _load() -> list[dict[str, object]]:
            with TraceStore(effective_db_path, read_only=True) as store:
                return [_summary_to_dict(s) for s in store.list_eval_run_summaries()]

        try:
            runs = await run_in_threadpool(_load)
        except (OSError, sqlite3.Error) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"runs": runs}

    @app.get("/api/eval/runs/{run_tag}")
    async def get_eval_run(run_tag: str) -> dict[str, object]:
        if not effective_db_path.is_file():
            raise HTTPException(status_code=404, detail=f"Eval run '{run_tag}' not found.")

        def _load() -> dict[str, object]:
            with TraceStore(effective_db_path, read_only=True) as store:
                run = store.get_eval_run(run_tag)
            return {
                "summary": _run_summary_dict(run),
                "cases": [
                    {
                        "case_id": case.case_id,
                        "answer": case.answer,
                        "sources": list(case.sources),
                        "expected_verdict": (
                            case.expected_verdict.value
                            if case.expected_verdict is not None
                            else None
                        ),
                        "actual_verdict": case.actual_verdict.value,
                        "faithfulness": case.faithfulness,
                        "contradiction_rate": case.contradiction_rate,
                        "unsupported_rate": case.unsupported_rate,
                        "latency_ms": case.latency_ms,
                        "cost_usd": case.cost_usd,
                        "report": case.report.model_dump(mode="json"),
                    }
                    for case in run.cases
                ],
            }

        try:
            return await run_in_threadpool(_load)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (OSError, sqlite3.Error) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/eval/diff")
    async def get_eval_diff(
        baseline: str = Query(..., min_length=1),
        candidate: str = Query(..., min_length=1),
        min_faithfulness: float | None = Query(default=None, ge=0.0, le=1.0, allow_inf_nan=False),
        max_faithfulness_drop: float = Query(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False),
        max_contradiction_rate: float | None = Query(
            default=None, ge=0.0, le=1.0, allow_inf_nan=False
        ),
        allow_regressions: bool = Query(default=False),
        allow_new_contradictions: bool = Query(default=False),
    ) -> dict[str, object]:
        if not effective_db_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="No eval database found yet. Run 'veridiff eval run' first.",
            )

        gate = EvalGateConfig(
            min_faithfulness=min_faithfulness,
            max_faithfulness_drop=max_faithfulness_drop,
            max_contradiction_rate=max_contradiction_rate,
            fail_on_regression=not allow_regressions,
            fail_on_new_contradiction=not allow_new_contradictions,
        )

        def _compute() -> dict[str, object]:
            with TraceStore(effective_db_path, read_only=True) as store:
                base_run = store.get_eval_run(baseline)
                cand_run = store.get_eval_run(candidate)
            return _build_diff_payload(base_run, cand_run, gate=gate)

        try:
            return await run_in_threadpool(_compute)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (OSError, sqlite3.Error) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/eval/demo-diff")
    async def get_demo_diff() -> dict[str, object]:
        return _build_demo_diff_payload()

    @app.post("/api/export/markdown")
    async def export_markdown(payload: ExportMarkdownRequest) -> PlainTextResponse:
        if payload.kind == "verify":
            if payload.report is None:
                raise HTTPException(status_code=422, detail="kind='verify' requires 'report'.")
            body = format_verification_markdown(payload.report)
            filename = "veridiff-report.md"
        else:
            if payload.diff is None:
                raise HTTPException(status_code=422, detail="kind='eval_diff' requires 'diff'.")
            body = format_eval_diff_markdown(payload.diff)
            filename = "veridiff-eval-diff.md"

        return PlainTextResponse(
            content=body,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return app
