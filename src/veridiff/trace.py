"""Thin ``@trace`` capture decorator and deep PII redaction for stored reports."""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ParamSpec, TypeVar, overload

from veridiff.engine import NliScorerProtocol, verify
from veridiff.layers.llm_judge import redact_pii_text
from veridiff.layers.numeric import check_numeric_consistency
from veridiff.schemas import (
    ClaimResult,
    EvidenceSpan,
    LayerSignals,
    VerificationConfig,
    VerificationReport,
)
from veridiff.store import TraceRecord, TraceStore

P = ParamSpec("P")
R = TypeVar("R")


def redact_report_pii(report: VerificationReport) -> VerificationReport:
    """Return a copy of ``report`` with all text fields and numeric signals PII-redacted."""
    redacted_claims: list[ClaimResult] = []
    for claim in report.claims:
        red_claim_text = redact_pii_text(claim.claim_text)
        red_ctx = (
            redact_pii_text(claim.context_prefix) if claim.context_prefix is not None else None
        )
        red_spans = tuple(
            span.model_copy(
                update={
                    "source_id": redact_pii_text(span.source_id),
                    "text": redact_pii_text(span.text),
                    "chunk_id": (
                        redact_pii_text(span.chunk_id) if span.chunk_id is not None else None
                    ),
                    "section": (
                        redact_pii_text(span.section) if span.section is not None else None
                    ),
                }
            )
            for span in claim.evidence_spans
        )
        red_ev_texts = [span.text for span in red_spans]
        # Recompute Layer 1 numeric signal strictly on redacted text so split/raw PII digits
        # never survive inside missing_values, conflicting_pairs, or note.
        red_numeric = check_numeric_consistency(red_claim_text, red_ev_texts)
        red_rationale = (
            redact_pii_text(claim.signals.llm_rationale)
            if claim.signals.llm_rationale is not None
            else None
        )
        red_signals = LayerSignals(
            numeric=red_numeric,
            nli_probs=claim.signals.nli_probs,
            nli_model=claim.signals.nli_model,
            gate_reason=claim.signals.gate_reason,
            llm_escalated=claim.signals.llm_escalated,
            llm_model=claim.signals.llm_model,
            llm_rationale=red_rationale,
        )
        redacted_claims.append(
            ClaimResult(
                claim_id=claim.claim_id,
                claim_text=red_claim_text,
                context_prefix=red_ctx,
                verdict=claim.verdict,
                confidence=claim.confidence,
                evidence_spans=red_spans,
                signals=red_signals,
                latency_ms=claim.latency_ms,
            )
        )

    return VerificationReport.from_claims(
        redacted_claims,
        config=report.config,
        total_latency_ms=report.total_latency_ms,
        peak_ram_mb=report.peak_ram_mb,
        estimated_cost_usd=report.estimated_cost_usd,
        report_id=report.report_id,
    )


def _extract_sources(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, EvidenceSpan):
        return (value.text,)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, EvidenceSpan):
                out.append(item.text)
            elif isinstance(item, Mapping):
                text_val = item.get("text") or item.get("content")
                if isinstance(text_val, str):
                    out.append(text_val)
        return tuple(out)
    return ()


def _extract_answer_and_sources(
    result: object,
    bound_args: Mapping[str, object],
    *,
    answer_key: str,
    sources_key: str,
    query_key: str,
    case_id_key: str,
) -> tuple[str, tuple[str, ...], str | None, str | None]:
    answer = ""
    sources: tuple[str, ...] = ()
    input_query = (
        str(bound_args[query_key])
        if query_key in bound_args and bound_args[query_key] is not None
        else None
    )
    case_id = (
        str(bound_args[case_id_key])
        if case_id_key in bound_args and bound_args[case_id_key] is not None
        else None
    )

    if isinstance(result, Mapping):
        raw_ans = result.get(answer_key)
        answer = str(raw_ans) if raw_ans is not None else ""
        if sources_key in result:
            sources = _extract_sources(result[sources_key])
        if case_id is None and result.get(case_id_key) is not None:
            case_id = str(result[case_id_key])
    elif isinstance(result, str):
        answer = result
    else:
        answer = str(result)

    if not sources and sources_key in bound_args:
        sources = _extract_sources(bound_args[sources_key])

    return answer, sources, input_query, case_id


def _redact_value(val: object) -> object:
    if isinstance(val, str):
        return redact_pii_text(val)
    if isinstance(val, (bytes, bytearray)):
        return redact_pii_text(val.decode("utf-8", errors="replace"))
    if isinstance(val, Mapping):
        return {k: _redact_value(v) for k, v in val.items()}
    if isinstance(val, (set, frozenset)):
        return sorted(str(_redact_value(item)) for item in val)
    if isinstance(val, Sequence):
        return [_redact_value(item) for item in val]
    return val


def _redact_metadata(metadata: Mapping[str, object]) -> dict[str, object]:
    return {key: _redact_value(val) for key, val in metadata.items()}


@overload
def trace(func: Callable[P, R]) -> Callable[P, R]: ...


@overload
def trace(
    func: None = None,
    *,
    run_tag: str | None = None,
    db_path: str | Path | None = None,
    redact_pii: bool = False,
    verify_output: bool = False,
    config: VerificationConfig | None = None,
    nli_scorer: NliScorerProtocol | None = None,
    local_files_only: bool = False,
    answer_key: str = "answer",
    sources_key: str = "sources",
    query_key: str = "query",
    case_id_key: str = "case_id",
    metadata: Mapping[str, object] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def trace(
    func: Callable[P, R] | None = None,
    *,
    run_tag: str | None = None,
    db_path: str | Path | None = None,
    redact_pii: bool = False,
    verify_output: bool = False,
    config: VerificationConfig | None = None,
    nli_scorer: NliScorerProtocol | None = None,
    local_files_only: bool = False,
    answer_key: str = "answer",
    sources_key: str = "sources",
    query_key: str = "query",
    case_id_key: str = "case_id",
    metadata: Mapping[str, object] | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Capture RAG/agent outputs locally to SQLite without altering return values."""

    def decorator(target: Callable[P, R]) -> Callable[P, R]:
        sig = inspect.signature(target)

        @functools.wraps(target)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            t0 = time.perf_counter()
            result = target(*args, **kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            bound_args: dict[str, Any] = {}
            try:
                bound = sig.bind_partial(*args, **kwargs)
                bound_args = dict(bound.arguments)
            except TypeError:
                pass

            answer, sources, input_query, case_id = _extract_answer_and_sources(
                result,
                bound_args,
                answer_key=answer_key,
                sources_key=sources_key,
                query_key=query_key,
                case_id_key=case_id_key,
            )

            report: VerificationReport | None = None
            if verify_output and answer.strip() and sources:
                if config is None:
                    eff_cfg = VerificationConfig(redact_pii=redact_pii)
                elif redact_pii and not config.redact_pii:
                    eff_cfg = config.model_copy(update={"redact_pii": True})
                else:
                    eff_cfg = config
                report = verify(
                    answer,
                    list(sources),
                    config=eff_cfg,
                    nli_scorer=nli_scorer,
                    local_files_only=local_files_only,
                )

            store_meta: dict[str, object] = dict(metadata) if metadata is not None else {}
            if redact_pii:
                answer = redact_pii_text(answer)
                sources = tuple(redact_pii_text(s) for s in sources)
                if input_query is not None:
                    input_query = redact_pii_text(input_query)
                if case_id is not None:
                    case_id = redact_pii_text(case_id)
                store_meta = _redact_metadata(store_meta)
                if report is not None:
                    report = redact_report_pii(report)

            record = TraceRecord(
                func_name=target.__qualname__,
                answer=answer,
                sources=sources,
                run_tag=run_tag,
                case_id=case_id,
                input_query=input_query,
                metadata=store_meta,
                report=report,
                latency_ms=round(latency_ms, 3),
            )
            with TraceStore(db_path) as store:
                store.save_trace(record)

            return result

        return wrapper

    if func is not None:
        return decorator(func)
    return decorator
