"""Command-line interface for VeriDiff (``verify``, ``eval run``, ``eval diff``, ``ui``)."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from veridiff.engine import NliScorerProtocol, verify
from veridiff.eval import (
    EvalGateConfig,
    diff_eval_runs,
    format_eval_diff_markdown,
    format_verification_markdown,
    load_eval_dataset,
    run_eval,
)
from veridiff.ingest import DEFAULT_MAX_FILE_BYTES, _read_utf8_text
from veridiff.layers.llm_judge import LlmJudgeConfig, LlmProvider
from veridiff.schemas import (
    EvalDiffReport,
    LanguageProfile,
    Verdict,
    VerificationConfig,
    VerificationReport,
)
from veridiff.store import StoredEvalRun, TraceStore


def _add_verification_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--language",
        choices=("en", "en_accurate", "multilingual"),
        default="en",
        help="NLI language profile (default: en).",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Evidence chunks per claim.")
    parser.add_argument(
        "--tau-low",
        type=float,
        default=None,
        help="Lower threshold (defaults to profile-calibrated value).",
    )
    parser.add_argument(
        "--tau-high",
        type=float,
        default=None,
        help="Upper threshold (defaults to profile-calibrated value).",
    )
    parser.add_argument(
        "--redact-pii",
        action="store_true",
        help="Mask common PII before storage or optional Layer 3 escalation.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require cached local models only (no network downloads).",
    )
    parser.add_argument(
        "--strict-ram",
        action="store_true",
        help="Raise MemoryError if peak RSS exceeds max_ram_mb budget.",
    )
    parser.add_argument(
        "--enable-llm-judge",
        action="store_true",
        help="Enable optional Layer 3 LLM Judge for gray-zone claims (OFF by default).",
    )
    parser.add_argument(
        "--llm-provider",
        choices=("openai_compat", "gemini", "ollama"),
        default="openai_compat",
        help="Layer 3 provider when --enable-llm-judge is set.",
    )
    parser.add_argument("--llm-model", default="gpt-4o-mini", help="Layer 3 model identifier.")
    parser.add_argument("--llm-base-url", default=None, help="Optional Layer 3 endpoint base URL.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veridiff",
        description=(
            "Local-first hybrid hallucination verification and regression eval diff engine."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # veridiff verify
    p_verify = sub.add_parser("verify", help="Verify an AI output against source documents.")
    ans_group = p_verify.add_mutually_exclusive_group(required=True)
    ans_group.add_argument("--answer", help="Inline AI output text to verify.")
    ans_group.add_argument("--answer-file", type=Path, help="UTF-8 file containing AI output.")
    p_verify.add_argument(
        "--source",
        action="append",
        default=[],
        help="Path to a source document (repeatable: .txt, .md, .json, .pdf).",
    )
    p_verify.add_argument(
        "--source-text",
        action="append",
        default=[],
        help="Inline source text snippet (repeatable).",
    )
    _add_verification_flags(p_verify)
    p_verify.add_argument(
        "--fail-on-contradiction",
        action="store_true",
        help="Exit with code 1 if any claim is CONTRADICTED.",
    )
    p_verify.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Output format (default: text).",
    )
    p_verify.add_argument("--output", type=Path, default=None, help="Optional output file path.")

    # veridiff eval
    p_eval = sub.add_parser("eval", help="Run tagged evaluations and compare regressions.")
    eval_sub = p_eval.add_subparsers(dest="eval_command", required=True)

    # veridiff eval run
    p_run = eval_sub.add_parser("run", help="Run verification on a JSON/JSONL dataset and store.")
    p_run.add_argument("--dataset", type=Path, required=True, help="JSON/JSONL dataset path.")
    p_run.add_argument("--tag", required=True, help="Unique tag identifying this eval run.")
    p_run.add_argument("--db", type=Path, default=None, help="Optional SQLite DB path.")
    p_run.add_argument("--overwrite", action="store_true", help="Replace an existing run tag.")
    _add_verification_flags(p_run)
    p_run.add_argument("--format", choices=("text", "json"), default="text", help="Output format.")

    # veridiff eval diff
    p_diff = eval_sub.add_parser("diff", help="Compare baseline vs candidate eval runs.")
    p_diff.add_argument("baseline_tag", help="Baseline run tag in SQLite store.")
    p_diff.add_argument("candidate_tag", help="Candidate run tag in SQLite store.")
    p_diff.add_argument("--db", type=Path, default=None, help="Optional SQLite DB path.")
    p_diff.add_argument("--min-faithfulness", type=float, default=None)
    p_diff.add_argument("--max-faithfulness-drop", type=float, default=0.0)
    p_diff.add_argument("--max-contradiction-rate", type=float, default=None)
    p_diff.add_argument("--allow-regressions", action="store_true")
    p_diff.add_argument("--allow-new-contradictions", action="store_true")
    p_diff.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Output format (default: text).",
    )
    p_diff.add_argument("--output", type=Path, default=None, help="Optional output file path.")

    # veridiff ui
    p_ui = sub.add_parser("ui", help="Launch the local FastAPI Split-Pane Web UI.")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_ui.add_argument("--db", type=Path, default=None, help="Optional SQLite DB path.")
    p_ui.add_argument(
        "--offline",
        action="store_true",
        help="Require cached local models only (no network downloads).",
    )
    p_ui.add_argument(
        "--strict-ram",
        action="store_true",
        help="Raise MemoryError if peak RSS exceeds max_ram_mb budget.",
    )
    p_ui.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Open the UI in the default browser after startup.",
    )

    return parser


def _build_configs(args: argparse.Namespace) -> tuple[VerificationConfig, LlmJudgeConfig | None]:
    config = VerificationConfig.for_profile(
        LanguageProfile(args.language),
        top_k=args.top_k,
        tau_low=args.tau_low,
        tau_high=args.tau_high,
        enable_llm_judge=bool(args.enable_llm_judge),
        redact_pii=bool(args.redact_pii),
    )
    llm_cfg: LlmJudgeConfig | None = None
    if config.enable_llm_judge:
        llm_cfg = LlmJudgeConfig(
            provider=LlmProvider(args.llm_provider),
            model=args.llm_model,
            base_url=args.llm_base_url,
        )
    return config, llm_cfg


def _write_output(rendered: str, output_path: Path | None) -> None:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
        if not rendered.endswith("\n"):
            sys.stdout.write("\n")


def _format_verify_text(report: VerificationReport) -> str:
    lines = [
        f"VeriDiff Report ({report.report_id})",
        (
            f"  faithfulness={report.faithfulness_score:.3f}  "
            f"contradiction={report.contradiction_rate:.3f}  "
            f"unsupported={report.unsupported_rate:.3f}  "
            f"latency={report.total_latency_ms:.1f}ms  "
            f"cost=${report.estimated_cost_usd:.6f}"
        ),
    ]
    for claim in report.claims:
        llm_tag = " [L3]" if claim.signals.llm_escalated else ""
        lines.append(
            f"  [{claim.claim_id}] {claim.verdict.value:<12} "
            f"({claim.confidence:.2f}){llm_tag} {claim.claim_text}"
        )
    return "\n".join(lines) + "\n"


def _format_eval_run_text(run: StoredEvalRun) -> str:
    ram_str = f"{run.peak_ram_mb:.1f}MB" if run.peak_ram_mb is not None else "n/a"
    return (
        f"Saved eval run '{run.run_tag}' ({len(run.cases)} cases)\n"
        f"  mean_faithfulness={run.mean_faithfulness:.3f}  "
        f"mean_contradiction={run.mean_contradiction_rate:.3f}  "
        f"mean_unsupported={run.mean_unsupported_rate:.3f}\n"
        f"  p50={run.p50_latency_ms:.1f}ms  p95={run.p95_latency_ms:.1f}ms  "
        f"cost=${run.total_cost_usd:.6f}  peak_rss={ram_str}\n"
    )


def _format_eval_diff_text(diff: EvalDiffReport) -> str:
    status = "PASSED" if diff.gate_passed else "FAILED"
    lines = [
        (
            f"Eval Diff: {diff.baseline_tag} -> {diff.candidate_tag} "
            f"[{status}] ({diff.total_cases} cases)"
        ),
        (
            f"  faithfulness: {diff.baseline_faithfulness:.3f} -> "
            f"{diff.candidate_faithfulness:.3f} ({diff.delta_faithfulness:+.3f})"
        ),
        (
            f"  contradiction: {diff.baseline_contradiction_rate:.3f} -> "
            f"{diff.candidate_contradiction_rate:.3f} ({diff.delta_contradiction_rate:+.3f})"
        ),
        (
            f"  delta_p50_latency: {diff.delta_latency_ms:+.1f}ms  "
            f"delta_cost: ${diff.delta_cost_usd:+.6f}"
        ),
        f"  regressions: {len(diff.regressions)}  improvements: {len(diff.improvements)}",
    ]
    for reg in diff.regressions:
        lines.append(f"    REGRESSION  {reg.case_id}: {reg.reason}")
    for imp in diff.improvements:
        lines.append(f"    IMPROVEMENT {imp.case_id}: {imp.reason}")
    for reason in diff.gate_reasons:
        lines.append(f"    GATE FAIL:  {reason}")
    return "\n".join(lines) + "\n"


def _handle_verify(
    args: argparse.Namespace,
    nli_scorer: NliScorerProtocol | None,
) -> int:
    sources: list[Path | str] = [Path(p) for p in args.source] + list(args.source_text)
    if not sources:
        sys.stderr.write("Error: provide at least one --source or --source-text.\n")
        return 2

    answer = (
        args.answer
        if args.answer is not None
        else _read_utf8_text(args.answer_file, DEFAULT_MAX_FILE_BYTES)
    )
    config, llm_cfg = _build_configs(args)
    report = verify(
        answer,
        sources,
        config=config,
        nli_scorer=nli_scorer,
        llm_config=llm_cfg,
        local_files_only=bool(args.offline),
        strict_ram_guard=bool(args.strict_ram),
    )

    if args.format == "json":
        rendered = report.model_dump_json(indent=2) + "\n"
    elif args.format == "markdown":
        rendered = format_verification_markdown(report)
    else:
        rendered = _format_verify_text(report)

    _write_output(rendered, args.output)
    if args.fail_on_contradiction and any(c.verdict is Verdict.CONTRADICTED for c in report.claims):
        return 1
    return 0


def _handle_eval_run(
    args: argparse.Namespace,
    nli_scorer: NliScorerProtocol | None,
) -> int:
    cases = load_eval_dataset(args.dataset)
    config, llm_cfg = _build_configs(args)
    with TraceStore(args.db) as store:
        eval_run = run_eval(
            cases,
            run_tag=args.tag,
            config=config,
            store=store,
            overwrite=bool(args.overwrite),
            dataset_name=args.dataset.name,
            nli_scorer=nli_scorer,
            llm_config=llm_cfg,
            local_files_only=bool(args.offline),
            strict_ram_guard=bool(args.strict_ram),
        )

    if args.format == "json":
        summary = {
            "run_tag": eval_run.run_tag,
            "total_cases": len(eval_run.cases),
            "mean_faithfulness": eval_run.mean_faithfulness,
            "mean_contradiction_rate": eval_run.mean_contradiction_rate,
            "mean_unsupported_rate": eval_run.mean_unsupported_rate,
            "p50_latency_ms": eval_run.p50_latency_ms,
            "p95_latency_ms": eval_run.p95_latency_ms,
            "total_cost_usd": eval_run.total_cost_usd,
            "peak_ram_mb": eval_run.peak_ram_mb,
        }
        _write_output(json.dumps(summary, indent=2) + "\n", None)
    else:
        _write_output(_format_eval_run_text(eval_run), None)
    return 0


def _handle_eval_diff(args: argparse.Namespace) -> int:
    gate = EvalGateConfig(
        min_faithfulness=args.min_faithfulness,
        max_faithfulness_drop=args.max_faithfulness_drop,
        max_contradiction_rate=args.max_contradiction_rate,
        fail_on_regression=not args.allow_regressions,
        fail_on_new_contradiction=not args.allow_new_contradictions,
    )
    with TraceStore(args.db, read_only=True) as store:
        baseline = store.get_eval_run(args.baseline_tag)
        candidate = store.get_eval_run(args.candidate_tag)

    diff = diff_eval_runs(baseline, candidate, gate=gate)
    if args.format == "json":
        rendered = diff.model_dump_json(indent=2) + "\n"
    elif args.format == "markdown":
        rendered = format_eval_diff_markdown(diff)
    else:
        rendered = _format_eval_diff_text(diff)

    _write_output(rendered, args.output)
    return 0 if diff.gate_passed else 1


def _handle_ui(args: argparse.Namespace) -> int:
    if not 1 <= args.port <= 65535:
        sys.stderr.write(f"Error: --port must be between 1 and 65535, got {args.port}.\n")
        return 2

    import uvicorn

    from veridiff.server import create_app

    app = create_app(
        db_path=args.db,
        local_files_only=bool(args.offline),
        strict_ram_guard=bool(args.strict_ram),
    )
    url_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    if ":" in url_host and not url_host.startswith("["):
        url_host = f"[{url_host}]"
    url = f"http://{url_host}:{args.port}"
    sys.stdout.write(f"VeriDiff UI listening on {url}\n")
    sys.stdout.flush()

    if args.open_browser:
        timer = threading.Timer(0.6, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    _nli_scorer: NliScorerProtocol | None = None,
) -> int:
    """Entry point for the ``veridiff`` CLI returning process exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2

    try:
        if args.command == "verify":
            return _handle_verify(args, _nli_scorer)
        if args.command == "eval" and args.eval_command == "run":
            return _handle_eval_run(args, _nli_scorer)
        if args.command == "eval" and args.eval_command == "diff":
            return _handle_eval_diff(args)
        if args.command == "ui":
            return _handle_ui(args)
    except (
        FileNotFoundError,
        KeyError,
        MemoryError,
        OSError,
        RuntimeError,
        ValueError,
        sqlite3.Error,
    ) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    return 2
