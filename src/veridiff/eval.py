"""Evaluation runner, regression ``eval diff`` calculator, and CI gate formatting."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from veridiff.engine import NliScorerProtocol, VerificationEngine
from veridiff.ingest import DEFAULT_MAX_FILE_BYTES, _read_utf8_text
from veridiff.layers.llm_judge import LlmJudgeConfig, LlmJudgeProtocol, redact_pii_text
from veridiff.layers.nli_onnx import get_peak_rss_mb
from veridiff.schemas import (
    CaseRegression,
    EvalDiffReport,
    Verdict,
    VerificationConfig,
    VerificationReport,
)
from veridiff.store import StoredEvalCase, StoredEvalRun, TraceStore
from veridiff.trace import redact_report_pii

_VERDICT_RANK: dict[Verdict, int] = {
    Verdict.CONTRADICTED: 0,
    Verdict.UNSUPPORTED: 1,
    Verdict.SUPPORTED: 2,
}


@dataclass(frozen=True, slots=True)
class EvalCaseInput:
    """Single evaluation case loaded from a JSON or JSONL dataset."""

    case_id: str
    answer: str
    sources: tuple[str, ...]
    expected_verdict: Verdict | None = None


@dataclass(frozen=True, slots=True)
class EvalGateConfig:
    """Regression and threshold rules evaluated by ``eval diff`` CI gates."""

    min_faithfulness: float | None = None
    max_faithfulness_drop: float | None = 0.0
    max_contradiction_rate: float | None = None
    fail_on_regression: bool = True
    fail_on_new_contradiction: bool = True

    def __post_init__(self) -> None:
        if self.min_faithfulness is not None and (
            isinstance(self.min_faithfulness, bool)
            or not math.isfinite(self.min_faithfulness)
            or not 0.0 <= self.min_faithfulness <= 1.0
        ):
            raise ValueError("min_faithfulness must be finite and in [0.0, 1.0].")
        if self.max_faithfulness_drop is not None and (
            isinstance(self.max_faithfulness_drop, bool)
            or not math.isfinite(self.max_faithfulness_drop)
            or not 0.0 <= self.max_faithfulness_drop <= 1.0
        ):
            raise ValueError("max_faithfulness_drop must be finite and in [0.0, 1.0].")
        if self.max_contradiction_rate is not None and (
            isinstance(self.max_contradiction_rate, bool)
            or not math.isfinite(self.max_contradiction_rate)
            or not 0.0 <= self.max_contradiction_rate <= 1.0
        ):
            raise ValueError("max_contradiction_rate must be finite and in [0.0, 1.0].")


def _parse_case_mapping(item: object, index: int) -> EvalCaseInput:
    if not isinstance(item, Mapping):
        raise ValueError(f"Eval case at index {index} must be a JSON object.")

    raw_id = item.get("case_id") or item.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(f"Eval case at index {index} requires non-empty string 'case_id'.")

    raw_answer = item.get("answer")
    if not isinstance(raw_answer, str):
        raise ValueError(f"Eval case '{raw_id}' requires string field 'answer'.")

    raw_sources = item.get("sources")
    sources: tuple[str, ...]
    if isinstance(raw_sources, str):
        sources = (raw_sources,) if raw_sources.strip() else ()
    elif isinstance(raw_sources, Sequence) and not isinstance(raw_sources, (bytes, bytearray)):
        parsed_sources: list[str] = []
        for s in raw_sources:
            if isinstance(s, str):
                parsed_sources.append(s)
            elif isinstance(s, Mapping) and isinstance(s.get("text"), str):
                parsed_sources.append(str(s["text"]))
            else:
                raise ValueError(f"Eval case '{raw_id}' contains unsupported source entry.")
        sources = tuple(parsed_sources)
    else:
        raise ValueError(f"Eval case '{raw_id}' requires string or list field 'sources'.")

    raw_expected = item.get("expected_verdict")
    expected: Verdict | None = None
    if raw_expected is not None:
        if not isinstance(raw_expected, str):
            raise ValueError(f"Eval case '{raw_id}' field 'expected_verdict' must be a string.")
        try:
            expected = Verdict(raw_expected.strip().upper())
        except ValueError as exc:
            raise ValueError(
                f"Eval case '{raw_id}' has invalid expected_verdict '{raw_expected}'."
            ) from exc

    return EvalCaseInput(
        case_id=raw_id.strip(),
        answer=raw_answer,
        sources=sources,
        expected_verdict=expected,
    )


def load_eval_dataset(
    path: str | Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> tuple[EvalCaseInput, ...]:
    """Load evaluation cases from a ``.jsonl`` or ``.json`` file with strict validation."""
    dataset_path = Path(path)
    raw_text = _read_utf8_text(dataset_path, max_file_bytes)
    suffix = dataset_path.suffix.lower()

    raw_items: list[object] = []
    if suffix == ".jsonl":
        for line_num, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw_items.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSONL at line {line_num} in '{dataset_path}'."
                ) from exc
    else:
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in '{dataset_path}'.") from exc
        if isinstance(payload, Mapping) and "cases" in payload:
            raw_cases = payload["cases"]
            if not isinstance(raw_cases, list):
                raise ValueError("Dataset field 'cases' must be a JSON list.")
            raw_items = raw_cases
        elif isinstance(payload, list):
            raw_items = payload
        else:
            raise ValueError("JSON eval dataset must be a list or an object with 'cases'.")

    cases: list[EvalCaseInput] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_items):
        case = _parse_case_mapping(item, idx)
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate case_id '{case.case_id}' in '{dataset_path}'.")
        seen_ids.add(case.case_id)
        cases.append(case)

    return tuple(cases)


def aggregate_case_verdict(report: VerificationReport) -> Verdict:
    """Collapse claim-level verdicts into a single conservative case-level verdict."""
    if not report.claims:
        return Verdict.UNSUPPORTED
    if any(claim.verdict is Verdict.CONTRADICTED for claim in report.claims):
        return Verdict.CONTRADICTED
    if all(claim.verdict is Verdict.SUPPORTED for claim in report.claims):
        return Verdict.SUPPORTED
    return Verdict.UNSUPPORTED


def compute_percentile(values: Sequence[float], pct: float) -> float:
    """Compute a deterministic linear-interpolated percentile in ``[0, 100]``."""
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"pct must be in [0, 100], got {pct}.")
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def run_eval(
    cases: Sequence[EvalCaseInput],
    *,
    run_tag: str,
    config: VerificationConfig | None = None,
    store: TraceStore | None = None,
    overwrite: bool = False,
    dataset_name: str | None = None,
    nli_scorer: NliScorerProtocol | None = None,
    llm_judge: LlmJudgeProtocol | None = None,
    llm_config: LlmJudgeConfig | None = None,
    cache_dir: Path | None = None,
    model_dir: Path | None = None,
    local_files_only: bool = False,
    strict_ram_guard: bool = False,
    fallback_on_llm_error: bool = True,
) -> StoredEvalRun:
    """Execute verification across ``cases`` using one reused engine and optionally save."""
    if not run_tag or not run_tag.strip():
        raise ValueError("run_tag must be a non-empty string.")
    if not cases:
        raise ValueError("Eval run requires at least one case.")

    eff_cfg = config if config is not None else VerificationConfig()
    stored_cases: list[StoredEvalCase] = []

    with VerificationEngine(
        config=eff_cfg,
        nli_scorer=nli_scorer,
        llm_judge=llm_judge,
        llm_config=llm_config,
        cache_dir=cache_dir,
        model_dir=model_dir,
        local_files_only=local_files_only,
        strict_ram_guard=strict_ram_guard,
        fallback_on_llm_error=fallback_on_llm_error,
    ) as engine:
        for case in cases:
            report = engine.verify(case.answer, list(case.sources))
            verdict = aggregate_case_verdict(report)

            stored_answer = case.answer
            stored_sources = case.sources
            stored_report = report
            if eff_cfg.redact_pii:
                stored_answer = redact_pii_text(stored_answer)
                stored_sources = tuple(redact_pii_text(s) for s in stored_sources)
                stored_report = redact_report_pii(stored_report)

            stored_cases.append(
                StoredEvalCase(
                    case_id=case.case_id,
                    answer=stored_answer,
                    sources=stored_sources,
                    expected_verdict=case.expected_verdict,
                    actual_verdict=verdict,
                    faithfulness=stored_report.faithfulness_score,
                    contradiction_rate=stored_report.contradiction_rate,
                    unsupported_rate=stored_report.unsupported_rate,
                    latency_ms=stored_report.total_latency_ms,
                    cost_usd=stored_report.estimated_cost_usd,
                    report=stored_report,
                )
            )

    n_cases = len(stored_cases)
    latencies = [c.latency_ms for c in stored_cases]
    eval_run = StoredEvalRun(
        run_tag=run_tag.strip(),
        dataset_name=dataset_name,
        cases=tuple(stored_cases),
        mean_faithfulness=round(sum(c.faithfulness for c in stored_cases) / n_cases, 6),
        mean_contradiction_rate=round(sum(c.contradiction_rate for c in stored_cases) / n_cases, 6),
        mean_unsupported_rate=round(sum(c.unsupported_rate for c in stored_cases) / n_cases, 6),
        p50_latency_ms=round(compute_percentile(latencies, 50.0), 3),
        p95_latency_ms=round(compute_percentile(latencies, 95.0), 3),
        total_cost_usd=round(sum(c.cost_usd for c in stored_cases), 8),
        peak_ram_mb=round(get_peak_rss_mb(), 2),
        metadata={"language": eff_cfg.language.value, "enable_llm_judge": eff_cfg.enable_llm_judge},
    )

    if store is not None:
        store.save_eval_run(eval_run, overwrite=overwrite)
    return eval_run


def diff_eval_runs(
    baseline: StoredEvalRun,
    candidate: StoredEvalRun,
    *,
    gate: EvalGateConfig | None = None,
) -> EvalDiffReport:
    """Compare two tagged evaluation runs on shared cases and enforce CI gate rules."""
    eff_gate = gate if gate is not None else EvalGateConfig()

    base_map = {c.case_id: c for c in baseline.cases}
    cand_map = {c.case_id: c for c in candidate.cases}
    shared_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not shared_ids:
        raise ValueError(
            f"No shared case_ids between baseline '{baseline.run_tag}' "
            f"and candidate '{candidate.run_tag}'."
        )

    regressions: list[CaseRegression] = []
    improvements: list[CaseRegression] = []
    new_contradictions: list[str] = []
    unexpected_ids: list[str] = []

    for case_id in shared_ids:
        base_c = base_map[case_id]
        cand_c = cand_map[case_id]
        base_rank = _VERDICT_RANK[base_c.actual_verdict]
        cand_rank = _VERDICT_RANK[cand_c.actual_verdict]
        expected = (
            cand_c.expected_verdict
            if cand_c.expected_verdict is not None
            else base_c.expected_verdict
        )

        if expected is not Verdict.CONTRADICTED:
            unexpected_ids.append(case_id)
            if cand_c.actual_verdict is Verdict.CONTRADICTED and (
                base_c.actual_verdict is not Verdict.CONTRADICTED
            ):
                new_contradictions.append(case_id)

        if expected is not None:
            base_ok = base_c.actual_verdict is expected
            cand_ok = cand_c.actual_verdict is expected
            if base_ok and not cand_ok:
                regressions.append(
                    CaseRegression(
                        case_id=case_id,
                        baseline_verdict=base_c.actual_verdict,
                        candidate_verdict=cand_c.actual_verdict,
                        baseline_faithfulness=base_c.faithfulness,
                        candidate_faithfulness=cand_c.faithfulness,
                        reason=(
                            f"{base_c.actual_verdict.value} -> {cand_c.actual_verdict.value} "
                            f"(expected {expected.value}; faithfulness "
                            f"{base_c.faithfulness:.2f} -> {cand_c.faithfulness:.2f})"
                        ),
                    )
                )
            elif not base_ok and cand_ok:
                improvements.append(
                    CaseRegression(
                        case_id=case_id,
                        baseline_verdict=base_c.actual_verdict,
                        candidate_verdict=cand_c.actual_verdict,
                        baseline_faithfulness=base_c.faithfulness,
                        candidate_faithfulness=cand_c.faithfulness,
                        reason=(
                            f"{base_c.actual_verdict.value} -> {cand_c.actual_verdict.value} "
                            f"(matched expected {expected.value}; faithfulness "
                            f"{base_c.faithfulness:.2f} -> {cand_c.faithfulness:.2f})"
                        ),
                    )
                )
            elif not base_ok and not cand_ok and expected is not Verdict.UNSUPPORTED:
                is_reg = (
                    cand_rank > base_rank
                    if expected is Verdict.CONTRADICTED
                    else cand_rank < base_rank
                )
                is_imp = (
                    cand_rank < base_rank
                    if expected is Verdict.CONTRADICTED
                    else cand_rank > base_rank
                )
                if is_reg:
                    regressions.append(
                        CaseRegression(
                            case_id=case_id,
                            baseline_verdict=base_c.actual_verdict,
                            candidate_verdict=cand_c.actual_verdict,
                            baseline_faithfulness=base_c.faithfulness,
                            candidate_faithfulness=cand_c.faithfulness,
                            reason=(
                                f"{base_c.actual_verdict.value} -> {cand_c.actual_verdict.value} "
                                f"(expected {expected.value}; faithfulness "
                                f"{base_c.faithfulness:.2f} -> {cand_c.faithfulness:.2f})"
                            ),
                        )
                    )
                elif is_imp:
                    improvements.append(
                        CaseRegression(
                            case_id=case_id,
                            baseline_verdict=base_c.actual_verdict,
                            candidate_verdict=cand_c.actual_verdict,
                            baseline_faithfulness=base_c.faithfulness,
                            candidate_faithfulness=cand_c.faithfulness,
                            reason=(
                                f"{base_c.actual_verdict.value} -> {cand_c.actual_verdict.value} "
                                f"(expected {expected.value}; faithfulness "
                                f"{base_c.faithfulness:.2f} -> {cand_c.faithfulness:.2f})"
                            ),
                        )
                    )
        else:
            if cand_rank < base_rank:
                regressions.append(
                    CaseRegression(
                        case_id=case_id,
                        baseline_verdict=base_c.actual_verdict,
                        candidate_verdict=cand_c.actual_verdict,
                        baseline_faithfulness=base_c.faithfulness,
                        candidate_faithfulness=cand_c.faithfulness,
                        reason=(
                            f"{base_c.actual_verdict.value} -> {cand_c.actual_verdict.value} "
                            f"(faithfulness {base_c.faithfulness:.2f} -> {cand_c.faithfulness:.2f})"
                        ),
                    )
                )
            elif cand_rank > base_rank:
                improvements.append(
                    CaseRegression(
                        case_id=case_id,
                        baseline_verdict=base_c.actual_verdict,
                        candidate_verdict=cand_c.actual_verdict,
                        baseline_faithfulness=base_c.faithfulness,
                        candidate_faithfulness=cand_c.faithfulness,
                        reason=(
                            f"{base_c.actual_verdict.value} -> {cand_c.actual_verdict.value} "
                            f"(faithfulness {base_c.faithfulness:.2f} -> {cand_c.faithfulness:.2f})"
                        ),
                    )
                )

    n_shared = len(shared_ids)
    base_faith = sum(base_map[cid].faithfulness for cid in shared_ids) / n_shared
    cand_faith = sum(cand_map[cid].faithfulness for cid in shared_ids) / n_shared
    base_con = sum(base_map[cid].contradiction_rate for cid in shared_ids) / n_shared
    cand_con = sum(cand_map[cid].contradiction_rate for cid in shared_ids) / n_shared
    delta_faith = cand_faith - base_faith
    delta_con = cand_con - base_con

    if unexpected_ids:
        n_unexpected = len(unexpected_ids)
        unexpected_delta_faith = (
            sum(cand_map[cid].faithfulness for cid in unexpected_ids) / n_unexpected
            - sum(base_map[cid].faithfulness for cid in unexpected_ids) / n_unexpected
        )
        unexpected_delta_con = (
            sum(cand_map[cid].contradiction_rate for cid in unexpected_ids) / n_unexpected
            - sum(base_map[cid].contradiction_rate for cid in unexpected_ids) / n_unexpected
        )
    else:
        unexpected_delta_faith = 0.0
        unexpected_delta_con = 0.0

    base_p50 = compute_percentile([base_map[cid].latency_ms for cid in shared_ids], 50.0)
    cand_p50 = compute_percentile([cand_map[cid].latency_ms for cid in shared_ids], 50.0)
    base_cost = sum(base_map[cid].cost_usd for cid in shared_ids)
    cand_cost = sum(cand_map[cid].cost_usd for cid in shared_ids)

    gate_reasons: list[str] = []
    if eff_gate.fail_on_regression and regressions:
        gate_reasons.append(f"{len(regressions)} case regression(s) detected.")
    if eff_gate.fail_on_new_contradiction and (new_contradictions or unexpected_delta_con > 1e-9):
        gate_reasons.append(
            f"New contradiction(s) detected ({len(new_contradictions)} case(s), "
            f"delta_contradiction_rate={unexpected_delta_con:+.3f})."
        )
    if eff_gate.min_faithfulness is not None and cand_faith < eff_gate.min_faithfulness:
        gate_reasons.append(
            f"Candidate faithfulness {cand_faith:.3f} < min_faithfulness "
            f"{eff_gate.min_faithfulness:.3f}."
        )
    if (
        eff_gate.max_faithfulness_drop is not None
        and -unexpected_delta_faith > eff_gate.max_faithfulness_drop + 1e-9
    ):
        gate_reasons.append(
            f"Faithfulness dropped by {-unexpected_delta_faith:.3f} "
            f"(max allowed {eff_gate.max_faithfulness_drop:.3f})."
        )
    if eff_gate.max_contradiction_rate is not None and cand_con > eff_gate.max_contradiction_rate:
        gate_reasons.append(
            f"Candidate contradiction rate {cand_con:.3f} > max_contradiction_rate "
            f"{eff_gate.max_contradiction_rate:.3f}."
        )

    return EvalDiffReport(
        baseline_tag=baseline.run_tag,
        candidate_tag=candidate.run_tag,
        total_cases=n_shared,
        baseline_faithfulness=round(base_faith, 6),
        candidate_faithfulness=round(cand_faith, 6),
        delta_faithfulness=round(delta_faith, 6),
        baseline_contradiction_rate=round(base_con, 6),
        candidate_contradiction_rate=round(cand_con, 6),
        delta_contradiction_rate=round(delta_con, 6),
        delta_latency_ms=round(cand_p50 - base_p50, 3),
        delta_cost_usd=round(cand_cost - base_cost, 8),
        regressions=tuple(regressions),
        improvements=tuple(improvements),
        gate_passed=len(gate_reasons) == 0,
        gate_reasons=tuple(gate_reasons),
    )


def format_verification_markdown(report: VerificationReport) -> str:
    """Render a concise Markdown verification report."""
    lines = [
        "# VeriDiff Verification Report",
        "",
        f"- **Report ID:** `{report.report_id}`",
        f"- **Faithfulness:** `{report.faithfulness_score:.3f}`",
        f"- **Contradiction Rate:** `{report.contradiction_rate:.3f}`",
        f"- **Unsupported Rate:** `{report.unsupported_rate:.3f}`",
        f"- **Latency:** `{report.total_latency_ms:.1f} ms`",
        f"- **Estimated Cost:** `${report.estimated_cost_usd:.6f}`",
    ]
    if report.peak_ram_mb is not None:
        lines.append(f"- **Peak RSS RAM:** `{report.peak_ram_mb:.1f} MB`")
    lines.extend(
        [
            "",
            "| Claim | Verdict | Confidence | Numeric Risk | LLM |",
            "| :--- | :--- | ---: | :--- | :--- |",
        ]
    )
    for c in report.claims:
        num_note = c.signals.numeric.note or "—"
        llm_str = "yes" if c.signals.llm_escalated else "no"
        safe_claim = " ".join(c.claim_text.splitlines()).replace("|", "\\|")
        safe_note = " ".join(num_note.splitlines()).replace("|", "\\|")
        lines.append(
            f"| {safe_claim} | `{c.verdict.value}` | {c.confidence:.3f} | {safe_note} | {llm_str} |"
        )
    return "\n".join(lines) + "\n"


def format_eval_diff_markdown(diff: EvalDiffReport) -> str:
    """Render a concise Markdown regression ``eval diff`` report."""
    status = "PASSED" if diff.gate_passed else "FAILED"
    lines = [
        f"# VeriDiff Eval Diff: `{diff.baseline_tag}` → `{diff.candidate_tag}` ({status})",
        "",
        f"- **Shared cases:** `{diff.total_cases}`",
        (
            f"- **Faithfulness:** `{diff.baseline_faithfulness:.3f}` → "
            f"`{diff.candidate_faithfulness:.3f}` (`{diff.delta_faithfulness:+.3f}`)"
        ),
        (
            f"- **Contradiction Rate:** `{diff.baseline_contradiction_rate:.3f}` → "
            f"`{diff.candidate_contradiction_rate:.3f}` (`{diff.delta_contradiction_rate:+.3f}`)"
        ),
        f"- **Delta p50 Latency:** `{diff.delta_latency_ms:+.1f} ms`",
        f"- **Delta Cost:** `${diff.delta_cost_usd:+.6f}`",
    ]
    if diff.gate_reasons:
        lines.extend(["", "## Gate Failures"])
        for reason in diff.gate_reasons:
            lines.append(f"- {reason}")
    if diff.regressions:
        lines.extend(["", "## Regressions"])
        for reg in diff.regressions:
            lines.append(f"- `{reg.case_id}`: {reg.reason}")
    if diff.improvements:
        lines.extend(["", "## Improvements"])
        for imp in diff.improvements:
            lines.append(f"- `{imp.case_id}`: {imp.reason}")
    return "\n".join(lines) + "\n"
