"""CLI runner for VeriDiff scientific benchmarks (strict dev/test isolation)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmarks.datasets import (
    DEV_SEED,
    HALUEVAL_TEST_SEED,
    RAGTRUTH_TEST_SEED,
    load_halueval_test,
    load_ragtruth_dev,
    load_ragtruth_test,
    load_tr_field_dataset,
)
from benchmarks.metrics import (
    align_ragtruth_claims,
    compute_binary_metrics,
    estimate_cost_per_1k_claims,
)
from benchmarks.modes import (
    ClaimPrediction,
    ModeName,
    ModeResult,
    _maybe_window_spans,
    evaluate_mode,
)
from veridiff.constants import DEFAULT_TAU_HIGH, DEFAULT_TAU_LOW
from veridiff.decompose import decompose_claims
from veridiff.engine import (
    DEFAULT_BM25_REL_FLOOR,
    _has_conflicting_spans,
    _select_most_decisive,
    decide_claim_verdict,
)
from veridiff.ingest import ingest_text
from veridiff.layers.nli_onnx import OnnxNliScorer, _needs_context
from veridiff.layers.numeric import check_numeric_consistency
from veridiff.retrieve import BM25Retriever
from veridiff.schemas import (
    LanguageProfile,
    NliProbabilities,
    NumericSignal,
    Verdict,
    VerificationConfig,
)

_ALL_MODES: tuple[ModeName, ...] = (
    "bm25_only",
    "layer1_only",
    "layer2_only",
    "local_hybrid",
    "full_hybrid",
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _mode_summary(res: ModeResult) -> dict[str, Any]:
    return {
        "mode": res.mode,
        "dataset": res.dataset,
        "total_responses": res.total_responses,
        "total_claims": res.total_claims,
        "response_metrics": asdict(res.response_metrics),
        "claim_metrics": asdict(res.claim_metrics) if res.claim_metrics is not None else None,
        "strict_response_metrics": asdict(res.strict_response_metrics),
        "strict_claim_metrics": (
            asdict(res.strict_claim_metrics) if res.strict_claim_metrics is not None else None
        ),
        "verdict_accuracy_3class": res.verdict_accuracy_3class,
        "p50_latency_ms": res.p50_latency_ms,
        "p95_latency_ms": res.p95_latency_ms,
        "peak_ram_mb": res.peak_ram_mb,
        "escalation_rate": res.escalation_rate,
        "cost_per_1k_claims_usd": res.cost_per_1k_claims_usd,
        "cost_is_projected": res.cost_is_projected,
    }


def measure_standalone_peak_rss(language: LanguageProfile, *, strict_ram_guard: bool) -> float:
    """Measure clean standalone ``verify()`` Peak RSS in a fresh subprocess without pyarrow."""
    answer = (
        "Müşteriler teslimat tarihinden itibaren 14 gün içinde iade talebi oluşturabilir."
        if language is LanguageProfile.MULTILINGUAL
        else "Standard customers may request a full refund within 14 days of purchase."
    )
    source = (
        "Müşteriler teslimat tarihinden itibaren 14 gün içinde koşulsuz iade talebi oluşturabilir."
        if language is LanguageProfile.MULTILINGUAL
        else "Standard customers may request a full refund within 14 days of purchase."
    )
    script = (
        "from veridiff import verify, VerificationConfig, LanguageProfile; "
        f"r = verify({answer!r}, {source!r}, "
        f"config=VerificationConfig(language=LanguageProfile({language.value!r})), "
        f"local_files_only=True, strict_ram_guard={strict_ram_guard!r}); "
        "print(r.peak_ram_mb)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(proc.stdout.strip().splitlines()[-1])


def classify_failure(pred: ClaimPrediction, *, dataset_name: str) -> str:
    """Assign a deterministic failure taxonomy bucket to a single misclassified claim."""
    if dataset_name == "tr_field_28":
        return "turkish_nli_boundary"
    if pred.numeric_mismatch or pred.numeric_conflict:
        return "numeric_unit_or_rounding"
    if _needs_context(pred.claim_text):
        return "pronoun_or_context_loss"
    if pred.num_evidence_spans >= 2 or len(pred.evidence_text) > 350:
        return "multi_hop_or_cross_sentence"
    return "paraphrase_or_subtle_baseless"


def build_failure_taxonomy(
    claim_results_by_dataset: dict[str, tuple[ClaimPrediction, ...]],
) -> dict[str, Any]:
    """Summarize held-out false positives and false negatives by taxonomy category."""
    counts: Counter[str] = Counter()
    fp_counts: Counter[str] = Counter()
    fn_counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, str]]] = {}

    for ds_name, preds in claim_results_by_dataset.items():
        for pred in preds:
            if pred.pred_hallucinated == pred.gold_hallucinated:
                continue
            bucket = classify_failure(pred, dataset_name=ds_name)
            counts[bucket] += 1
            if pred.pred_hallucinated == 1 and pred.gold_hallucinated == 0:
                fp_counts[bucket] += 1
                err_type = "FP"
            else:
                fn_counts[bucket] += 1
                err_type = "FN"
            bucket_examples = examples.setdefault(bucket, [])
            if len(bucket_examples) < 2:
                snippet = pred.claim_text[:140].replace("\n", " ")
                bucket_examples.append(
                    {
                        "dataset": ds_name,
                        "case_id": pred.case_id,
                        "error_type": err_type,
                        "verdict": pred.verdict.value,
                        "gate_reason": pred.gate_reason,
                        "claim": snippet,
                    }
                )

    return {
        "total_errors": sum(counts.values()),
        "categories": {
            cat: {
                "total": counts[cat],
                "false_positives": fp_counts[cat],
                "false_negatives": fn_counts[cat],
                "examples": examples.get(cat, []),
            }
            for cat in sorted(counts.keys(), key=lambda k: -counts[k])
        },
    }


def _fmt_num(val: float | None, digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "n/a"


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render the publication-ready scientific benchmark report in Markdown."""
    cfg = summary["config"]
    hw = summary["hardware"]
    en_rss = hw["standalone_en_peak_rss_mb"]
    multi_rss = hw["standalone_multi_peak_rss_mb"]
    lines = [
        "# VeriDiff `v0.1.7` Scientific Benchmark Report",
        "",
        (
            "Local-first, zero-Docker 3-layer hybrid hallucination verification benchmark "
            "executed under strict `dev` / `held-out test` isolation "
            "(`RESERVED_TEST_SEEDS = {42, 43, 44, 45}`)."
        ),
        "",
        "## Hardware & Runtime",
        "",
        f"- **Platform:** `{hw['platform']}` (`{hw['machine']}`)",
        f"- **Python:** `{hw['python_version']}`",
        (
            "- **Standalone EN Peak RSS (`Xenova/nli-deberta-v3-small` INT8, "
            f"`strict_ram_guard=True`):** `{en_rss:.1f} MB` (`< 500 MB` budget)"
        ),
        (
            "- **Standalone Multilingual/TR Peak RSS (`mDeBERTa-v3-base` INT8):** "
            f"`{multi_rss:.1f} MB`"
        ),
        (
            f"- **Locked Config:** `tau_low={cfg['tau_low']}`, `tau_high={cfg['tau_high']}`, "
            f"`bm25_threshold={cfg['bm25_threshold']}`, `bm25_rel_floor={cfg['bm25_rel_floor']}`, "
            f"`selective_bm25_context={cfg['selective_bm25_context']}`"
        ),
        "",
        "## `RAGTruth dev` Calibration Summary (`seed=101`, 120 responses / 847 claims)",
        "",
        (
            "- **Accepted:** `selective_bm25_context=True` and `bm25_rel_floor=0.35` improved "
            "Claim Macro-F1 (`0.347 → 0.372`), Claim AUROC (`0.635 → 0.652`), Response AUROC "
            "(`0.615 → 0.636`), and cut p50 latency by **22%** (`787.5 ms → 611.0 ms`), "
            "plus `ingest_markdown` skips heading-only wrapper stubs."
        ),
        (
            "- **Rejected (negative `dev` result):** `sentence_window=True` degraded Claim "
            "AUROC (`0.652 → 0.632`) and Response Macro-F1 (`0.400 → 0.323`) and was **not** "
            "shipped."
        ),
        (
            "- **Operating Points:** Because paraphrased faithful summaries frequently receive "
            "NLI `neutral` rather than `entailment >= 0.75`, every NLI-based mode reports both:"
        ),
        (
            "  1. **Primary (`contradiction_hybrid`):** balanced detection (`CONTRADICTED` or "
            "Layer 1 numeric conflict)."
        ),
        (
            "  2. **Strict Grounding Triage (`strict_grounding`):** high-recall alerting "
            "(flags any non-`SUPPORTED` claim for human/L3 review)."
        ),
        "",
    ]

    for ds_key, ds_title in (
        ("ragtruth_test", "Held-Out `RAGTruth test` (`seed=42`, 150 responses)"),
        ("halueval_test", "Zero-Shot `HaluEval test` (`seed=43`, 150 cases)"),
        ("tr_field_28", "Turkish Field Set (`tr_field_28`, 28 cases, multilingual INT8)"),
    ):
        ds_data = summary["datasets"][ds_key]
        lines.extend(
            [
                f"## {ds_title}",
                "",
                "### Primary Operating Point (Balanced Detection — Response & Claim)",
                "",
                (
                    "| Mode | Resp Macro-F1 | Resp AUROC | Resp P / R | Claim Macro-F1 | "
                    "Claim AUROC | p50 / p95 (ms) | Escalation | Cost / 1k Claims |"
                ),
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode in _ALL_MODES:
            m = ds_data[mode]
            rm = m["response_metrics"]
            cm = m["claim_metrics"]
            c_mf1 = _fmt_num(cm["macro_f1"]) if cm else "—"
            c_auc = _fmt_num(cm["auroc"]) if cm else "—"
            cost_lbl = (
                f"${m['cost_per_1k_claims_usd']:.4f}*"
                if m["cost_is_projected"]
                else f"${m['cost_per_1k_claims_usd']:.4f}"
            )
            lines.append(
                f"| `{mode}` | {rm['macro_f1']:.3f} | {_fmt_num(rm['auroc'])} | "
                f"{rm['precision']:.2f} / {rm['recall']:.2f} | {c_mf1} | {c_auc} | "
                f"{m['p50_latency_ms']:.1f} / {m['p95_latency_ms']:.1f} | "
                f"{m['escalation_rate'] * 100:.1f}% | {cost_lbl} |"
            )

        llm_cost = cfg["llm_only_projected_cost_per_1k_usd"]
        lines.append(
            "| `llm_only (ref)` | — (no API key) | — | — | — | — | — | "
            f"100.0% | `${llm_cost:.4f}*` |"
        )
        lines.append("")

        if ds_key == "tr_field_28":
            lh_acc = ds_data["local_hybrid"]["verdict_accuracy_3class"]
            l2_acc = ds_data["layer2_only"]["verdict_accuracy_3class"]
            l1_acc = ds_data["layer1_only"]["verdict_accuracy_3class"]
            lines.extend(
                [
                    (
                        "- **3-Class Exact Verdict Accuracy (`SUPPORTED` / `UNSUPPORTED` / "
                        f"`CONTRADICTED`):** `layer1_only={_fmt_num(l1_acc)}`, "
                        f"`layer2_only={_fmt_num(l2_acc)}`, `local_hybrid={_fmt_num(lh_acc)}`"
                    ),
                    "",
                ]
            )

        lines.extend(
            [
                "### Strict Grounding Triage (`verdict != SUPPORTED` — High-Recall Review Gate)",
                "",
                (
                    "| Mode | Resp Recall | Resp Precision | Resp Macro-F1 | Resp AUROC | "
                    "Claim Recall | Claim Macro-F1 |"
                ),
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode in ("layer2_only", "local_hybrid", "full_hybrid"):
            m = ds_data[mode]
            srm = m["strict_response_metrics"]
            scm = m["strict_claim_metrics"]
            sc_r = _fmt_num(scm["recall"]) if scm else "—"
            sc_mf1 = _fmt_num(scm["macro_f1"]) if scm else "—"
            lines.append(
                f"| `{mode}` | {srm['recall']:.3f} | {srm['precision']:.3f} | "
                f"{srm['macro_f1']:.3f} | {_fmt_num(srm['auroc'])} | {sc_r} | {sc_mf1} |"
            )
        lines.append("")

    tax = summary["failure_taxonomy"]
    lines.extend(
        [
            "## Failure Taxonomy (`local_hybrid`, primary operating point)",
            "",
            (
                "Total held-out claim errors categorized across all 3 test sets: "
                f"**`{tax['total_errors']}`**."
            ),
            "",
            "| Category | Total | False Positives | False Negatives |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for cat, info in tax["categories"].items():
        lines.append(
            f"| `{cat}` | {info['total']} | {info['false_positives']} | {info['false_negatives']} |"
        )
    lines.append("")
    lines.extend(
        [
            "### Notes & Honest Limitations",
            "",
            (
                "- `*` **Projected Cost:** No external LLM API keys were configured in this "
                "local benchmark environment, so `full_hybrid` and `llm_only` report **measured "
                "gray-zone escalation rate** and **projected cost/1,000 claims** using transparent "
                "`gpt-4o-mini` list pricing (`$0.15/1M` input, `$0.60/1M` output; avg 380 in / "
                "60 out tokens). Live Layer 3 accuracy numbers are intentionally omitted rather "
                "than simulated."
            ),
            (
                "- **Paraphrased summaries:** Small INT8 NLI models (`DeBERTa-v3-small`) are "
                "calibrated tightly on short SNLI/MNLI premises; heavily paraphrased faithful "
                "summaries often land in `neutral`, making dual operating point reporting "
                "essential."
            ),
            (
                "- **Peak RSS note:** In-process benchmark runs also load `pyarrow` parquet "
                "tables; standalone RSS above reflects clean `verify()` memory without `pyarrow`."
            ),
            "",
            "## Reproduction",
            "",
            "```bash",
            "pip install -e '.[dev,bench]'",
            "HF_HUB_OFFLINE=1 python -m benchmarks.run_benchmark \\",
            "  --stage held-out --ragtruth-test-limit 150 --halueval-test-limit 150 \\",
            f"  --tau-low {cfg['tau_low']} --tau-high {cfg['tau_high']} \\",
            f"  --bm25-threshold {cfg['bm25_threshold']} "
            f"--bm25-rel-floor {cfg['bm25_rel_floor']} \\",
            "  --selective-bm25-context \\",
            "  --output benchmarks/results/v0.1.7_benchmark_summary.json \\",
            "  --report-md benchmarks/results/v0.1.7_benchmark_report.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _run_dev_baseline(limit: int, seed: int) -> dict[str, Any]:
    dev_cases = load_ragtruth_dev(limit=limit, seed=seed)
    with OnnxNliScorer(language=LanguageProfile.EN, local_files_only=True) as scorer:
        bm25_res = evaluate_mode(dev_cases, mode="bm25_only", dataset_name="ragtruth_dev")
        l1_res = evaluate_mode(dev_cases, mode="layer1_only", dataset_name="ragtruth_dev")
        l2_res = evaluate_mode(
            dev_cases, mode="layer2_only", dataset_name="ragtruth_dev", nli_scorer=scorer
        )
        hyb_res = evaluate_mode(
            dev_cases, mode="local_hybrid", dataset_name="ragtruth_dev", nli_scorer=scorer
        )
    return {
        "stage": "dev-baseline",
        "seed": seed,
        "limit": len(dev_cases),
        "results": {
            "bm25_only": _mode_summary(bm25_res),
            "layer1_only": _mode_summary(l1_res),
            "layer2_only": _mode_summary(l2_res),
            "local_hybrid": _mode_summary(hyb_res),
        },
    }


def _run_dev_calibrate(limit: int, seed: int) -> dict[str, Any]:
    dev_cases = load_ragtruth_dev(limit=limit, seed=seed)

    best_bm25_t = 3.0
    best_bm25_f1 = -1.0
    for thresh in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0):
        res = evaluate_mode(
            dev_cases, mode="bm25_only", dataset_name="ragtruth_dev", bm25_threshold=thresh
        )
        if res.response_metrics.macro_f1 > best_bm25_f1:
            best_bm25_f1 = res.response_metrics.macro_f1
            best_bm25_t = thresh

    with OnnxNliScorer(language=LanguageProfile.EN, local_files_only=True) as scorer:
        before = evaluate_mode(
            dev_cases,
            mode="local_hybrid",
            dataset_name="ragtruth_dev",
            nli_scorer=scorer,
            bm25_rel_floor=0.0,
            sentence_window=False,
            selective_bm25_context=False,
        )
        with_sel_ctx = evaluate_mode(
            dev_cases,
            mode="local_hybrid",
            dataset_name="ragtruth_dev",
            nli_scorer=scorer,
            bm25_rel_floor=0.0,
            sentence_window=False,
            selective_bm25_context=True,
        )
        with_rel_floor = evaluate_mode(
            dev_cases,
            mode="local_hybrid",
            dataset_name="ragtruth_dev",
            nli_scorer=scorer,
            bm25_rel_floor=DEFAULT_BM25_REL_FLOOR,
            sentence_window=False,
            selective_bm25_context=True,
        )

        cached_cases: list[
            tuple[int, list[tuple[int, NumericSignal, tuple[NliProbabilities, ...]]]]
        ] = []
        for case in dev_cases:
            chunks = ingest_text(case.source, source_id=case.case_id)
            claims = decompose_claims(case.answer, include_context=True, split_clauses=True)
            gold_labels = align_ragtruth_claims(claims, case.hallucination_spans)
            retriever = BM25Retriever(chunks)
            per_claim: list[tuple[int, NumericSignal, tuple[NliProbabilities, ...]]] = []
            for claim, gold_c in zip(claims, gold_labels, strict=True):
                ctx_ret = claim.context_prefix if _needs_context(claim.text) else None
                spans = retriever.retrieve(claim.text, top_k=3, context_prefix=ctx_ret)
                if spans and spans[0].retrieval_score > 0.0:
                    min_s = spans[0].retrieval_score * DEFAULT_BM25_REL_FLOOR
                    spans = tuple(s for s in spans if s.retrieval_score >= min_s) or (spans[0],)
                num_sig = check_numeric_consistency(claim.text, spans)
                span_inputs = _maybe_window_spans(claim.text, spans, enabled=False)
                span_probs = (
                    scorer.score_claim_spans(
                        claim.text, span_inputs, context_prefix=claim.context_prefix
                    )
                    if span_inputs
                    else ()
                )
                per_claim.append((gold_c, num_sig, span_probs))
            cached_cases.append((1 if case.hallucinated else 0, per_claim))

        grid_results: list[dict[str, Any]] = []
        for tau_low in (0.15, 0.25, 0.35, 0.45):
            for tau_high in (0.55, 0.65, 0.75, 0.85, 0.90):
                if tau_low >= tau_high:
                    continue
                g_cfg = VerificationConfig(
                    language=LanguageProfile.EN,
                    top_k=3,
                    tau_low=tau_low,
                    tau_high=tau_high,
                    enable_llm_judge=False,
                )
                c_gold, c_pred, c_prob = [], [], []
                r_gold, r_pred, r_prob = [], [], []
                for gold_r, items in cached_cases:
                    rc_preds, rc_probs = [], []
                    for gold_c, num_sig, span_probs in items:
                        best_nli = _select_most_decisive(span_probs)[0] if span_probs else None
                        dec = decide_claim_verdict(num_sig, best_nli, g_cfg, span_probs=span_probs)
                        ph = (
                            1
                            if (dec.verdict is Verdict.CONTRADICTED or num_sig.conflicting_pairs)
                            else 0
                        )
                        pr = (
                            max(best_nli.contradiction, 0.85 if num_sig.conflicting_pairs else 0.0)
                            if best_nli is not None
                            else (0.85 if num_sig.conflicting_pairs else 0.15)
                        )
                        if _has_conflicting_spans(span_probs, tau_low):
                            pr = max(pr, 0.35)
                        c_gold.append(gold_c)
                        c_pred.append(ph)
                        c_prob.append(pr)
                        rc_preds.append(ph)
                        rc_probs.append(pr)
                    r_gold.append(gold_r)
                    r_pred.append(1 if any(p == 1 for p in rc_preds) else 0)
                    r_prob.append(max(rc_probs) if rc_probs else 0.0)
                cm = compute_binary_metrics(c_gold, c_pred, c_prob)
                rm = compute_binary_metrics(r_gold, r_pred, r_prob)
                grid_results.append(
                    {
                        "tau_low": tau_low,
                        "tau_high": tau_high,
                        "claim_macro_f1": cm.macro_f1,
                        "claim_auroc": cm.auroc,
                        "claim_ece": cm.ece,
                        "response_macro_f1": rm.macro_f1,
                        "response_auroc": rm.auroc,
                    }
                )

    return {
        "stage": "calibrate",
        "seed": seed,
        "limit": len(dev_cases),
        "best_bm25_threshold": best_bm25_t,
        "best_bm25_response_macro_f1": best_bm25_f1,
        "ablation_dev": {
            "baseline": _mode_summary(before),
            "selective_bm25_context": _mode_summary(with_sel_ctx),
            "sel_ctx+rel_floor_0.35": _mode_summary(with_rel_floor),
        },
        "grid_top5": sorted(
            grid_results,
            key=lambda g: (g["claim_macro_f1"], g["response_macro_f1"]),
            reverse=True,
        )[:5],
    }


def _run_held_out(
    *,
    ragtruth_limit: int,
    halueval_limit: int,
    tau_low: float,
    tau_high: float,
    bm25_threshold: float,
    bm25_rel_floor: float,
    sentence_window: bool,
    selective_bm25_context: bool,
) -> dict[str, Any]:
    rt_test = load_ragtruth_test(limit=ragtruth_limit, seed=RAGTRUTH_TEST_SEED)
    he_test = load_halueval_test(limit=halueval_limit, seed=HALUEVAL_TEST_SEED)
    tr_test = load_tr_field_dataset()

    en_rss = measure_standalone_peak_rss(LanguageProfile.EN, strict_ram_guard=True)
    multi_rss = measure_standalone_peak_rss(LanguageProfile.MULTILINGUAL, strict_ram_guard=False)

    report: dict[str, Any] = {
        "stage": "held-out",
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "standalone_en_peak_rss_mb": round(en_rss, 2),
            "standalone_multi_peak_rss_mb": round(multi_rss, 2),
        },
        "config": {
            "ragtruth_test_seed": RAGTRUTH_TEST_SEED,
            "halueval_test_seed": HALUEVAL_TEST_SEED,
            "dev_seed": DEV_SEED,
            "tau_low": tau_low,
            "tau_high": tau_high,
            "bm25_threshold": bm25_threshold,
            "bm25_rel_floor": bm25_rel_floor,
            "sentence_window": sentence_window,
            "selective_bm25_context": selective_bm25_context,
            "llm_only_projected_cost_per_1k_usd": estimate_cost_per_1k_claims(1.0),
        },
        "datasets": {},
    }

    taxonomy_inputs: dict[str, tuple[ClaimPrediction, ...]] = {}

    with OnnxNliScorer(language=LanguageProfile.EN, local_files_only=True) as en_scorer:
        for ds_name, ds_cases in (("ragtruth_test", rt_test), ("halueval_test", he_test)):
            ds_out: dict[str, Any] = {}
            for mode in _ALL_MODES:
                res = evaluate_mode(
                    ds_cases,
                    mode=mode,
                    dataset_name=ds_name,
                    nli_scorer=None if mode in {"bm25_only", "layer1_only"} else en_scorer,
                    language=LanguageProfile.EN,
                    tau_low=tau_low,
                    tau_high=tau_high,
                    bm25_threshold=bm25_threshold,
                    bm25_rel_floor=bm25_rel_floor,
                    sentence_window=sentence_window,
                    selective_bm25_context=selective_bm25_context,
                )
                ds_out[mode] = _mode_summary(res)
                if mode == "local_hybrid":
                    taxonomy_inputs[ds_name] = res.claim_predictions
            report["datasets"][ds_name] = ds_out

    with OnnxNliScorer(language=LanguageProfile.MULTILINGUAL, local_files_only=True) as tr_scorer:
        tr_out: dict[str, Any] = {}
        for mode in _ALL_MODES:
            res = evaluate_mode(
                tr_test,
                mode=mode,
                dataset_name="tr_field_28",
                nli_scorer=None if mode in {"bm25_only", "layer1_only"} else tr_scorer,
                language=LanguageProfile.MULTILINGUAL,
                tau_low=tau_low,
                tau_high=tau_high,
                bm25_threshold=bm25_threshold,
                bm25_rel_floor=bm25_rel_floor,
                sentence_window=sentence_window,
                selective_bm25_context=selective_bm25_context,
            )
            tr_out[mode] = _mode_summary(res)
            if mode == "local_hybrid":
                taxonomy_inputs["tr_field_28"] = res.claim_predictions
        report["datasets"]["tr_field_28"] = tr_out

    report["failure_taxonomy"] = build_failure_taxonomy(taxonomy_inputs)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="VeriDiff scientific benchmark runner.")
    parser.add_argument(
        "--stage",
        choices=("dev-baseline", "calibrate", "held-out"),
        required=True,
    )
    parser.add_argument("--dev-limit", type=int, default=120)
    parser.add_argument("--dev-seed", type=int, default=DEV_SEED)
    parser.add_argument("--ragtruth-test-limit", type=int, default=150)
    parser.add_argument("--halueval-test-limit", type=int, default=150)
    parser.add_argument("--tau-low", type=float, default=DEFAULT_TAU_LOW)
    parser.add_argument("--tau-high", type=float, default=DEFAULT_TAU_HIGH)
    parser.add_argument("--bm25-threshold", type=float, default=3.0)
    parser.add_argument("--bm25-rel-floor", type=float, default=DEFAULT_BM25_REL_FLOOR)
    parser.add_argument("--sentence-window", action="store_true")
    parser.add_argument("--selective-bm25-context", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--report-md", type=Path, default=None)
    args = parser.parse_args()

    if args.stage == "dev-baseline":
        payload = _run_dev_baseline(args.dev_limit, args.dev_seed)
    elif args.stage == "calibrate":
        payload = _run_dev_calibrate(args.dev_limit, args.dev_seed)
    else:
        payload = _run_held_out(
            ragtruth_limit=args.ragtruth_test_limit,
            halueval_limit=args.halueval_test_limit,
            tau_low=args.tau_low,
            tau_high=args.tau_high,
            bm25_threshold=args.bm25_threshold,
            bm25_rel_floor=args.bm25_rel_floor,
            sentence_window=bool(args.sentence_window),
            selective_bm25_context=bool(args.selective_bm25_context),
        )

    rendered = json.dumps(payload, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if args.report_md is not None and args.stage == "held-out":
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(render_markdown_report(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
