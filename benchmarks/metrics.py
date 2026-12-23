"""Deterministic evaluation metrics and span alignment for VeriDiff benchmarks."""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from veridiff.schemas import ExtractedClaim


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Binary hallucination-detection metrics (positive class = hallucinated)."""

    precision: float
    recall: float
    f1: float
    macro_f1: float
    auroc: float | None
    ece: float
    support_pos: int
    support_neg: int
    tp: int
    fp: int
    tn: int
    fn: int


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Compute exact Mann-Whitney U AUROC handling ties via average ranks."""
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must have equal non-zero length.")

    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    indexed = sorted(enumerate(scores), key=lambda item: item[1])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j

    rank_sum_pos = sum(ranks[idx] for idx, y in enumerate(labels) if y == 1)
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return u_stat / (n_pos * n_neg)


def compute_ece(
    labels: Sequence[int],
    probs: Sequence[float],
    *,
    n_bins: int = 10,
) -> float:
    """Compute equal-width Expected Calibration Error on probabilities in ``[0, 1]``."""
    if len(labels) != len(probs) or not labels:
        raise ValueError("labels and probs must have equal non-zero length.")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")

    total = len(labels)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            idx
            for idx, p in enumerate(probs)
            if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)
        ]
        if not indices:
            continue
        avg_conf = sum(max(0.0, min(1.0, probs[idx])) for idx in indices) / len(indices)
        avg_acc = sum(float(labels[idx]) for idx in indices) / len(indices)
        ece += (len(indices) / total) * abs(avg_acc - avg_conf)
    return ece


def compute_binary_metrics(
    labels: Sequence[int],
    preds: Sequence[int],
    probs: Sequence[float],
) -> ClassificationMetrics:
    """Compute precision, recall, F1, macro-F1, AUROC, and ECE for binary detection."""
    if not (len(labels) == len(preds) == len(probs)):
        raise ValueError("labels, preds, and probs must have equal length.")
    if not labels:
        return ClassificationMetrics(0.0, 0.0, 0.0, 0.0, None, 0.0, 0, 0, 0, 0, 0, 0)

    tp = sum(1 for y, yhat in zip(labels, preds, strict=True) if y == 1 and yhat == 1)
    fp = sum(1 for y, yhat in zip(labels, preds, strict=True) if y == 0 and yhat == 1)
    tn = sum(1 for y, yhat in zip(labels, preds, strict=True) if y == 0 and yhat == 0)
    fn = sum(1 for y, yhat in zip(labels, preds, strict=True) if y == 1 and yhat == 0)

    pos_p = _safe_div(tp, tp + fp)
    pos_r = _safe_div(tp, tp + fn)
    pos_f1 = _safe_div(2.0 * pos_p * pos_r, pos_p + pos_r)

    neg_p = _safe_div(tn, tn + fn)
    neg_r = _safe_div(tn, tn + fp)
    neg_f1 = _safe_div(2.0 * neg_p * neg_r, neg_p + neg_r)

    macro_f1 = (pos_f1 + neg_f1) / 2.0
    auroc = compute_auroc(labels, probs)
    ece = compute_ece(labels, probs)

    return ClassificationMetrics(
        precision=round(pos_p, 6),
        recall=round(pos_r, 6),
        f1=round(pos_f1, 6),
        macro_f1=round(macro_f1, 6),
        auroc=round(auroc, 6) if auroc is not None else None,
        ece=round(ece, 6),
        support_pos=tp + fn,
        support_neg=tn + fp,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def parse_ragtruth_spans(raw_labels: object) -> tuple[tuple[int, int, str], ...]:
    """Parse RAGTruth ``hallucination_labels`` string/list into ``(start, end, label_type)``."""
    parsed: object
    if raw_labels is None:
        return ()
    if isinstance(raw_labels, str):
        stripped = raw_labels.strip()
        if not stripped or stripped == "[]":
            return ()
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                return ()
    else:
        parsed = raw_labels

    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return ()

    spans: list[tuple[int, int, str]] = []
    for item in parsed:
        if not isinstance(item, Mapping):
            continue
        start = item.get("start")
        end = item.get("end")
        label_type = str(item.get("label_type") or "unknown")
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and not isinstance(start, bool)
            and not isinstance(end, bool)
            and end > start
        ):
            spans.append((start, end, label_type))
    return tuple(spans)


def align_ragtruth_claims(
    claims: Sequence[ExtractedClaim],
    hallucination_spans: Sequence[tuple[int, int, str]],
) -> tuple[int, ...]:
    """Label each extracted claim as ``1`` if it overlaps any gold hallucination span."""
    labels: list[int] = []
    for claim in claims:
        overlaps = any(
            claim.start_char < span_end and claim.end_char > span_start
            for span_start, span_end, _ in hallucination_spans
        )
        labels.append(1 if overlaps else 0)
    return tuple(labels)


def estimate_cost_per_1k_claims(
    escalation_rate: float,
    *,
    avg_input_tokens: int = 380,
    avg_output_tokens: int = 60,
    input_price_per_1m: float = 0.15,
    output_price_per_1m: float = 0.60,
) -> float:
    """Estimate Layer 3 cost per 1,000 claims using transparent gpt-4o-mini list pricing."""
    rate = max(0.0, min(1.0, escalation_rate))
    per_call = (avg_input_tokens / 1_000_000.0) * input_price_per_1m + (
        avg_output_tokens / 1_000_000.0
    ) * output_price_per_1m
    return round(rate * 1000.0 * per_call, 4)


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile without external dependencies."""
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
    return ordered[lo] * (1.0 - (rank - lo)) + ordered[hi] * (rank - lo)
