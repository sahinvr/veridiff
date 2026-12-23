"""Verification layers for VeriDiff (Layer 1 deterministic, Layer 2 ONNX NLI, Layer 3 LLM)."""

from __future__ import annotations

from veridiff.layers.nli_onnx import (
    ModelSpec,
    OnnxNliScorer,
    ResolvedModelFiles,
    check_ram_budget,
    default_cache_dir,
    get_model_spec,
    get_peak_rss_mb,
    is_model_cached,
    logits_to_nli_probabilities,
    parse_label_mapping,
    resolve_model_files,
)
from veridiff.layers.numeric import (
    NormalizedQuantity,
    QuantityKind,
    check_numeric_consistency,
    extract_quantities,
)

__all__ = [
    "ModelSpec",
    "NormalizedQuantity",
    "OnnxNliScorer",
    "QuantityKind",
    "ResolvedModelFiles",
    "check_numeric_consistency",
    "check_ram_budget",
    "default_cache_dir",
    "extract_quantities",
    "get_model_spec",
    "get_peak_rss_mb",
    "is_model_cached",
    "logits_to_nli_probabilities",
    "parse_label_mapping",
    "resolve_model_files",
]
