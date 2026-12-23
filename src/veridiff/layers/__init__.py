"""Verification layers for VeriDiff (Layer 1 deterministic, Layer 2 ONNX NLI, Layer 3 LLM)."""

from __future__ import annotations

from veridiff.layers.numeric import (
    NormalizedQuantity,
    QuantityKind,
    check_numeric_consistency,
    extract_quantities,
)

__all__ = [
    "NormalizedQuantity",
    "QuantityKind",
    "check_numeric_consistency",
    "extract_quantities",
]
