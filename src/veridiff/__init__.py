"""VeriDiff: local-first hybrid hallucination verification and regression eval diff engine."""

from __future__ import annotations

from veridiff.constants import RESERVED_TEST_SEEDS, assert_not_reserved_seed
from veridiff.schemas import (
    CaseRegression,
    ClaimResult,
    DecomposeMode,
    EvalDiffReport,
    EvidenceSpan,
    LanguageProfile,
    LayerSignals,
    NliProbabilities,
    NumericSignal,
    RetrievalMode,
    Verdict,
    VerificationConfig,
    VerificationReport,
)

__version__ = "0.1.0"

__all__ = [
    "RESERVED_TEST_SEEDS",
    "CaseRegression",
    "ClaimResult",
    "DecomposeMode",
    "EvalDiffReport",
    "EvidenceSpan",
    "LanguageProfile",
    "LayerSignals",
    "NliProbabilities",
    "NumericSignal",
    "RetrievalMode",
    "Verdict",
    "VerificationConfig",
    "VerificationReport",
    "__version__",
    "assert_not_reserved_seed",
]
