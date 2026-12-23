"""VeriDiff: local-first hybrid hallucination verification and regression eval diff engine."""

from __future__ import annotations

from veridiff.constants import RESERVED_TEST_SEEDS, assert_not_reserved_seed
from veridiff.decompose import decompose_claims
from veridiff.ingest import (
    ingest_file,
    ingest_json,
    ingest_markdown,
    ingest_pdf,
    ingest_sources,
    ingest_text,
)
from veridiff.layers import (
    NormalizedQuantity,
    QuantityKind,
    check_numeric_consistency,
    extract_quantities,
)
from veridiff.retrieve import BM25Retriever, retrieve_evidence
from veridiff.schemas import (
    CaseRegression,
    ClaimResult,
    DecomposeMode,
    EvalDiffReport,
    EvidenceSpan,
    ExtractedClaim,
    LanguageProfile,
    LayerSignals,
    NliProbabilities,
    NumericSignal,
    RetrievalMode,
    SourceChunk,
    Verdict,
    VerificationConfig,
    VerificationReport,
)

__version__ = "0.1.0"

__all__ = [
    "RESERVED_TEST_SEEDS",
    "BM25Retriever",
    "CaseRegression",
    "ClaimResult",
    "DecomposeMode",
    "EvalDiffReport",
    "EvidenceSpan",
    "ExtractedClaim",
    "LanguageProfile",
    "LayerSignals",
    "NliProbabilities",
    "NormalizedQuantity",
    "NumericSignal",
    "QuantityKind",
    "RetrievalMode",
    "SourceChunk",
    "Verdict",
    "VerificationConfig",
    "VerificationReport",
    "__version__",
    "assert_not_reserved_seed",
    "check_numeric_consistency",
    "decompose_claims",
    "extract_quantities",
    "ingest_file",
    "ingest_json",
    "ingest_markdown",
    "ingest_pdf",
    "ingest_sources",
    "ingest_text",
    "retrieve_evidence",
]
