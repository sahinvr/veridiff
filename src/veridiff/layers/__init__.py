"""Verification layers for VeriDiff (Layer 1 deterministic, Layer 2 ONNX NLI, Layer 3 LLM)."""

from __future__ import annotations

from veridiff.layers.llm_judge import (
    HttpLlmJudge,
    LlmJudgeConfig,
    LlmJudgeDecision,
    LlmJudgeProtocol,
    LlmProvider,
    parse_judge_response,
    redact_pii_text,
)
from veridiff.layers.nli_onnx import (
    EN_TASKSOURCE_NLI_SPEC,
    ModelSpec,
    OnnxNliScorer,
    ResolvedModelFiles,
    check_ram_budget,
    default_cache_dir,
    get_model_spec,
    get_peak_rss_mb,
    get_profile_defaults,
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
    "EN_TASKSOURCE_NLI_SPEC",
    "HttpLlmJudge",
    "LlmJudgeConfig",
    "LlmJudgeDecision",
    "LlmJudgeProtocol",
    "LlmProvider",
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
    "get_profile_defaults",
    "is_model_cached",
    "logits_to_nli_probabilities",
    "parse_judge_response",
    "parse_label_mapping",
    "redact_pii_text",
    "resolve_model_files",
]
