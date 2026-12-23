"""Strict Pydantic v2 data contracts for VeriDiff."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from veridiff.constants import (
    DEFAULT_EN_ACCURATE_MAX_RAM_MB,
    DEFAULT_EN_ACCURATE_TAU_HIGH,
    DEFAULT_EN_ACCURATE_TAU_LOW,
    DEFAULT_MAX_RAM_MB,
    DEFAULT_MULTI_MAX_RAM_MB,
    DEFAULT_MULTI_TAU_HIGH,
    DEFAULT_MULTI_TAU_LOW,
    DEFAULT_TAU_HIGH,
    DEFAULT_TAU_LOW,
    PROBABILITY_SUM_TOLERANCE,
)


class Verdict(StrEnum):
    """Canonical verification verdict assigned to each claim."""

    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"


class LanguageProfile(StrEnum):
    """Active NLI language profile."""

    EN = "en"
    EN_ACCURATE = "en_accurate"
    MULTILINGUAL = "multilingual"


class DecomposeMode(StrEnum):
    """Claim decomposition strategy."""

    DETERMINISTIC = "deterministic"
    LLM = "llm"


class RetrievalMode(StrEnum):
    """Evidence retrieval strategy."""

    BM25 = "bm25"
    HYBRID = "hybrid"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class NumericSignal(_StrictModel):
    """Layer 1 deterministic numeric, date, percentage, and unit check signal."""

    has_numeric_claim: bool = False
    mismatch_detected: bool = False
    missing_values: tuple[str, ...] = ()
    conflicting_pairs: tuple[tuple[str, str], ...] = ()
    note: str | None = None


class NliProbabilities(_StrictModel):
    """Normalized 3-class probabilities from Layer 2 ONNX NLI inference."""

    entailment: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)
    contradiction: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_probability_sum(self) -> NliProbabilities:
        total = self.entailment + self.neutral + self.contradiction
        if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise ValueError(
                f"NLI probabilities must sum to 1.0 within ±{PROBABILITY_SUM_TOLERANCE}, "
                f"got {total:.6f}."
            )
        return self


class SourceChunk(_StrictModel):
    """Normalized source text chunk with exact character provenance."""

    source_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    page_num: int | None = Field(default=None, ge=1)
    section: str | None = None

    @model_validator(mode="after")
    def _validate_char_bounds(self) -> SourceChunk:
        if self.end_char < self.start_char:
            raise ValueError(
                f"end_char ({self.end_char}) must be greater than or equal to "
                f"start_char ({self.start_char})."
            )
        return self


class ExtractedClaim(_StrictModel):
    """Deterministically extracted claim with optional previous-sentence context."""

    claim_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    context_prefix: str | None = None
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    sentence_index: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_char_bounds(self) -> ExtractedClaim:
        if self.end_char < self.start_char:
            raise ValueError(
                f"end_char ({self.end_char}) must be greater than or equal to "
                f"start_char ({self.start_char})."
            )
        return self


class EvidenceSpan(_StrictModel):
    """Exact source span retrieved as evidence for a claim."""

    source_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    page_num: int | None = Field(default=None, ge=1)
    retrieval_score: float = Field(default=0.0, ge=0.0)
    chunk_id: str | None = None
    section: str | None = None

    @model_validator(mode="after")
    def _validate_char_bounds(self) -> EvidenceSpan:
        if self.end_char < self.start_char:
            raise ValueError(
                f"end_char ({self.end_char}) must be greater than or equal to "
                f"start_char ({self.start_char})."
            )
        return self


class LayerSignals(_StrictModel):
    """Transparent per-layer diagnostic signals backing a claim verdict."""

    numeric: NumericSignal = Field(default_factory=NumericSignal)
    nli_probs: NliProbabilities | None = None
    nli_model: str | None = None
    gate_reason: str | None = None
    llm_escalated: bool = False
    llm_model: str | None = None
    llm_rationale: str | None = None


class ClaimResult(_StrictModel):
    """Verification outcome and evidence attribution for a single claim."""

    claim_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=1)
    context_prefix: str | None = None
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_spans: tuple[EvidenceSpan, ...] = ()
    signals: LayerSignals = Field(default_factory=LayerSignals)
    latency_ms: float = Field(default=0.0, ge=0.0)


class VerificationConfig(_StrictModel):
    """Runtime verification configuration with privacy-first local defaults."""

    language: LanguageProfile = LanguageProfile.EN
    decompose_mode: DecomposeMode = DecomposeMode.DETERMINISTIC
    retrieval_mode: RetrievalMode = RetrievalMode.BM25
    top_k: int = Field(default=3, ge=1, le=20)
    tau_low: float = Field(default=DEFAULT_TAU_LOW, ge=0.0, le=1.0)
    tau_high: float = Field(default=DEFAULT_TAU_HIGH, ge=0.0, le=1.0)
    enable_llm_judge: bool = False
    redact_pii: bool = False
    max_ram_mb: int = Field(default=DEFAULT_MAX_RAM_MB, ge=128)

    @model_validator(mode="before")
    @classmethod
    def _apply_profile_defaults(cls, data: object) -> object:
        if not isinstance(data, Mapping):
            return data
        raw_lang = data.get("language")
        if raw_lang is None:
            return data
        try:
            lang = (
                raw_lang
                if isinstance(raw_lang, LanguageProfile)
                else LanguageProfile(str(raw_lang))
            )
        except ValueError:
            return data
        updated = dict(data)
        defaults = cls._profile_defaults(lang)
        for key, value in defaults.items():
            if key not in updated:
                updated[key] = value
        return updated

    @model_validator(mode="after")
    def _validate_thresholds(self) -> VerificationConfig:
        if self.tau_low >= self.tau_high:
            raise ValueError(
                f"tau_low ({self.tau_low}) must be strictly less than tau_high ({self.tau_high})."
            )
        return self

    @staticmethod
    def _profile_defaults(language: LanguageProfile) -> dict[str, object]:
        if language is LanguageProfile.EN_ACCURATE:
            return {
                "tau_low": DEFAULT_EN_ACCURATE_TAU_LOW,
                "tau_high": DEFAULT_EN_ACCURATE_TAU_HIGH,
                "max_ram_mb": DEFAULT_EN_ACCURATE_MAX_RAM_MB,
            }
        if language is LanguageProfile.MULTILINGUAL:
            return {
                "tau_low": DEFAULT_MULTI_TAU_LOW,
                "tau_high": DEFAULT_MULTI_TAU_HIGH,
                "max_ram_mb": DEFAULT_MULTI_MAX_RAM_MB,
            }
        return {
            "tau_low": DEFAULT_TAU_LOW,
            "tau_high": DEFAULT_TAU_HIGH,
            "max_ram_mb": DEFAULT_MAX_RAM_MB,
        }

    @classmethod
    def for_profile(
        cls,
        language: LanguageProfile,
        *,
        decompose_mode: DecomposeMode | None = None,
        retrieval_mode: RetrievalMode | None = None,
        top_k: int | None = None,
        tau_low: float | None = None,
        tau_high: float | None = None,
        enable_llm_judge: bool | None = None,
        redact_pii: bool | None = None,
        max_ram_mb: int | None = None,
    ) -> VerificationConfig:
        """Build a ``VerificationConfig`` using dev-calibrated defaults for ``language``."""
        payload: dict[str, object] = {"language": language, **cls._profile_defaults(language)}
        overrides: dict[str, object] = {
            "decompose_mode": decompose_mode,
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "tau_low": tau_low,
            "tau_high": tau_high,
            "enable_llm_judge": enable_llm_judge,
            "redact_pii": redact_pii,
            "max_ram_mb": max_ram_mb,
        }
        for key, value in overrides.items():
            if value is not None:
                payload[key] = value
        return cls.model_validate(payload)


class VerificationReport(_StrictModel):
    """Aggregate report returned by a verification run."""

    report_id: str = Field(default_factory=lambda: uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    claims: tuple[ClaimResult, ...] = ()
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    contradiction_rate: float = Field(ge=0.0, le=1.0)
    unsupported_rate: float = Field(ge=0.0, le=1.0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    peak_ram_mb: float | None = Field(default=None, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    config: VerificationConfig = Field(default_factory=VerificationConfig)

    @model_validator(mode="after")
    def _validate_rate_consistency(self) -> VerificationReport:
        if not self.claims:
            if (
                self.faithfulness_score != 0.0
                or self.contradiction_rate != 0.0
                or self.unsupported_rate != 0.0
            ):
                raise ValueError(
                    "Empty reports must set faithfulness_score, contradiction_rate, "
                    "and unsupported_rate to 0.0."
                )
            return self

        total = self.faithfulness_score + self.contradiction_rate + self.unsupported_rate
        if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise ValueError(
                "Report rates must sum to 1.0 within "
                f"±{PROBABILITY_SUM_TOLERANCE} when claims are present, got {total:.6f}."
            )
        return self

    @classmethod
    def from_claims(
        cls,
        claims: Sequence[ClaimResult],
        *,
        config: VerificationConfig | None = None,
        total_latency_ms: float = 0.0,
        peak_ram_mb: float | None = None,
        estimated_cost_usd: float = 0.0,
        report_id: str | None = None,
    ) -> VerificationReport:
        """Build a validated report by computing exact verdict ratios from claims."""
        claim_tuple = tuple(claims)
        total = len(claim_tuple)
        if total == 0:
            faithfulness = 0.0
            contradiction = 0.0
            unsupported = 0.0
        else:
            supported_count = sum(1 for c in claim_tuple if c.verdict is Verdict.SUPPORTED)
            contradicted_count = sum(1 for c in claim_tuple if c.verdict is Verdict.CONTRADICTED)
            unsupported_count = sum(1 for c in claim_tuple if c.verdict is Verdict.UNSUPPORTED)
            faithfulness = supported_count / total
            contradiction = contradicted_count / total
            unsupported = unsupported_count / total

        kwargs: dict[str, object] = {
            "claims": claim_tuple,
            "faithfulness_score": faithfulness,
            "contradiction_rate": contradiction,
            "unsupported_rate": unsupported,
            "total_latency_ms": total_latency_ms,
            "peak_ram_mb": peak_ram_mb,
            "estimated_cost_usd": estimated_cost_usd,
            "config": config if config is not None else VerificationConfig(),
        }
        if report_id is not None:
            kwargs["report_id"] = report_id
        return cls.model_validate(kwargs)


class CaseRegression(_StrictModel):
    """Per-case verdict transition between baseline and candidate eval runs."""

    case_id: str = Field(min_length=1)
    baseline_verdict: Verdict
    candidate_verdict: Verdict
    baseline_faithfulness: float = Field(ge=0.0, le=1.0)
    candidate_faithfulness: float = Field(ge=0.0, le=1.0)
    reason: str | None = None


class EvalDiffReport(_StrictModel):
    """Regression comparison between two tagged evaluation runs."""

    baseline_tag: str = Field(min_length=1)
    candidate_tag: str = Field(min_length=1)
    total_cases: int = Field(ge=0)
    baseline_faithfulness: float = Field(ge=0.0, le=1.0)
    candidate_faithfulness: float = Field(ge=0.0, le=1.0)
    delta_faithfulness: float
    baseline_contradiction_rate: float = Field(ge=0.0, le=1.0)
    candidate_contradiction_rate: float = Field(ge=0.0, le=1.0)
    delta_contradiction_rate: float
    delta_latency_ms: float
    delta_cost_usd: float
    regressions: tuple[CaseRegression, ...] = ()
    improvements: tuple[CaseRegression, ...] = ()
    gate_passed: bool
    gate_reasons: tuple[str, ...] = ()
