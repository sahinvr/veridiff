"""Layer 3: optional selective structured-output LLM Judge adapter (OFF by default)."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import TracebackType
from typing import Protocol
from urllib.parse import urlparse

import httpx

from veridiff.layers.numeric import check_numeric_consistency
from veridiff.schemas import NliProbabilities, Verdict

_DEFAULT_BASE_URLS: dict[str, str] = {
    "openai_compat": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "ollama": "http://127.0.0.1:11434",
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IBAN_RE = re.compile(
    r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,4})?\b",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}(?!\w)"
)
_CARD_OR_ID_RE = re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)|\b\d{11}\b")
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 503, 504})
_MAX_RETRY_DELAY_S = 60.0

_SYSTEM_PROMPT = (
    "You are a strict factual verification judge. Given a claim and source evidence excerpts, "
    "determine whether the evidence supports the claim, contradicts it, or does not provide "
    "enough information. Respond ONLY with a valid JSON object matching:\n"
    '{"verdict": "SUPPORTED" | "UNSUPPORTED" | "CONTRADICTED", '
    '"confidence": <float between 0.0 and 1.0>, '
    '"rationale": "<concise single-sentence explanation>"}'
)


class LlmProvider(StrEnum):
    """Supported Layer 3 LLM Judge HTTP backends."""

    OPENAI_COMPAT = "openai_compat"
    GEMINI = "gemini"
    OLLAMA = "ollama"


@dataclass(frozen=True, slots=True)
class LlmJudgeConfig:
    """Configuration for optional Layer 3 LLM Judge (never serialized into reports)."""

    provider: LlmProvider = LlmProvider.OPENAI_COMPAT
    model: str = "gpt-4o-mini"
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 20.0
    temperature: float = 0.0
    max_tokens: int = 256
    cost_per_1k_input_tokens: float = 0.0
    cost_per_1k_output_tokens: float = 0.0
    max_retries: int = 0
    retry_backoff_s: float = 1.0

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {self.timeout_s}.")
        if not math.isfinite(self.temperature) or not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {self.temperature}.")
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 32
        ):
            raise ValueError(f"max_tokens must be an int >= 32, got {self.max_tokens}.")
        if not math.isfinite(self.cost_per_1k_input_tokens) or self.cost_per_1k_input_tokens < 0.0:
            raise ValueError("cost_per_1k_input_tokens must be finite and >= 0.")
        if (
            not math.isfinite(self.cost_per_1k_output_tokens)
            or self.cost_per_1k_output_tokens < 0.0
        ):
            raise ValueError("cost_per_1k_output_tokens must be finite and >= 0.")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValueError(f"max_retries must be a non-negative int, got {self.max_retries}.")
        if not math.isfinite(self.retry_backoff_s) or self.retry_backoff_s <= 0.0:
            raise ValueError(f"retry_backoff_s must be finite and > 0, got {self.retry_backoff_s}.")


@dataclass(frozen=True, slots=True)
class LlmJudgeDecision:
    """Structured verdict returned by a Layer 3 LLM Judge call."""

    verdict: Verdict
    confidence: float
    rationale: str
    model: str
    estimated_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class LlmJudgeProtocol(Protocol):
    """Protocol implemented by HTTP or mock Layer 3 LLM Judges."""

    def judge(
        self,
        claim_text: str,
        evidence_texts: Sequence[str],
        *,
        context_prefix: str | None = None,
        numeric_note: str | None = None,
        nli_probs: NliProbabilities | None = None,
    ) -> LlmJudgeDecision:
        """Judge a single gray-zone claim against retrieved evidence."""
        ...


def redact_pii_text(text: str) -> str:
    """Deterministically redact common PII patterns before optional external escalation."""
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    masked = _IBAN_RE.sub("[REDACTED_IBAN]", masked)
    masked = _CARD_OR_ID_RE.sub("[REDACTED_ID]", masked)
    masked = _PHONE_RE.sub("[REDACTED_PHONE]", masked)
    return masked


def parse_judge_response(
    raw_text: str,
    *,
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
) -> LlmJudgeDecision:
    """Parse and validate a structured JSON verdict returned by an LLM Judge."""
    cleaned = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("LLM Judge returned malformed JSON output.") from exc

    if not isinstance(payload, Mapping):
        raise ValueError("LLM Judge JSON response must be an object.")

    raw_verdict = payload.get("verdict")
    if not isinstance(raw_verdict, str):
        raise ValueError("LLM Judge response is missing string field 'verdict'.")
    try:
        verdict = Verdict(raw_verdict.strip().upper())
    except ValueError as exc:
        raise ValueError(f"Invalid LLM Judge verdict: '{raw_verdict}'.") from exc

    raw_conf = payload.get("confidence")
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        raise ValueError("LLM Judge response is missing numeric field 'confidence'.")
    confidence = float(raw_conf)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError(f"LLM Judge confidence must be finite in [0.0, 1.0], got {confidence}.")

    raw_rationale = payload.get("rationale")
    if not isinstance(raw_rationale, str) or not raw_rationale.strip():
        raise ValueError("LLM Judge response is missing non-empty string field 'rationale'.")

    return LlmJudgeDecision(
        verdict=verdict,
        confidence=confidence,
        rationale=raw_rationale.strip(),
        model=model,
        estimated_cost_usd=max(0.0, estimated_cost_usd),
        input_tokens=max(0, input_tokens),
        output_tokens=max(0, output_tokens),
    )


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _build_user_prompt(
    claim_text: str,
    evidence_texts: Sequence[str],
    *,
    context_prefix: str | None = None,
    numeric_note: str | None = None,
    nli_probs: NliProbabilities | None = None,
) -> str:
    parts: list[str] = []
    if context_prefix and context_prefix.strip():
        parts.append(f"Context (previous sentence): {context_prefix.strip()}")
    parts.append(f"Claim: {claim_text.strip()}")
    parts.append("Evidence excerpts:")
    for idx, ev in enumerate(evidence_texts, start=1):
        parts.append(f"[{idx}] {ev.strip()}")
    if numeric_note:
        parts.append(f"Layer 1 numeric signal: {numeric_note}")
    if nli_probs is not None:
        parts.append(
            f"Layer 2 NLI probabilities: entailment={nli_probs.entailment:.3f}, "
            f"neutral={nli_probs.neutral:.3f}, contradiction={nli_probs.contradiction:.3f}"
        )
    parts.append("Return ONLY the JSON verdict object.")
    return "\n".join(parts)


class HttpLlmJudge:
    """Minimal ``httpx`` adapter for OpenAI-compatible, Gemini, and Ollama LLM judges."""

    def __init__(
        self,
        config: LlmJudgeConfig,
        *,
        redact_pii: bool = False,
        client: httpx.Client | None = None,
    ) -> None:
        self._config = config
        self._redact_pii = redact_pii
        self._base_url = (
            config.base_url.rstrip("/")
            if config.base_url
            else _DEFAULT_BASE_URLS[config.provider.value]
        )

        api_key = config.api_key
        if api_key is None:
            if config.provider is LlmProvider.OPENAI_COMPAT:
                api_key = os.environ.get("OPENAI_API_KEY")
            elif config.provider is LlmProvider.GEMINI:
                api_key = os.environ.get("GEMINI_API_KEY")

        if config.provider is LlmProvider.GEMINI and not api_key:
            raise ValueError("Gemini LLM Judge requires api_key or GEMINI_API_KEY env var.")
        if (
            config.provider is LlmProvider.OPENAI_COMPAT
            and not api_key
            and not _is_loopback_url(self._base_url)
        ):
            raise ValueError(
                "OpenAI-compatible LLM Judge requires api_key or OPENAI_API_KEY "
                "for non-loopback endpoints."
            )

        self._api_key = api_key
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=config.timeout_s)

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1000.0) * self._config.cost_per_1k_input_tokens + (
            output_tokens / 1000.0
        ) * self._config.cost_per_1k_output_tokens

    def _build_request(self, user_prompt: str) -> tuple[str, dict[str, str], dict[str, object]]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._config.provider is LlmProvider.OPENAI_COMPAT:
            url = f"{self._base_url}/chat/completions"
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            body: dict[str, object] = {
                "model": self._config.model,
                "temperature": self._config.temperature,
                "max_tokens": self._config.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            }
            return url, headers, body

        if self._config.provider is LlmProvider.GEMINI:
            gemini_model = self._config.model.removeprefix("models/")
            url = f"{self._base_url}/models/{gemini_model}:generateContent"
            if self._api_key:
                headers["x-goog-api-key"] = self._api_key
            gen_cfg: dict[str, object] = {
                "temperature": self._config.temperature,
                "maxOutputTokens": self._config.max_tokens,
                "responseMimeType": "application/json",
            }
            if "2.5" in gemini_model:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            body = {
                "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": gen_cfg,
            }
            return url, headers, body

        url = f"{self._base_url}/api/chat"
        body = {
            "model": self._config.model,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self._config.temperature,
                "num_predict": self._config.max_tokens,
            },
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        return url, headers, body

    def _extract_content_and_usage(self, payload: Mapping[str, object]) -> tuple[str, int, int]:
        if self._config.provider is LlmProvider.OPENAI_COMPAT:
            choices = payload.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
                raise ValueError("Unexpected OpenAI-compatible response: missing choices.")
            message = choices[0].get("message")
            if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
                raise ValueError("Unexpected OpenAI-compatible response: missing message content.")
            usage = payload.get("usage")
            in_tok = 0
            out_tok = 0
            if isinstance(usage, Mapping):
                raw_in = usage.get("prompt_tokens")
                raw_out = usage.get("completion_tokens")
                in_tok = raw_in if isinstance(raw_in, int) and not isinstance(raw_in, bool) else 0
                out_tok = (
                    raw_out if isinstance(raw_out, int) and not isinstance(raw_out, bool) else 0
                )
            return message["content"], in_tok, out_tok

        if self._config.provider is LlmProvider.GEMINI:
            candidates = payload.get("candidates")
            if (
                not isinstance(candidates, list)
                or not candidates
                or not isinstance(candidates[0], Mapping)
            ):
                raise ValueError("Unexpected Gemini response: missing candidates.")
            content = candidates[0].get("content")
            if not isinstance(content, Mapping):
                raise ValueError("Unexpected Gemini response: missing content.")
            parts = content.get("parts")
            if not isinstance(parts, list) or not parts or not isinstance(parts[0], Mapping):
                raise ValueError("Unexpected Gemini response: missing parts.")
            text = parts[0].get("text")
            if not isinstance(text, str):
                raise ValueError("Unexpected Gemini response: missing text part.")
            usage = payload.get("usageMetadata")
            in_tok = 0
            out_tok = 0
            if isinstance(usage, Mapping):
                raw_in = usage.get("promptTokenCount")
                raw_out = usage.get("candidatesTokenCount")
                in_tok = raw_in if isinstance(raw_in, int) and not isinstance(raw_in, bool) else 0
                out_tok = (
                    raw_out if isinstance(raw_out, int) and not isinstance(raw_out, bool) else 0
                )
            return text, in_tok, out_tok

        message = payload.get("message")
        if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
            raise ValueError("Unexpected Ollama response: missing message content.")
        raw_in = payload.get("prompt_eval_count")
        raw_out = payload.get("eval_count")
        in_tok = raw_in if isinstance(raw_in, int) and not isinstance(raw_in, bool) else 0
        out_tok = raw_out if isinstance(raw_out, int) and not isinstance(raw_out, bool) else 0
        return message["content"], in_tok, out_tok

    def judge(
        self,
        claim_text: str,
        evidence_texts: Sequence[str],
        *,
        context_prefix: str | None = None,
        numeric_note: str | None = None,
        nli_probs: NliProbabilities | None = None,
    ) -> LlmJudgeDecision:
        """Send a single gray-zone claim to the configured LLM backend and validate output."""
        if self._redact_pii:
            claim_text = redact_pii_text(claim_text)
            evidence_texts = [redact_pii_text(ev) for ev in evidence_texts]
            if context_prefix is not None:
                context_prefix = redact_pii_text(context_prefix)
            # Recompute Layer 1 note from redacted text so split/raw PII digits never leak.
            if numeric_note is not None:
                numeric_note = check_numeric_consistency(claim_text, evidence_texts).note

        user_prompt = _build_user_prompt(
            claim_text,
            evidence_texts,
            context_prefix=context_prefix,
            numeric_note=numeric_note,
            nli_probs=nli_probs,
        )
        url, headers, body = self._build_request(user_prompt)

        response: httpx.Response | None = None
        for attempt in range(self._config.max_retries + 1):
            try:
                response = self._client.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=self._config.timeout_s,
                )
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                if attempt < self._config.max_retries:
                    delay = min(
                        _MAX_RETRY_DELAY_S,
                        self._config.retry_backoff_s * (2**attempt),
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"LLM Judge request failed for provider '{self._config.provider.value}' "
                    f"({type(exc).__name__})."
                ) from None
            except httpx.HTTPError as exc:
                raise RuntimeError(
                    f"LLM Judge request failed for provider '{self._config.provider.value}' "
                    f"({type(exc).__name__})."
                ) from None

            if (
                response.status_code in _RETRYABLE_STATUS_CODES
                and attempt < self._config.max_retries
            ):
                retry_after_raw = response.headers.get("retry-after")
                delay = self._config.retry_backoff_s * (2**attempt)
                if retry_after_raw is not None:
                    try:
                        parsed_delay = float(retry_after_raw.strip())
                    except ValueError:
                        parsed_delay = -1.0
                    if math.isfinite(parsed_delay) and parsed_delay > 0.0:
                        delay = parsed_delay
                time.sleep(min(_MAX_RETRY_DELAY_S, delay))
                continue
            break

        assert response is not None
        if response.status_code >= 400:
            raise RuntimeError(
                f"LLM Judge request returned HTTP {response.status_code} "
                f"for provider '{self._config.provider.value}'."
            )

        try:
            payload = response.json()
        except json.JSONDecodeError:
            raise ValueError("LLM Judge backend returned non-JSON HTTP response.") from None
        if not isinstance(payload, Mapping):
            raise ValueError("LLM Judge backend returned unexpected JSON payload type.")

        raw_content, in_tok, out_tok = self._extract_content_and_usage(payload)
        return parse_judge_response(
            raw_content,
            model=self._config.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=self._estimate_cost(in_tok, out_tok),
        )

    def close(self) -> None:
        """Close the HTTP client if created by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> HttpLlmJudge:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
