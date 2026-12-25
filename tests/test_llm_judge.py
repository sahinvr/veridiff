"""Offline tests for optional Layer 3 LLM Judge adapter using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from veridiff import (
    HttpLlmJudge,
    LlmJudgeConfig,
    LlmProvider,
    NliProbabilities,
    Verdict,
    parse_judge_response,
    redact_pii_text,
)


def test_redact_pii_text_masks_sensitive_patterns() -> None:
    raw = (
        "Email alice@example.com, phone +90 555 123 45 67, "
        "IBAN TR330006100519786457841326, card 4111-1111-1111-1111, ID 12345678901."
    )
    redacted = redact_pii_text(raw)
    assert "alice@example.com" not in redacted
    assert "555 123 45 67" not in redacted
    assert "TR330006100519786457841326" not in redacted
    assert "4111-1111-1111-1111" not in redacted
    assert "12345678901" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_IBAN]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_ID]" in redacted


def test_parse_judge_response_fenced_and_errors() -> None:
    fenced = (
        '```json\n{"verdict": "contradicted", "confidence": 0.91, "rationale": "30 != 14."}\n```'
    )
    decision = parse_judge_response(fenced, model="test-model", input_tokens=100, output_tokens=20)
    assert decision.verdict is Verdict.CONTRADICTED
    assert decision.confidence == pytest.approx(0.91)
    assert decision.rationale == "30 != 14."
    assert decision.input_tokens == 100
    assert decision.output_tokens == 20

    with pytest.raises(ValueError, match="malformed JSON"):
        parse_judge_response("not json", model="m")
    with pytest.raises(ValueError, match="must be an object"):
        parse_judge_response("[]", model="m")
    with pytest.raises(ValueError, match="Invalid LLM Judge verdict"):
        parse_judge_response('{"verdict": "MAYBE", "confidence": 0.5, "rationale": "x"}', model="m")
    with pytest.raises(ValueError, match="confidence"):
        parse_judge_response(
            '{"verdict": "SUPPORTED", "confidence": 1.5, "rationale": "x"}', model="m"
        )
    with pytest.raises(ValueError, match="confidence"):
        parse_judge_response(
            '{"verdict": "SUPPORTED", "confidence": true, "rationale": "x"}', model="m"
        )
    with pytest.raises(ValueError, match="rationale"):
        parse_judge_response(
            '{"verdict": "SUPPORTED", "confidence": 0.8, "rationale": "  "}', model="m"
        )


def test_openai_compat_request_cost_and_pii_redaction() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "CONTRADICTED",
                                    "confidence": 0.94,
                                    "rationale": "Source says 14 days, claim says 30 days.",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 100},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = LlmJudgeConfig(
        provider=LlmProvider.OPENAI_COMPAT,
        model="gpt-4o-mini",
        api_key="sk-secret-test-key",
        cost_per_1k_input_tokens=0.001,
        cost_per_1k_output_tokens=0.002,
    )
    judge = HttpLlmJudge(cfg, redact_pii=True, client=client)
    decision = judge.judge(
        "Contact alice@example.com for refunds within 30 days.",
        ["Policy allows refunds within 14 days."],
        context_prefix="User phone +90 555 111 22 33.",
        numeric_note="Conflicting values: 30 days vs 14 days",
        nli_probs=NliProbabilities(entailment=0.4, neutral=0.2, contradiction=0.4),
    )

    assert decision.verdict is Verdict.CONTRADICTED
    assert decision.estimated_cost_usd == pytest.approx(0.0007)
    assert len(captured) == 1
    req = captured[0]
    assert req.headers["authorization"] == "Bearer sk-secret-test-key"
    body_text = req.content.decode("utf-8")
    assert "alice@example.com" not in body_text
    assert "555 111 22 33" not in body_text
    assert "[REDACTED_EMAIL]" in body_text
    client.close()


def test_gemini_uses_header_not_url_query_param() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"verdict": "SUPPORTED", "confidence": 0.88, '
                                        '"rationale": "Matches source."}'
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 40},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = LlmJudgeConfig(
        provider=LlmProvider.GEMINI,
        model="gemini-2.5-flash",
        api_key="AIza-super-secret",
    )
    judge = HttpLlmJudge(cfg, client=client)
    decision = judge.judge("Returns take 14 days.", ["Returns are valid for 14 days."])
    assert decision.verdict is Verdict.SUPPORTED
    assert decision.input_tokens == 200
    assert decision.output_tokens == 40
    req = captured[0]
    assert "AIza-super-secret" not in str(req.url)
    assert req.headers["x-goog-api-key"] == "AIza-super-secret"
    client.close()


def test_ollama_loopback_and_http_error_secret_redaction() -> None:
    def ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": (
                        '```json\n{"verdict": "UNSUPPORTED", "confidence": 0.62, '
                        '"rationale": "Not mentioned."}\n```'
                    )
                },
                "prompt_eval_count": 80,
                "eval_count": 15,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    cfg = LlmJudgeConfig(provider=LlmProvider.OLLAMA, model="llama3.2")
    decision = HttpLlmJudge(cfg, client=client).judge("Claim", ["Unrelated text."])
    assert decision.verdict is Verdict.UNSUPPORTED
    assert decision.estimated_cost_usd == 0.0
    client.close()

    secret = "sk-never-leak-this-key"

    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"upstream failed with {secret}")

    err_client = httpx.Client(transport=httpx.MockTransport(err_handler))
    err_judge = HttpLlmJudge(
        LlmJudgeConfig(provider=LlmProvider.OPENAI_COMPAT, model="gpt-4o-mini", api_key=secret),
        client=err_client,
    )
    with pytest.raises(RuntimeError, match="HTTP 500") as exc_info:
        err_judge.judge("Claim", ["Source"])
    assert secret not in str(exc_info.value)
    err_client.close()


def test_llm_config_and_missing_api_key_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        HttpLlmJudge(LlmJudgeConfig(provider=LlmProvider.OPENAI_COMPAT, model="gpt-4o-mini"))
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        HttpLlmJudge(LlmJudgeConfig(provider=LlmProvider.GEMINI, model="gemini-2.5-flash"))

    # Loopback OpenAI-compatible endpoints (e.g. vLLM/LM Studio) work without an API key.
    local = HttpLlmJudge(
        LlmJudgeConfig(
            provider=LlmProvider.OPENAI_COMPAT,
            model="local-model",
            base_url="http://127.0.0.1:8080/v1",
        )
    )
    local.close()

    with pytest.raises(ValueError, match="timeout_s"):
        LlmJudgeConfig(timeout_s=0.0)
    with pytest.raises(ValueError, match="max_tokens"):
        LlmJudgeConfig(max_tokens=8)
    with pytest.raises(ValueError, match="temperature"):
        LlmJudgeConfig(temperature=2.5)


def test_redact_pii_blocks_leak_via_numeric_note_and_repr_hides_key() -> None:
    secret = "sk-top-secret-repr-check"
    cfg = LlmJudgeConfig(
        provider=LlmProvider.OPENAI_COMPAT,
        model="gpt-4o-mini",
        api_key=secret,
    )
    assert secret not in repr(cfg)

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"verdict": "CONTRADICTED", "confidence": 0.9, '
                                '"rationale": "30 != 14."}'
                            )
                        }
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with HttpLlmJudge(cfg, redact_pii=True, client=client) as judge:
        judge.judge(
            "Refund 30 days for tr33 0006 1005 1978 6457 8413 26, ID 12345678901, "
            "card 4111-2222-3333-4444, phone +90 555 999 88 77.",
            ["Policy allows 14-day refunds for alice@example.com."],
            numeric_note="Missing: 0006, 1005, 1978, 6457, 8413, 26, 12345678901, 4111, -2222",
        )
    client.close()

    body = captured[0].content.decode("utf-8")
    for leaked in (
        "0006",
        "1005",
        "1978",
        "6457",
        "8413",
        "12345678901",
        "4111",
        "2222",
        "3333",
        "4444",
        "999 88 77",
        "alice@example.com",
    ):
        assert leaked not in body
    assert "[REDACTED_IBAN]" in body
    assert "[REDACTED_PHONE]" in body
    assert "[REDACTED_EMAIL]" in body
    assert "[REDACTED_ID]" in body
    # Non-PII numeric conflict signal is preserved.
    assert "30 days vs 14-day" in body


def test_http_errors_non_json_and_gemini_models_prefix() -> None:
    def boom(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    boom_client = httpx.Client(transport=httpx.MockTransport(boom))
    cfg = LlmJudgeConfig(provider=LlmProvider.GEMINI, model="models/gemini-2.5-flash", api_key="k1")
    with pytest.raises(RuntimeError, match="ConnectError"):
        HttpLlmJudge(cfg, client=boom_client).judge("c", ["e"])
    boom_client.close()

    seen_urls: list[str] = []

    def non_json(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, text="<html>oops</html>")

    nj_client = httpx.Client(transport=httpx.MockTransport(non_json))
    with pytest.raises(ValueError, match="non-JSON") as exc_info:
        HttpLlmJudge(cfg, client=nj_client).judge("c", ["e"])
    assert exc_info.value.__cause__ is None
    assert "/models/models/" not in seen_urls[0]
    assert "/models/gemini-2.5-flash:generateContent" in seen_urls[0]
    nj_client.close()


def test_gemini_thinking_budget_and_retry_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("veridiff.layers.llm_judge.time.sleep", sleeps.append)

    calls: list[dict[str, object]] = []

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, text="rate limited")
        if len(calls) == 2:
            return httpx.Response(503, text="temporarily unavailable")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"verdict": "CONTRADICTED", "confidence": 0.95, '
                                        '"rationale": "Mismatch."}'
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20},
            },
        )

    cfg = LlmJudgeConfig(
        provider=LlmProvider.GEMINI,
        model="gemini-2.5-flash",
        api_key="AIza-test",
        max_retries=3,
        retry_backoff_s=0.5,
    )
    client = httpx.Client(transport=httpx.MockTransport(flaky_handler))
    dec = HttpLlmJudge(cfg, client=client).judge("30 days", ["14 days"])
    client.close()

    assert dec.verdict is Verdict.CONTRADICTED
    assert len(calls) == 3
    assert sleeps == [2.0, 1.0]
    gen_cfg = calls[0]["generationConfig"]
    assert isinstance(gen_cfg, dict)
    assert gen_cfg["thinkingConfig"] == {"thinkingBudget": 0}

    with pytest.raises(ValueError, match="max_retries"):
        LlmJudgeConfig(max_retries=-1)
    with pytest.raises(ValueError, match="retry_backoff_s"):
        LlmJudgeConfig(retry_backoff_s=0.0)


def test_gemini_non_25_omits_thinking_config_and_retry_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("veridiff.layers.llm_judge.time.sleep", sleeps.append)

    payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content.decode("utf-8")))
        if len(payloads) == 1:
            return httpx.Response(429, headers={"Retry-After": "999"}, text="rate limited")
        if len(payloads) == 2:
            return httpx.Response(504, text="gateway timeout")
        if len(payloads) == 3:
            raise httpx.TimeoutException("read timeout")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"verdict": "SUPPORTED", "confidence": 0.9, '
                                        '"rationale": "Matches."}'
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 10},
            },
        )

    cfg = LlmJudgeConfig(
        provider=LlmProvider.GEMINI,
        model="gemini-2.0-flash",
        api_key="AIza-test",
        max_retries=3,
        retry_backoff_s=0.5,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    dec = HttpLlmJudge(cfg, client=client).judge("14 days", ["14 days"])
    client.close()

    assert dec.verdict is Verdict.SUPPORTED
    assert len(payloads) == 4
    # Retry-After: 999 capped at _MAX_RETRY_DELAY_S (60.0), then exponential backoff 1.0, 2.0.
    assert sleeps == [60.0, 1.0, 2.0]
    gen_cfg = payloads[0]["generationConfig"]
    assert isinstance(gen_cfg, dict)
    assert "thinkingConfig" not in gen_cfg

    # Non-retryable HTTP 400 and 500 fail immediately with zero sleeps.
    for status in (400, 500):
        sleeps.clear()
        attempts = 0

        def fail_fast(_request: httpx.Request, status_code: int = status) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(status_code, text="bad request")

        ff_client = httpx.Client(transport=httpx.MockTransport(fail_fast))
        with pytest.raises(RuntimeError, match=f"HTTP {status}"):
            HttpLlmJudge(cfg, client=ff_client).judge("c", ["s"])
        ff_client.close()
        assert attempts == 1
        assert sleeps == []

    with pytest.raises(ValueError, match="max_retries"):
        LlmJudgeConfig(max_retries=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_retries"):
        LlmJudgeConfig(max_retries=True)
