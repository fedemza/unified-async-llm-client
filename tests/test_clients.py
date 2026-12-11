"""Focused checks for validation, provider selection and error handling."""

import asyncio

import pytest
from pydantic import ValidationError

import clients
from clients import (
    AnthropicClient,
    AsyncLLMManager,
    LLMConfigError,
    LLMError,
    OpenAIClient,
)
from schemas import ChatMessage, ModelConfig

MESSAGES = [ChatMessage(role="user", content="Hola")]


@pytest.fixture(autouse=True)
def clean_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clients, "load_dotenv", lambda: False)
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_MAX_TOKENS", "1024")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)


def test_temperature_range() -> None:
    assert ModelConfig(temperature=0.0).temperature == 0.0
    assert ModelConfig(temperature=2.0).temperature == 2.0
    with pytest.raises(ValidationError):
        ModelConfig(temperature=2.1)


def test_chat_message_rejects_unknown_role() -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role="tool", content="Hola")


def test_manager_selects_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    openai_manager = AsyncLLMManager(provider="openai", model="gpt-test")
    anthropic_manager = AsyncLLMManager(
        provider="anthropic", model="claude-test"
    )

    assert isinstance(openai_manager.client, OpenAIClient)
    assert isinstance(anthropic_manager.client, AnthropicClient)


def test_manager_rejects_unknown_provider() -> None:
    with pytest.raises(LLMConfigError):
        AsyncLLMManager(provider="gemini")


def test_anthropic_maps_system_message_and_temperature() -> None:
    client = AnthropicClient(
        api_key="test-key",
        model="claude-test",
        params=ModelConfig(temperature=1.7),
    )
    request = client._request(
        [
            ChatMessage(role="system", content="Sé breve."),
            ChatMessage(role="user", content="Hola"),
        ]
    )

    assert request["system"] == "Sé breve."
    assert request["messages"] == [{"role": "user", "content": "Hola"}]
    assert request["temperature"] == 1.0


def test_manager_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        AsyncLLMManager(provider="openai")


@pytest.mark.parametrize("temperature", ["not-a-number", "3"])
def test_manager_rejects_invalid_temperature(
    monkeypatch: pytest.MonkeyPatch, temperature: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_TEMPERATURE", temperature)
    with pytest.raises(LLMConfigError, match="LLM_TEMPERATURE"):
        AsyncLLMManager(provider="openai")


def test_generate_returns_structured_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OpenAIClient(api_key="test-key", model="gpt-test")

    async def fail(messages: list[ChatMessage]) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(client, "_generate", fail)
    response = asyncio.run(client.generate(MESSAGES))

    assert not response.ok
    assert response.content == ""
    assert "boom" in (response.error or "")
    assert response.retryable is False


def test_retry_stops_after_max_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRateLimit(Exception):
        status_code = 429

    monkeypatch.setattr(clients, "_RATE_LIMIT_ERRORS", (FakeRateLimit,))
    monkeypatch.setattr(clients, "_RETRYABLE_ERRORS", (FakeRateLimit,))
    monkeypatch.setattr(clients, "RETRY_BASE_DELAY", 0)
    monkeypatch.setattr(clients, "MAX_ATTEMPTS", 3)
    calls = 0

    async def operation() -> None:
        nonlocal calls
        calls += 1
        raise FakeRateLimit()

    with pytest.raises(LLMError) as error:
        asyncio.run(clients._with_retry(operation, "openai"))

    assert calls == 3
    assert error.value.retryable is True
    assert error.value.status_code == 429


def test_stream_retries_before_the_first_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRateLimit(Exception):
        status_code = 429

    monkeypatch.setattr(clients, "_RATE_LIMIT_ERRORS", (FakeRateLimit,))
    monkeypatch.setattr(clients, "_RETRYABLE_ERRORS", (FakeRateLimit,))
    monkeypatch.setattr(clients, "RETRY_BASE_DELAY", 0)
    monkeypatch.setattr(clients, "MAX_ATTEMPTS", 3)
    calls = 0

    async def flaky_stream():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise FakeRateLimit()
        yield "hola"

    async def consume() -> list[str]:
        return [
            chunk
            async for chunk in clients._stream_with_retry(
                flaky_stream, "openai"
            )
        ]

    assert asyncio.run(consume()) == ["hola"]
    assert calls == 3


def test_stream_does_not_retry_after_partial_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRateLimit(Exception):
        status_code = 429

    monkeypatch.setattr(clients, "_RATE_LIMIT_ERRORS", (FakeRateLimit,))
    monkeypatch.setattr(clients, "_RETRYABLE_ERRORS", (FakeRateLimit,))
    monkeypatch.setattr(clients, "RETRY_BASE_DELAY", 0)
    monkeypatch.setattr(clients, "MAX_ATTEMPTS", 3)
    calls = 0

    async def broken_stream():
        nonlocal calls
        calls += 1
        yield "parcial"
        raise FakeRateLimit()

    async def consume() -> list[str]:
        return [
            chunk
            async for chunk in clients._stream_with_retry(
                broken_stream, "openai"
            )
        ]

    with pytest.raises(LLMError) as error:
        asyncio.run(consume())

    assert calls == 1
    assert error.value.retryable is True
