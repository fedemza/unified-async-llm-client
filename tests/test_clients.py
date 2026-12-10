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
from schemas import ChatMessage, ModelParams

MESSAGES = [ChatMessage(role="user", content="Hola")]


def test_temperature_range() -> None:
    assert ModelParams(temperature=0.0).temperature == 0.0
    assert ModelParams(temperature=2.0).temperature == 2.0
    with pytest.raises(ValidationError):
        ModelParams(temperature=2.1)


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


def test_manager_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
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
