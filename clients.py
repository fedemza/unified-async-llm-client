"""Unified async client for OpenAI and Anthropic.

Both providers are exposed through the same interface: `await generate()` for a
complete response and `async for` over `stream()` for incremental tokens.
"""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import aclosing
from typing import Literal, TypeVar, cast

import anthropic
import openai
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import ValidationError

from schemas import ChatMessage, ModelConfig, ModelResponse, Usage

Provider = Literal["openai", "anthropic"]

MAX_ATTEMPTS = 3
RETRY_BASE_DELAY = 0.8
REQUEST_TIMEOUT = 60.0

DEFAULT_MODELS: dict[Provider, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
}
API_KEY_ENV: dict[Provider, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

_RATE_LIMIT_ERRORS = (openai.RateLimitError, anthropic.RateLimitError)
_CONNECTION_ERRORS = (openai.APIConnectionError, anthropic.APIConnectionError)
_AUTH_ERRORS = (openai.AuthenticationError, anthropic.AuthenticationError)
_STATUS_ERRORS = (openai.APIStatusError, anthropic.APIStatusError)
_RETRYABLE_ERRORS = _RATE_LIMIT_ERRORS + _CONNECTION_ERRORS

_T = TypeVar("_T")


class LLMError(Exception):
    """Provider error normalized into a single exception type."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable
        self.status_code = status_code


class LLMConfigError(ValueError):
    """Invalid or missing client configuration."""


def _to_llm_error(exc: Exception, provider: Provider) -> LLMError:
    status = getattr(exc, "status_code", None)

    if isinstance(exc, _RATE_LIMIT_ERRORS):
        return LLMError(
            f"{provider}: rate limit reached, try again later",
            provider=provider,
            retryable=True,
            status_code=429,
        )
    if isinstance(exc, _CONNECTION_ERRORS):
        return LLMError(
            f"{provider}: could not reach the API (network error or timeout)",
            provider=provider,
            retryable=True,
            status_code=status,
        )
    if isinstance(exc, _AUTH_ERRORS):
        return LLMError(
            f"{provider}: authentication failed, check the API key",
            provider=provider,
            retryable=False,
            status_code=status,
        )
    if isinstance(exc, _STATUS_ERRORS):
        detail = getattr(exc, "message", None) or str(exc)
        return LLMError(
            f"{provider}: API error {status}: {detail}",
            provider=provider,
            retryable=bool(status and status >= 500),
            status_code=status,
        )

    return LLMError(
        f"{provider}: unexpected error: {exc}",
        provider=provider,
        retryable=False,
    )


async def _with_retry(
    operation: Callable[[], Awaitable[_T]], provider: Provider
) -> _T:
    """Run one request, retrying rate limits, network errors and 5xx responses."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return await operation()
        except _RETRYABLE_ERRORS as exc:
            error = _to_llm_error(exc, provider)
            cause = exc
        except _STATUS_ERRORS as exc:
            error = _to_llm_error(exc, provider)
            cause = exc
        except LLMError:
            raise
        except Exception as exc:
            raise _to_llm_error(exc, provider) from exc

        if not error.retryable or attempt == MAX_ATTEMPTS:
            raise error from cause

        await asyncio.sleep(RETRY_BASE_DELAY * 2 ** (attempt - 1))

    raise error  # pragma: no cover - loop always returns or raises


async def _stream_with_retry(
    make_stream: Callable[[], AsyncIterator[str]], provider: Provider
) -> AsyncIterator[str]:
    """Yield provider chunks and retry only before the first token is sent."""
    started = False

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            async with aclosing(make_stream()) as stream:
                async for chunk in stream:
                    started = True
                    yield chunk
            return
        except _RETRYABLE_ERRORS as exc:
            error = _to_llm_error(exc, provider)
            cause = exc
        except _STATUS_ERRORS as exc:
            error = _to_llm_error(exc, provider)
            cause = exc
        except LLMError:
            raise
        except Exception as exc:
            raise _to_llm_error(exc, provider) from exc

        # Replaying after partial output would duplicate text, so only retry
        # while nothing has been yielded yet.
        if started or not error.retryable or attempt == MAX_ATTEMPTS:
            raise error from cause

        await asyncio.sleep(RETRY_BASE_DELAY * 2 ** (attempt - 1))


class BaseLLMClient(ABC):
    """Common async interface implemented by every provider."""

    provider: Provider

    def __init__(
        self, model: str, params: ModelConfig | None = None
    ) -> None:
        self.model = model
        self.params = params or ModelConfig()

    @abstractmethod
    async def _generate(self, messages: list[ChatMessage]) -> ModelResponse:
        """Call the provider and return a normalized response."""
        raise NotImplementedError

    @abstractmethod
    def _stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Return a raw provider token stream."""
        raise NotImplementedError

    async def generate(self, messages: Sequence[ChatMessage]) -> ModelResponse:
        """Return a complete response. Provider failures become ModelResponse errors."""
        try:
            return await _with_retry(
                lambda: self._generate(list(messages)), self.provider
            )
        except LLMError as exc:
            return ModelResponse(
                provider=self.provider,
                model=self.model,
                error=str(exc),
                retryable=exc.retryable,
            )

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        """Yield text tokens as they arrive.

        Raises:
            LLMError: when the provider fails after retries are exhausted.
        """
        async for chunk in _stream_with_retry(
            lambda: self._stream(list(messages)), self.provider
        ):
            yield chunk


class OpenAIClient(BaseLLMClient):
    provider: Provider = "openai"

    def __init__(
        self, api_key: str, model: str = DEFAULT_MODELS["openai"],
        params: ModelConfig | None = None,
    ) -> None:
        super().__init__(model, params)
        # Retries are handled here, so the SDK must not retry on its own.
        self._client = AsyncOpenAI(
            api_key=api_key, max_retries=0, timeout=REQUEST_TIMEOUT
        )

    def _request(self, messages: list[ChatMessage]) -> dict:
        request = {
            "model": self.model,
            "messages": [message.model_dump() for message in messages],
            "temperature": self.params.temperature,
            "max_tokens": self.params.max_tokens,
        }
        if self.params.top_p is not None:
            request["top_p"] = self.params.top_p
        return request

    async def _generate(self, messages: list[ChatMessage]) -> ModelResponse:
        response = await self._client.chat.completions.create(
            **self._request(messages)
        )
        usage = response.usage
        return ModelResponse(
            provider=self.provider,
            model=response.model,
            content=response.choices[0].message.content or "",
            usage=Usage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            ) if usage else None,
        )

    async def _stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            **self._request(messages), stream=True
        )
        try:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        finally:
            await stream.close()


class AnthropicClient(BaseLLMClient):
    provider: Provider = "anthropic"

    def __init__(
        self, api_key: str, model: str = DEFAULT_MODELS["anthropic"],
        params: ModelConfig | None = None,
    ) -> None:
        super().__init__(model, params)
        self._client = AsyncAnthropic(
            api_key=api_key, max_retries=0, timeout=REQUEST_TIMEOUT
        )

    def _request(self, messages: list[ChatMessage]) -> dict:
        system = "\n\n".join(
            message.content for message in messages if message.role == "system"
        )
        conversation = [
            message.model_dump()
            for message in messages
            if message.role != "system"
        ]
        request = {
            "model": self.model,
            "messages": conversation,
            "max_tokens": self.params.max_tokens,
            # Anthropic supports temperature 0-1, while ModelConfig allows 0-2.
            "temperature": min(self.params.temperature, 1.0),
        }
        if system:
            request["system"] = system
        if self.params.top_p is not None:
            request["top_p"] = self.params.top_p
        return request

    async def _generate(self, messages: list[ChatMessage]) -> ModelResponse:
        message = await self._client.messages.create(**self._request(messages))
        usage = message.usage
        return ModelResponse(
            provider=self.provider,
            model=message.model,
            content="".join(
                block.text for block in message.content if block.type == "text"
            ),
            usage=Usage(
                prompt_tokens=usage.input_tokens,
                completion_tokens=usage.output_tokens,
                total_tokens=usage.input_tokens + usage.output_tokens,
            ),
        )

    async def _stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        async with self._client.messages.stream(
            **self._request(messages)
        ) as stream:
            async for text in stream.text_stream:
                yield text


class AsyncLLMManager:
    """Build the configured provider and expose the unified async interface."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        params: ModelConfig | None = None,
    ) -> None:
        load_dotenv()
        selected = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()
        if selected not in DEFAULT_MODELS:
            raise LLMConfigError(
                f"LLM_PROVIDER must be 'openai' or 'anthropic', got '{selected}'"
            )
        self.provider = cast(Provider, selected)

        if params is None:
            try:
                params = ModelConfig(
                    temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
                    max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1024")),
                )
            except ValueError as exc:
                detail = (
                    exc.errors()[0]["msg"]
                    if isinstance(exc, ValidationError)
                    else str(exc)
                )
                raise LLMConfigError(
                    "Invalid LLM_TEMPERATURE (0-2) or LLM_MAX_TOKENS (>=1): "
                    f"{detail}"
                ) from exc

        model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS[self.provider]
        key_env = API_KEY_ENV[self.provider]
        api_key = os.getenv(key_env, "").strip()
        if not api_key:
            raise LLMConfigError(
                f"Missing {key_env}. Copy .env.example to .env and set it."
            )

        client_class = (
            OpenAIClient if self.provider == "openai" else AnthropicClient
        )
        self.client: BaseLLMClient = client_class(
            api_key=api_key, model=model, params=params
        )

    async def generate(self, messages: Sequence[ChatMessage]) -> ModelResponse:
        return await self.client.generate(messages)

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        async for chunk in self.client.stream(messages):
            yield chunk
