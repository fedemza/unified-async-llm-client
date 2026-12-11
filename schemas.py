"""Pydantic models shared by every LLM provider."""

from typing import Literal

from pydantic import BaseModel, Field

Provider = Literal["openai", "anthropic"]
Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """A single message in a conversation."""

    role: Role
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Generation parameters validated before they reach a provider."""

    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)


class Usage(BaseModel):
    """Token usage reported by the provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class ModelResponse(BaseModel):
    """Normalized result for both successful and failed calls."""

    provider: Provider
    model: str
    content: str = ""
    usage: Usage | None = None
    error: str | None = None
    retryable: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None
