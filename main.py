"""Manual validation script: one normal call and one streaming call."""

import asyncio
import sys
import time

from dotenv import load_dotenv

from clients import AsyncLLMManager, LLMConfigError, LLMError
from schemas import ChatMessage

MESSAGES = [
    ChatMessage(role="system", content="Responde en dos oraciones, en español."),
    ChatMessage(role="user", content="¿Qué es la entropía?"),
]


async def main() -> int:
    load_dotenv()

    try:
        manager = AsyncLLMManager()
    except LLMConfigError as exc:
        print(f"[config error] {exc}")
        return 1

    print(f"Provider: {manager.provider} | Model: {manager.client.model}\n")
    failed = False

    print("== generate() ==")
    started = time.perf_counter()
    response = await manager.generate(MESSAGES)
    elapsed = time.perf_counter() - started
    if response.ok:
        print(response.content)
        if response.usage:
            print(f"\nUsage: {response.usage.model_dump(exclude_none=True)}")
    else:
        failed = True
        print(f"[error] {response.error} (retryable={response.retryable})")
    print(f"[{elapsed:.2f}s]")

    print("\n== stream() ==")
    started = time.perf_counter()
    first_token_at: float | None = None
    try:
        async for token in manager.stream(MESSAGES):
            if first_token_at is None:
                first_token_at = time.perf_counter() - started
            print(token, end="", flush=True)
        print()
    except LLMError as exc:
        failed = True
        print(f"\n[error] {exc} (retryable={exc.retryable})")

    elapsed = time.perf_counter() - started
    if first_token_at is None:
        print(f"[{elapsed:.2f}s]")
    else:
        print(f"[{elapsed:.2f}s total, first token at {first_token_at:.2f}s]")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
