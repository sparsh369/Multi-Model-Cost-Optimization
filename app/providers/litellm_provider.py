"""
Universal provider backed by LiteLLM.

LiteLLM gives us a single, OpenAI-shaped client that talks to ~100 providers.
This wrapper:

  * normalizes its response to our `LLMResponse` DTO,
  * raises our typed `ProviderError` on upstream failures,
  * applies per-spec timeouts,
  * supports streaming.

You can replace this with a hand-rolled OpenAI/Anthropic client per provider
without changing routing logic — but LiteLLM keeps the surface area tiny.
"""
from __future__ import annotations

import time
from typing import Any, AsyncIterator

import litellm
from litellm import acompletion, aembedding

from app.providers.base import BaseLLMProvider, ChatMessage, LLMResponse, ModelSpec
from app.utils.errors import ProviderError

# We don't want LiteLLM auto-printing debug noise — control it ourselves.
litellm.suppress_debug_info = True


class LiteLLMProvider(BaseLLMProvider):
    """Single provider class that fronts every LiteLLM-supported backend."""

    name = "litellm"

    async def generate(
        self,
        messages: list[ChatMessage],
        spec: ModelSpec,
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            resp = await acompletion(
                model=spec.model,
                messages=[m.to_dict() for m in messages],
                temperature=temperature,
                max_tokens=max_tokens or spec.max_tokens,
                timeout=spec.timeout_s,
                **kwargs,
            )
        except Exception as e:  # LiteLLM normalizes most errors already
            raise ProviderError(
                f"{spec.provider}:{spec.model} failed: {e}",
                provider=spec.provider,
                retryable=_is_retryable(e),
            ) from e

        latency_ms = int((time.perf_counter() - start) * 1000)
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            content=choice.message.content or "",
            model=resp.model,
            provider=spec.provider,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=latency_ms,
            raw=resp.model_dump() if hasattr(resp, "model_dump") else None,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        spec: ModelSpec,
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        try:
            stream = await acompletion(
                model=spec.model,
                messages=[m.to_dict() for m in messages],
                temperature=temperature,
                max_tokens=max_tokens or spec.max_tokens,
                timeout=spec.timeout_s,
                stream=True,
                **kwargs,
            )
        except Exception as e:
            raise ProviderError(
                f"{spec.provider}:{spec.model} stream failed: {e}",
                provider=spec.provider,
                retryable=_is_retryable(e),
            ) from e

        async for chunk in stream:
            try:
                delta = chunk.choices[0].delta.content
            except (AttributeError, IndexError):
                continue
            if delta:
                yield delta

    async def embeddings(self, texts: list[str], *, model: str) -> list[list[float]]:
        try:
            resp = await aembedding(model=model, input=texts)
        except Exception as e:
            raise ProviderError(
                f"embedding model {model} failed: {e}",
                provider="embeddings",
                retryable=_is_retryable(e),
            ) from e
        return [d["embedding"] for d in resp.data]


def _is_retryable(exc: Exception) -> bool:
    """
    LiteLLM raises typed exceptions for rate-limit / timeout / server errors —
    treat those as retryable. Auth / context-length errors are not.
    """
    cls = exc.__class__.__name__.lower()
    retryable_markers = ("timeout", "ratelimit", "apierror", "serviceunavailable", "internalserver")
    non_retryable_markers = ("auth", "permission", "contextwindow", "badrequest")
    if any(m in cls for m in non_retryable_markers):
        return False
    return any(m in cls for m in retryable_markers) or True  # default: try once more
