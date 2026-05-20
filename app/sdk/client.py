"""
Internal Python SDK.

Application code in *any* of your services imports this SDK and calls
`OptimizedLLM` instead of OpenAI / Anthropic / etc. The SDK has two modes:

  * remote (default) — HTTPS call to the gateway at `base_url`. This is
    what production apps use.
  * in-process — `OptimizedLLM(in_process=True)` runs the LangGraph
    workflow directly in the calling process. Useful for tests and for
    embedded use cases where you don't want a network hop.

Both modes return the same `OptimizedResponse` shape.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

import httpx


@dataclass(slots=True)
class OptimizedResponse:
    response: str
    model_used: str
    provider: str
    tier: str
    complexity: str
    confidence: float
    latency_ms: int
    estimated_cost: float
    cache_hit: bool
    fallbacks_used: int = 0
    request_id: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OptimizedResponse":
        return cls(
            response=d.get("response", ""),
            model_used=d.get("model_used", ""),
            provider=d.get("provider", ""),
            tier=d.get("tier", ""),
            complexity=d.get("complexity", ""),
            confidence=float(d.get("confidence", 0.0)),
            latency_ms=int(d.get("latency_ms", 0)),
            estimated_cost=float(d.get("estimated_cost", 0.0)),
            cache_hit=bool(d.get("cache_hit", False)),
            fallbacks_used=int(d.get("fallbacks_used", 0)),
            request_id=d.get("request_id", ""),
        )


TierOverride = Literal["low", "medium", "high", "agentic"]


class OptimizedLLM:
    """
    Drop-in client for the cost-optimization gateway.

    Example
    -------
    >>> from app.sdk import OptimizedLLM
    >>> llm = OptimizedLLM(base_url="http://gateway.internal:8000")
    >>> result = llm.generate("Why is the sky blue?")
    >>> print(result.response, result.model_used, result.estimated_cost)
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 60.0,
        api_key: str | None = None,
        in_process: bool = False,
    ) -> None:
        self._in_process = in_process
        self._base_url = (base_url or os.environ.get("ROUTER_BASE_URL", "http://localhost:8000")).rstrip("/")
        self._timeout = timeout
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    # -------------------- async API --------------------

    async def agenerate(
        self,
        query: str,
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        override_tier: TierOverride | None = None,
    ) -> OptimizedResponse:
        if self._in_process:
            return await self._inproc_generate(query, temperature, max_tokens, override_tier)
        payload = {
            "query": query,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "override_tier": override_tier,
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            r = await client.post(f"{self._base_url}/generate", json=payload, headers=self._headers)
            r.raise_for_status()
            return OptimizedResponse.from_dict(r.json())

    async def achat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        override_tier: TierOverride | None = None,
    ) -> OptimizedResponse:
        if self._in_process:
            return await self._inproc_chat(messages, temperature, max_tokens, override_tier)
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "override_tier": override_tier,
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            r = await client.post(f"{self._base_url}/chat", json=payload, headers=self._headers)
            r.raise_for_status()
            return OptimizedResponse.from_dict(r.json())

    # -------------------- sync convenience --------------------

    def generate(self, query: str, **kwargs: Any) -> OptimizedResponse:
        import asyncio

        return asyncio.run(self.agenerate(query, **kwargs))

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> OptimizedResponse:
        import asyncio

        return asyncio.run(self.achat(messages, **kwargs))

    # -------------------- in-process path --------------------

    async def _inproc_generate(self, query, temperature, max_tokens, override_tier):
        from app.orchestration import run_request

        state = await run_request(
            query=query,
            temperature=temperature,
            max_tokens=max_tokens,
            override_tier=override_tier,
        )
        return OptimizedResponse(
            response=state.get("response_text", ""),
            model_used=state.get("model", ""),
            provider=state.get("provider", ""),
            tier=state.get("tier", ""),
            complexity=state.get("complexity", ""),
            confidence=float(state.get("confidence", 0.0)),
            latency_ms=int(state.get("latency_ms", 0)),
            estimated_cost=float(state.get("estimated_cost_usd", 0.0)),
            cache_hit=bool(state.get("cache_hit", False)),
            fallbacks_used=int(state.get("fallbacks_used", 0)),
            request_id=state.get("request_id", ""),
        )

    async def _inproc_chat(self, messages, temperature, max_tokens, override_tier):
        from app.orchestration import run_request

        state = await run_request(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            override_tier=override_tier,
        )
        return OptimizedResponse(
            response=state.get("response_text", ""),
            model_used=state.get("model", ""),
            provider=state.get("provider", ""),
            tier=state.get("tier", ""),
            complexity=state.get("complexity", ""),
            confidence=float(state.get("confidence", 0.0)),
            latency_ms=int(state.get("latency_ms", 0)),
            estimated_cost=float(state.get("estimated_cost_usd", 0.0)),
            cache_hit=bool(state.get("cache_hit", False)),
            fallbacks_used=int(state.get("fallbacks_used", 0)),
            request_id=state.get("request_id", ""),
        )
