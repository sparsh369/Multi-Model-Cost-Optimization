"""
Routing engine.

Given a list of `ChatMessage`s and a chosen `tier`, the engine walks the
ordered candidate list and returns the first successful `LLMResponse`,
applying:

  * per-request timeout (from ModelSpec),
  * tenacity-backed retry on retryable provider errors,
  * provider failover (next candidate on hard failure),
  * tier-level fallback (drop to a cheaper / safer tier if the whole tier
    is dead).

The engine is intentionally provider-agnostic: it only talks to the
`BaseLLMProvider` interface that the registry hands it.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.providers.base import ChatMessage, LLMResponse, ModelSpec
from app.providers.registry import ProviderRegistry, get_registry
from app.router.policy import RoutingPolicy, get_policy
from app.services.cost import estimate_cost
from app.utils.errors import NoCandidateModelError, ProviderError
from config.settings import get_settings

log = logging.getLogger(__name__)


@dataclass(slots=True)
class RoutingResult:
    """Everything the orchestrator and observers need to know about a routed call."""

    response: LLMResponse
    tier: str
    model_spec: ModelSpec
    estimated_cost_usd: float
    attempts: list[dict[str, Any]] = field(default_factory=list)
    fallbacks_used: int = 0


class RoutingEngine:
    """Tier-aware execution loop with retries + failover."""

    def __init__(
        self,
        registry: ProviderRegistry | None = None,
        policy: RoutingPolicy | None = None,
    ) -> None:
        self._registry = registry or get_registry()
        self._policy = policy or get_policy()
        self._settings = get_settings()

    # ------------------------------------------------------------------

    async def route(
        self,
        messages: list[ChatMessage],
        *,
        tier: str,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> RoutingResult:
        """
        Try every candidate in `tier` (in YAML order). On total tier failure,
        descend through global fallback tiers. Raise `NoCandidateModelError`
        only if every candidate in every fallback tier fails.
        """
        attempts: list[dict[str, Any]] = []
        tiers_to_try = [tier, *self._policy.fallback_tiers(exclude=tier)]
        fallbacks_used = 0

        for i, current_tier in enumerate(tiers_to_try):
            try:
                candidates = self._registry.candidates(current_tier)
            except Exception as e:  # bad config -> fail fast
                log.warning("tier %s missing from catalog: %s", current_tier, e)
                continue

            for spec in candidates:
                attempt_record: dict[str, Any] = {"tier": current_tier, "model": spec.name}
                try:
                    response = await self._call_one(
                        spec,
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **kwargs,
                    )
                except ProviderError as e:
                    attempt_record["error"] = str(e)
                    attempt_record["retryable"] = e.retryable
                    attempts.append(attempt_record)
                    log.warning("provider %s/%s failed: %s", spec.provider, spec.name, e)
                    continue
                except asyncio.TimeoutError as e:
                    attempt_record["error"] = f"timeout: {e}"
                    attempts.append(attempt_record)
                    log.warning("timeout on %s/%s", spec.provider, spec.name)
                    continue

                # success
                attempt_record["latency_ms"] = response.latency_ms
                attempts.append(attempt_record)
                cost = estimate_cost(spec, response.input_tokens, response.output_tokens)
                return RoutingResult(
                    response=response,
                    tier=current_tier,
                    model_spec=spec,
                    estimated_cost_usd=cost,
                    attempts=attempts,
                    fallbacks_used=fallbacks_used,
                )

            # tier exhausted
            if i < len(tiers_to_try) - 1:
                fallbacks_used += 1
                log.warning("tier %s exhausted — falling back", current_tier)

        raise NoCandidateModelError(
            f"All candidates failed across tiers {tiers_to_try}. attempts={attempts}"
        )

    # ------------------------------------------------------------------

    async def _call_one(
        self,
        spec: ModelSpec,
        messages: list[ChatMessage],
        *,
        temperature: float,
        max_tokens: int | None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Wrap a single provider call in tenacity retries + timeout."""
        provider = self._registry.provider_for(spec)

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self._settings.routing_max_retries + 1),
            wait=wait_exponential(multiplier=0.4, min=0.4, max=4.0),
            retry=retry_if_exception(_should_retry),
            reraise=True,
        ):
            with attempt:
                return await asyncio.wait_for(
                    provider.generate(
                        messages,
                        spec,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **kwargs,
                    ),
                    timeout=spec.timeout_s + 5,
                )

        raise ProviderError("unreachable: retry loop exited without result", provider=spec.provider)


def _should_retry(exc: BaseException) -> bool:
    if isinstance(exc, ProviderError):
        return exc.retryable
    if isinstance(exc, asyncio.TimeoutError):
        return True
    return False


@lru_cache(maxsize=1)
def get_router() -> RoutingEngine:
    return RoutingEngine()
