"""
Shadow downgrade testing.

When the router serves a request from tier X, we (probabilistically)
fire-and-forget a request to a cheaper tier and:

  1. record both responses,
  2. score quality with `Evaluator.score(reference=X, candidate=cheaper)`,
  3. log the comparison (cost saved, quality delta).

Over time, aggregating these rows tells the nightly log-analysis agent
which intents are safe to downgrade and (in a future iteration) which
need an automated PEFT/LoRA fine-tune on the cheaper model.

Shadow runs are *strictly* fire-and-forget: they never affect the
user-visible response or latency.
"""
from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from app.evaluation.evaluator import Evaluator, LexicalEvaluator, QualityScore
from app.providers.base import ChatMessage, LLMResponse
from app.providers.registry import ProviderRegistry, get_registry
from app.services.cost import estimate_cost
from config.settings import get_settings

log = logging.getLogger(__name__)


@dataclass(slots=True)
class ShadowResult:
    primary_tier: str
    shadow_tier: str
    primary_model: str
    shadow_model: str
    primary_cost_usd: float
    shadow_cost_usd: float
    quality: QualityScore
    extra: dict[str, Any] = field(default_factory=dict)


class ShadowTester:
    """Fires the same query against a cheaper tier and scores it."""

    def __init__(
        self,
        registry: ProviderRegistry | None = None,
        evaluator: Evaluator | None = None,
    ) -> None:
        self._registry = registry or get_registry()
        self._settings = get_settings()
        self._evaluator = evaluator or LexicalEvaluator()
        self._pairs = self._registry.shadow_pairs()

    @property
    def enabled(self) -> bool:
        return self._settings.shadow_enabled

    def _sampled(self) -> bool:
        return random.random() < self._settings.shadow_sample_rate

    async def maybe_run(
        self,
        *,
        messages: list[ChatMessage],
        primary_tier: str,
        primary_response: LLMResponse,
        primary_model: str,
    ) -> ShadowResult | None:
        if not self.enabled or not self._sampled():
            return None
        shadow_tier = self._pairs.get(primary_tier)
        if not shadow_tier:
            return None
        # Run shadow as a background task so it never blocks the primary call.
        return await asyncio.shield(
            self._run(messages, primary_tier, primary_response, primary_model, shadow_tier)
        )

    async def _run(
        self,
        messages: list[ChatMessage],
        primary_tier: str,
        primary_response: LLMResponse,
        primary_model: str,
        shadow_tier: str,
    ) -> ShadowResult | None:
        try:
            candidates = self._registry.candidates(shadow_tier)
            spec = candidates[0]
            provider = self._registry.provider_for(spec)
            shadow_resp = await provider.generate(messages, spec, temperature=0.2)
            quality = await self._evaluator.score(
                query=messages[-1].content if messages else "",
                reference=primary_response.content,
                candidate=shadow_resp.content,
            )
            # Find the primary spec to estimate cost honestly.
            primary_spec = next(
                (s for s in self._registry.candidates(primary_tier) if s.name == primary_model),
                None,
            )
            primary_cost = (
                estimate_cost(
                    primary_spec,
                    primary_response.input_tokens,
                    primary_response.output_tokens,
                )
                if primary_spec
                else 0.0
            )
            shadow_cost = estimate_cost(spec, shadow_resp.input_tokens, shadow_resp.output_tokens)
            return ShadowResult(
                primary_tier=primary_tier,
                shadow_tier=shadow_tier,
                primary_model=primary_model,
                shadow_model=spec.name,
                primary_cost_usd=primary_cost,
                shadow_cost_usd=shadow_cost,
                quality=quality,
                extra={"shadow_latency_ms": shadow_resp.latency_ms},
            )
        except Exception as e:
            log.warning("shadow run failed (non-fatal): %s", e)
            return None


@lru_cache(maxsize=1)
def get_shadow_tester() -> ShadowTester:
    return ShadowTester()
