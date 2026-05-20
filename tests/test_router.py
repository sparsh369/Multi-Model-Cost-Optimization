"""Router behaviour: tier resolution, retries, failover."""
from __future__ import annotations

import pytest

from app.classifiers import Complexity
from app.providers.base import ChatMessage
from app.providers.registry import ProviderRegistry
from app.router.engine import RoutingEngine
from app.router.policy import RoutingPolicy
from app.utils.errors import NoCandidateModelError


# ----- policy mapping --------------------------------------------------


def test_policy_maps_complexity_to_tier():
    p = RoutingPolicy()
    assert p.tier_for(Complexity.LOW) == "low"
    assert p.tier_for(Complexity.MEDIUM) == "medium"
    assert p.tier_for(Complexity.HIGH) == "high"
    assert p.tier_for(Complexity.AGENTIC) == "agentic"


def test_policy_override_wins():
    p = RoutingPolicy()
    assert p.tier_for(Complexity.LOW, override_tier="high") == "high"


# ----- engine: success / retries / failover ----------------------------


class _FakeRegistry(ProviderRegistry):
    """Registry wired to a stub provider so tests need no API keys."""

    def __init__(self, provider, catalog=None):
        super().__init__(catalog=catalog)
        self._provider = provider

    def provider_for(self, spec):  # type: ignore[override]
        return self._provider


@pytest.mark.asyncio
async def test_engine_returns_first_success(stub_provider):
    reg = _FakeRegistry(stub_provider)
    engine = RoutingEngine(registry=reg, policy=RoutingPolicy(registry=reg))
    result = await engine.route([ChatMessage("user", "hello")], tier="low")
    assert result.tier == "low"
    assert result.response.content.startswith("[")
    assert result.estimated_cost_usd >= 0.0
    assert result.fallbacks_used == 0


@pytest.mark.asyncio
async def test_engine_retries_then_succeeds(monkeypatch):
    from tests.conftest import StubProvider

    prov = StubProvider(fail_first_n=1)
    reg = _FakeRegistry(prov)
    engine = RoutingEngine(registry=reg, policy=RoutingPolicy(registry=reg))
    result = await engine.route([ChatMessage("user", "ping")], tier="medium")
    assert result.response.content
    # 1 retried failure + 1 success on the first candidate => no fallbacks.
    assert result.fallbacks_used == 0


@pytest.mark.asyncio
async def test_engine_falls_back_when_tier_exhausted(monkeypatch):
    """If every candidate in the chosen tier explodes, the engine drops to a fallback tier."""
    from app.providers.base import LLMResponse, ModelSpec
    from app.utils.errors import ProviderError

    class FlakyProvider:
        name = "flaky"

        def __init__(self):
            self.calls = 0

        async def generate(self, messages, spec: ModelSpec, **kwargs) -> LLMResponse:
            self.calls += 1
            if spec.name.startswith("gpt-4o") or spec.name.startswith("claude-sonnet"):
                raise ProviderError("simulated outage", provider=spec.provider, retryable=False)
            return LLMResponse(
                content=f"[{spec.name}] ok",
                model=spec.model,
                provider=spec.provider,
                input_tokens=5,
                output_tokens=5,
                latency_ms=1,
            )

        async def stream(self, *a, **kw):
            yield ""

        async def embeddings(self, texts, *, model):
            return [[0.0] * 4 for _ in texts]

    prov = FlakyProvider()
    reg = _FakeRegistry(prov)
    engine = RoutingEngine(registry=reg, policy=RoutingPolicy(registry=reg))
    result = await engine.route([ChatMessage("user", "ping")], tier="high")
    assert result.tier != "high"
    assert result.fallbacks_used >= 1


@pytest.mark.asyncio
async def test_engine_raises_when_all_tiers_fail(monkeypatch):
    from app.utils.errors import ProviderError

    class DeadProvider:
        name = "dead"

        async def generate(self, messages, spec, **kwargs):
            raise ProviderError("dead", provider=spec.provider, retryable=False)

        async def stream(self, *a, **kw):
            yield ""

        async def embeddings(self, texts, *, model):
            return [[0.0] * 4 for _ in texts]

    reg = _FakeRegistry(DeadProvider())
    engine = RoutingEngine(registry=reg, policy=RoutingPolicy(registry=reg))
    with pytest.raises(NoCandidateModelError):
        await engine.route([ChatMessage("user", "ping")], tier="low")
