"""End-to-end graph test (stubbed providers, no network)."""
from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_full_graph_low_tier(monkeypatch):
    """Trivial query should land in the LOW tier and produce a response."""
    # Patch the registry to return a stub provider.
    from app.providers.registry import ProviderRegistry, get_registry
    from tests.conftest import StubProvider

    stub = StubProvider()
    original_provider_for = ProviderRegistry.provider_for
    ProviderRegistry.provider_for = lambda self, spec: stub  # type: ignore[method-assign]
    get_registry.cache_clear()

    try:
        from app.orchestration import run_request

        state = await run_request(query="Hello there!")
        assert state["response_text"].startswith("[")
        assert state["complexity"] == "LOW"
        assert state["tier"] == "low"
        assert state["latency_ms"] >= 0
        assert state["estimated_cost_usd"] >= 0
        assert state.get("error") is None
    finally:
        ProviderRegistry.provider_for = original_provider_for  # type: ignore[method-assign]
        get_registry.cache_clear()


@pytest.mark.asyncio
async def test_full_graph_high_tier_coding_query(monkeypatch):
    from app.providers.registry import ProviderRegistry, get_registry
    from tests.conftest import StubProvider

    stub = StubProvider()
    original = ProviderRegistry.provider_for
    ProviderRegistry.provider_for = lambda self, spec: stub  # type: ignore[method-assign]
    get_registry.cache_clear()

    try:
        from app.orchestration import run_request

        query = (
            "Debug and refactor this:\n```python\ndef foo(x):\n  return x/0\n```\n"
            "Explain the trade-offs and architecture decisions."
        )
        state = await run_request(query=query)
        assert state["complexity"] in {"HIGH", "AGENTIC"}
        assert state["tier"] in {"high", "agentic", "medium"}  # fallback acceptable
    finally:
        ProviderRegistry.provider_for = original  # type: ignore[method-assign]
        get_registry.cache_clear()
