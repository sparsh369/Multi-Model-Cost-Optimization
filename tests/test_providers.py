"""Provider registry + cost estimation tests."""
from __future__ import annotations

from app.providers.base import ModelSpec
from app.providers.registry import ProviderRegistry
from app.services.cost import estimate_cost, cost_delta


def test_registry_loads_tiers():
    r = ProviderRegistry()
    tiers = r.tiers()
    assert {"low", "medium", "high", "agentic"} <= set(tiers)


def test_registry_returns_ordered_candidates():
    r = ProviderRegistry()
    low = r.candidates("low")
    assert len(low) >= 1
    assert all(isinstance(s, ModelSpec) for s in low)


def test_registry_embedding_spec():
    r = ProviderRegistry()
    spec = r.embedding_spec()
    assert spec.model
    assert spec.extra.get("dim", 0) > 0


def test_cost_estimation_is_linear():
    spec = ModelSpec(
        name="x", provider="y", model="z",
        cost_per_1m_input=2.0, cost_per_1m_output=10.0,
    )
    # 1M input + 1M output -> 12.0
    assert estimate_cost(spec, 1_000_000, 1_000_000) == 12.0
    # zero tokens -> zero cost
    assert estimate_cost(spec, 0, 0) == 0.0


def test_cost_delta_sign():
    cheap = ModelSpec(name="c", provider="p", model="m", cost_per_1m_input=0.1, cost_per_1m_output=0.1)
    pricey = ModelSpec(name="p", provider="p", model="m", cost_per_1m_input=10.0, cost_per_1m_output=10.0)
    # Picking the cheap one over the pricey one should yield positive savings.
    assert cost_delta(pricey, cheap, 1_000_000, 1_000_000) > 0
