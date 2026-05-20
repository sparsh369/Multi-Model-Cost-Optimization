"""
Cost estimation.

Single source of truth for translating (model_spec, input_tokens, output_tokens)
into a USD cost estimate. Prices live in models.yaml.

This is an *estimate* — the upstream provider's actual billed cost can differ
slightly due to billing units, discount tiers, and rounding. Good enough for
budgeting, dashboards, and shadow-test deltas.
"""
from __future__ import annotations

from app.providers.base import ModelSpec


def estimate_cost(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    """Return USD cost for one call."""
    in_cost = (input_tokens / 1_000_000.0) * spec.cost_per_1m_input
    out_cost = (output_tokens / 1_000_000.0) * spec.cost_per_1m_output
    return round(in_cost + out_cost, 6)


def cost_delta(
    used: ModelSpec,
    candidate: ModelSpec,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """
    Hypothetical savings if `candidate` had been used instead of `used`.
    Positive = candidate is cheaper (= savings).
    """
    return round(
        estimate_cost(used, input_tokens, output_tokens)
        - estimate_cost(candidate, input_tokens, output_tokens),
        6,
    )
