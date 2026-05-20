"""
Routing policy.

Maps a classifier `Complexity` to a model *tier* defined in models.yaml.
Policy state lives in YAML, not in code, so we can change routing without
a deploy.

This module is intentionally tiny — it's the seam future iterations will
expand into a real *policy object* (budget-aware, user-tier-aware,
latency-aware, RL-tuned, ...).
"""
from __future__ import annotations

from functools import lru_cache

from app.classifiers.base import Complexity
from app.providers.registry import ProviderRegistry, get_registry
from app.utils.errors import ConfigError
from config.settings import get_settings


class RoutingPolicy:
    """Pure mapping: classifier output + context -> tier name."""

    def __init__(self, registry: ProviderRegistry | None = None) -> None:
        self._registry = registry or get_registry()
        self._policy = self._registry.routing_policy()
        if not self._policy:
            raise ConfigError("models.yaml is missing routing.policy")

    def tier_for(self, complexity: Complexity, *, override_tier: str | None = None) -> str:
        """
        Resolve the target tier.

        Override precedence:
          1. explicit `override_tier` argument (e.g. caller forces "high"),
          2. policy mapping from classifier,
          3. global default from settings if neither is available.
        """
        if override_tier:
            return override_tier
        tier = self._policy.get(complexity.value)
        if tier:
            return tier
        return get_settings().routing_default_tier

    def fallback_tiers(self, exclude: str) -> list[str]:
        """Tiers to try when the chosen one fully fails. Excludes `exclude`."""
        return [t for t in self._registry.global_fallback_tiers() if t != exclude]


@lru_cache(maxsize=1)
def get_policy() -> RoutingPolicy:
    return RoutingPolicy()
