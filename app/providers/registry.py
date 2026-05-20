"""
Provider & model registry.

Loads `config/models.yaml` and exposes:

  * `tiers()`                  -> ["low", "medium", "high", "agentic"]
  * `candidates(tier)`         -> ordered list of ModelSpec (preferred -> fallback)
  * `embedding_spec()`         -> ModelSpec for the embedding model
  * `provider_for(spec)`       -> a BaseLLMProvider instance

This is the single seam through which the router discovers what's available.
Add a new model = edit YAML. No code change.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.providers.base import BaseLLMProvider, ModelSpec
from app.providers.litellm_provider import LiteLLMProvider
from app.utils.errors import ConfigError
from config.settings import get_model_catalog


class ProviderRegistry:
    """Discovery + instantiation of provider clients."""

    def __init__(self, catalog: dict[str, Any] | None = None) -> None:
        self._catalog: dict[str, Any] = catalog if catalog is not None else get_model_catalog()
        self._litellm = LiteLLMProvider()

    # ---------------- catalog ----------------

    def tiers(self) -> list[str]:
        return list(self._catalog.get("tiers", {}).keys())

    def candidates(self, tier: str) -> list[ModelSpec]:
        node = self._catalog.get("tiers", {}).get(tier)
        if not node:
            raise ConfigError(f"Unknown tier in models.yaml: {tier!r}")
        return [ModelSpec.from_yaml(c) for c in node.get("candidates", [])]

    def embedding_spec(self) -> ModelSpec:
        node = self._catalog.get("embedding")
        if not node:
            raise ConfigError("models.yaml is missing the `embedding` block")
        return ModelSpec(
            name="embedding",
            provider=node.get("provider", "openai"),
            model=node["model"],
            cost_per_1m_input=float(node.get("cost_per_1m_tokens", 0.0)),
            cost_per_1m_output=0.0,
            extra={"dim": int(node.get("dim", 1536))},
        )

    def routing_policy(self) -> dict[str, str]:
        return self._catalog.get("routing", {}).get("policy", {})

    def global_fallback_tiers(self) -> list[str]:
        return list(self._catalog.get("routing", {}).get("global_fallback", []))

    def shadow_pairs(self) -> dict[str, str]:
        return self._catalog.get("shadow", {}).get("pairs", {})

    # ---------------- provider clients ----------------

    def provider_for(self, spec: ModelSpec) -> BaseLLMProvider:
        """
        Return a provider client for the given model spec.

        Today we always return the LiteLLM-backed singleton. The seam is
        kept open: future versions may dispatch on `spec.provider` to a
        hand-rolled client (e.g. a vLLM cluster) without touching the
        router or orchestration code.
        """
        return self._litellm


@lru_cache(maxsize=1)
def get_registry() -> ProviderRegistry:
    return ProviderRegistry()
