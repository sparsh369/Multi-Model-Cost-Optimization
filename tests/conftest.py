"""
Shared test fixtures.

Most tests are *offline* — they stub the LLM provider so no real API
keys, Redis, or Postgres are required to run the suite. A small number
of integration tests are marked with `@pytest.mark.integration` and
skip unless the relevant env vars are present.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from app.providers.base import ChatMessage, LLMResponse, ModelSpec


# --------------- helpers ---------------


HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="session")
def golden_dataset() -> list[dict]:
    with (HERE / "golden_dataset.json").open("r", encoding="utf-8") as f:
        return json.load(f)["samples"]


# --------------- stub provider ---------------


class StubProvider:
    """In-memory provider used by router/orchestration tests."""

    name = "stub"

    def __init__(self, *, fail_first_n: int = 0, latency_ms: int = 5) -> None:
        self._fail_first_n = fail_first_n
        self._calls = 0
        self._latency_ms = latency_ms

    async def generate(
        self,
        messages: list[ChatMessage],
        spec: ModelSpec,
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        **kwargs,
    ) -> LLMResponse:
        self._calls += 1
        if self._calls <= self._fail_first_n:
            from app.utils.errors import ProviderError
            raise ProviderError(f"stub fail #{self._calls}", provider=spec.provider, retryable=True)
        await asyncio.sleep(0)
        last = messages[-1].content if messages else ""
        return LLMResponse(
            content=f"[{spec.name}] {last[:60]}",
            model=spec.model,
            provider=spec.provider,
            input_tokens=len(last.split()),
            output_tokens=12,
            latency_ms=self._latency_ms,
        )

    async def stream(self, *args, **kwargs):
        yield ""
        if False:
            yield ""  # pragma: no cover

    async def embeddings(self, texts: list[str], *, model: str) -> list[list[float]]:
        # Deterministic, length-encoded 4-D vectors.
        return [[float(len(t)) % 7, float(sum(map(ord, t))) % 11, 1.0, 0.0] for t in texts]


@pytest.fixture()
def stub_provider() -> StubProvider:
    return StubProvider()


@pytest.fixture(autouse=True)
def _isolate_caches(monkeypatch):
    """Force a fresh ProviderRegistry per test by clearing the lru_cache."""
    from app.providers.registry import get_registry
    from app.cache.embeddings import get_embedding_service
    from app.cache.semantic_cache import get_cache
    from app.router.policy import get_policy
    from app.router.engine import get_router
    from app.orchestration.graph import get_graph

    for fn in (get_registry, get_embedding_service, get_cache, get_policy, get_router, get_graph):
        try:
            fn.cache_clear()  # type: ignore[attr-defined]
        except AttributeError:
            pass

    # Cache OFF and SHADOW OFF by default in tests to avoid Redis dependency.
    monkeypatch.setenv("CACHE_ENABLED", "false")
    monkeypatch.setenv("SHADOW_ENABLED", "false")
    from config.settings import get_settings
    get_settings.cache_clear()
    yield


def _has_integration_env() -> bool:
    return bool(os.environ.get("RUN_INTEGRATION"))


def pytest_collection_modifyitems(config, items):
    """Skip integration-marked tests unless RUN_INTEGRATION=1."""
    if _has_integration_env():
        return
    skip = pytest.mark.skip(reason="set RUN_INTEGRATION=1 to enable")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
