"""Semantic cache unit tests (Redis-free via fakeredis-style stub)."""
from __future__ import annotations

import json
from typing import Any

import pytest

from app.cache.semantic_cache import CacheEntry, SemanticCache


class FakeRedis:
    """Tiny in-memory async Redis mock — enough surface for SemanticCache."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}

    async def get(self, k: str) -> str | None:
        return self.kv.get(k)

    async def set(self, k: str, v: str, ex: int | None = None, keepttl: bool = False) -> bool:
        self.kv[k] = v
        return True

    async def delete(self, k: str) -> int:
        return int(self.kv.pop(k, None) is not None)

    async def llen(self, k: str) -> int:
        return len(self.lists.get(k, []))

    async def lrange(self, k: str, a: int, b: int) -> list[str]:
        return list(self.lists.get(k, []))[a : b + 1]

    async def lrem(self, k: str, count: int, val: str) -> int:
        items = self.lists.setdefault(k, [])
        before = len(items)
        items[:] = [x for x in items if x != val]
        return before - len(items)

    async def lpush(self, k: str, v: str) -> int:
        items = self.lists.setdefault(k, [])
        items.insert(0, v)
        return len(items)

    async def ltrim(self, k: str, a: int, b: int) -> bool:
        items = self.lists.setdefault(k, [])
        self.lists[k] = items[a : b + 1]
        return True

    def pipeline(self) -> "FakeRedis":
        return self  # we don't need true atomicity for tests

    async def execute(self) -> list[Any]:
        return []

    async def aclose(self) -> None:
        return None


class FakeEmbedder:
    dim = 3

    async def embed(self, text: str):
        import numpy as np

        # Tiny deterministic embedding: length + letter sum + constant.
        v = np.array([len(text) % 13, sum(map(ord, text)) % 17, 1.0], dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)

    async def embed_batch(self, texts):
        return [await self.embed(t) for t in texts]


@pytest.mark.asyncio
async def test_cache_miss_returns_none(monkeypatch):
    monkeypatch.setenv("CACHE_ENABLED", "true")
    from config.settings import get_settings
    get_settings.cache_clear()

    cache = SemanticCache(embedder=FakeEmbedder(), client=FakeRedis())  # type: ignore[arg-type]
    assert await cache.lookup("anything") is None


@pytest.mark.asyncio
async def test_cache_store_then_lookup_hit(monkeypatch):
    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("CACHE_SIMILARITY_THRESHOLD", "0.0")  # any similarity counts
    from config.settings import get_settings
    get_settings.cache_clear()

    cache = SemanticCache(embedder=FakeEmbedder(), client=FakeRedis())  # type: ignore[arg-type]
    entry = CacheEntry(
        query="What is 2+2?",
        response="4",
        model="claude-haiku",
        provider="anthropic",
        tier="low",
        embedding=[],
        estimated_cost_usd=0.0001,
    )
    await cache.store("What is 2+2?", entry)
    hit = await cache.lookup("What is 2+2?")
    assert hit is not None
    matched, sim = hit
    assert matched.response == "4"
    assert sim > 0.9  # identical query => similarity 1.0


@pytest.mark.asyncio
async def test_cache_disabled_is_noop(monkeypatch):
    monkeypatch.setenv("CACHE_ENABLED", "false")
    from config.settings import get_settings
    get_settings.cache_clear()

    cache = SemanticCache(embedder=FakeEmbedder(), client=FakeRedis())  # type: ignore[arg-type]
    entry = CacheEntry(
        query="q", response="r", model="m", provider="p", tier="low", embedding=[], estimated_cost_usd=0.0
    )
    await cache.store("q", entry)
    assert await cache.lookup("q") is None
