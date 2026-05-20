"""
Redis-backed semantic cache.

Strategy
--------
1. On `lookup(query)`:
     a. compute an L2-normalised embedding of `query`,
     b. scan up to N most-recent cache entries from Redis,
     c. cosine-compare against each stored embedding,
     d. return the highest-similarity entry whose score >= threshold.
2. On `store(query, response, metadata)`:
     a. embed the query,
     b. write {embedding, response, metadata} as a JSON blob under a
        stable hash key, with TTL,
     c. push the key onto an LRU list to bound scan size.

Why not a "real" vector DB?
---------------------------
For 99% of the gateway's use, the active working set is small (recent
hot queries) and Redis is already in the deployment. We keep the
interface clean enough to swap in Qdrant / pgvector later — see
`_candidate_keys()`.

The cache is *advisory*: any failure inside this module is logged and
swallowed; the caller still gets a fresh LLM response. We never want a
cache outage to cause a user-facing error.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import redis.asyncio as redis_async

from app.cache.embeddings import EmbeddingService, get_embedding_service
from app.utils.errors import CacheError
from app.utils.ids import stable_hash
from config.settings import get_settings

log = logging.getLogger(__name__)

# Bounded LRU list of recent cache keys — keeps lookup O(N) with small N.
_LRU_KEY = "smc:lru"
# Hash prefix for individual entries.
_ENTRY_PREFIX = "smc:e:"
# Max keys we scan per lookup. Tune with traffic.
_MAX_SCAN = 500


@dataclass(slots=True)
class CacheEntry:
    """What we store for every cached response."""

    query: str
    response: str
    model: str
    provider: str
    tier: str
    embedding: list[float]
    estimated_cost_usd: float
    created_at: float = field(default_factory=lambda: time.time())
    hit_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class SemanticCache:
    def __init__(
        self,
        embedder: EmbeddingService | None = None,
        client: redis_async.Redis | None = None,
    ) -> None:
        self._settings = get_settings()
        self._embedder = embedder or get_embedding_service()
        self._client = client or redis_async.from_url(
            self._settings.redis_url, decode_responses=True
        )

    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._settings.cache_enabled

    @property
    def threshold(self) -> float:
        return self._settings.cache_similarity_threshold

    # ------------------------------------------------------------------

    async def lookup(self, query: str) -> tuple[CacheEntry, float] | None:
        """
        Return the best matching CacheEntry and its cosine similarity if
        any entry exceeds the configured threshold; otherwise None.
        """
        if not self.enabled or not query.strip():
            return None
        try:
            q_vec = await self._embedder.embed(query)
            candidate_keys = await self._candidate_keys()
            if not candidate_keys:
                return None
            best: tuple[CacheEntry, float] | None = None
            for key in candidate_keys:
                raw = await self._client.get(key)
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                cand_vec = np.asarray(data.get("embedding", []), dtype=np.float32)
                if cand_vec.size == 0:
                    continue
                sim = float(np.dot(q_vec, cand_vec))
                if sim >= self.threshold and (best is None or sim > best[1]):
                    best = (self._entry_from_dict(data), sim)
            if best is None:
                return None
            await self._mark_hit(best[0])
            return best
        except Exception as e:
            log.warning("cache lookup failed (non-fatal): %s", e)
            return None

    async def store(self, query: str, entry: CacheEntry) -> None:
        """Persist a fresh entry. Best-effort: never raises to caller."""
        if not self.enabled or not query.strip():
            return
        try:
            if not entry.embedding:
                vec = await self._embedder.embed(query)
                entry.embedding = vec.tolist()
            key = _ENTRY_PREFIX + stable_hash(query)
            payload = json.dumps(asdict(entry))
            pipe = self._client.pipeline()
            pipe.set(key, payload, ex=self._settings.cache_ttl_seconds)
            pipe.lrem(_LRU_KEY, 0, key)
            pipe.lpush(_LRU_KEY, key)
            pipe.ltrim(_LRU_KEY, 0, _MAX_SCAN - 1)
            await pipe.execute()
        except Exception as e:
            log.warning("cache store failed (non-fatal): %s", e)

    async def invalidate(self, query: str) -> None:
        try:
            key = _ENTRY_PREFIX + stable_hash(query)
            await self._client.delete(key)
            await self._client.lrem(_LRU_KEY, 0, key)
        except Exception as e:
            raise CacheError(f"invalidate failed: {e}") from e

    async def stats(self) -> dict[str, Any]:
        try:
            size = await self._client.llen(_LRU_KEY)
            return {"entries_tracked": int(size), "threshold": self.threshold}
        except Exception as e:
            return {"error": str(e)}

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except Exception:
            pass

    # ------------------------------------------------------------------

    async def _candidate_keys(self) -> list[str]:
        keys = await self._client.lrange(_LRU_KEY, 0, _MAX_SCAN - 1)
        return [k for k in keys if k]

    async def _mark_hit(self, entry: CacheEntry) -> None:
        try:
            key = _ENTRY_PREFIX + stable_hash(entry.query)
            entry.hit_count += 1
            await self._client.set(
                key,
                json.dumps(asdict(entry)),
                ex=self._settings.cache_ttl_seconds,
                keepttl=True,
            )
        except Exception:
            pass

    @staticmethod
    def _entry_from_dict(d: dict[str, Any]) -> CacheEntry:
        return CacheEntry(
            query=d.get("query", ""),
            response=d.get("response", ""),
            model=d.get("model", ""),
            provider=d.get("provider", ""),
            tier=d.get("tier", ""),
            embedding=d.get("embedding", []),
            estimated_cost_usd=float(d.get("estimated_cost_usd", 0.0)),
            created_at=float(d.get("created_at", time.time())),
            hit_count=int(d.get("hit_count", 0)),
            metadata=d.get("metadata", {}) or {},
        )


@lru_cache(maxsize=1)
def get_cache() -> SemanticCache:
    return SemanticCache()
