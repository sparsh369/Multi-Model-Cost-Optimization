"""
Embedding service used by the semantic cache.

We expose embeddings as a tiny standalone service so the cache (and any
future feature, e.g. semantic routing) can share a single configured
model and a single batching/normalisation surface.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.providers.registry import ProviderRegistry, get_registry


class EmbeddingService:
    def __init__(self, registry: ProviderRegistry | None = None) -> None:
        self._registry = registry or get_registry()
        self._spec = self._registry.embedding_spec()
        self._provider = self._registry.provider_for(self._spec)

    @property
    def dim(self) -> int:
        return int(self._spec.extra.get("dim", 1536))

    async def embed(self, text: str) -> np.ndarray:
        """Return a unit-normalised vector for one piece of text."""
        vectors = await self._provider.embeddings([text], model=self._spec.model)
        v = np.asarray(vectors[0], dtype=np.float32)
        return _l2_normalize(v)

    async def embed_batch(self, texts: list[str]) -> np.ndarray:
        vectors = await self._provider.embeddings(texts, model=self._spec.model)
        m = np.asarray(vectors, dtype=np.float32)
        return _l2_normalize(m, axis=1)


def _l2_normalize(v: np.ndarray, axis: int | None = None) -> np.ndarray:
    norm = np.linalg.norm(v, axis=axis, keepdims=True) if axis is not None else np.linalg.norm(v)
    if (np.asarray(norm) == 0).any():
        return v
    return v / norm


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
