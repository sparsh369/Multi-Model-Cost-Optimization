"""Small helpers for request IDs and hashes."""
from __future__ import annotations

import hashlib
import uuid


def new_request_id() -> str:
    """Generate a short, URL-safe request ID."""
    return uuid.uuid4().hex[:16]


def stable_hash(text: str) -> str:
    """Deterministic SHA-256 hex digest (first 16 chars) for cache keys / dedup."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
