"""Typed exception hierarchy used across the router."""
from __future__ import annotations


class RouterError(Exception):
    """Base class for all router-layer errors."""


class ConfigError(RouterError):
    """Raised when configuration is invalid or missing."""


class ProviderError(RouterError):
    """Raised when an upstream LLM provider call fails (timeout, 5xx, rate-limit)."""

    def __init__(self, message: str, *, provider: str | None = None, retryable: bool = True):
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable


class NoCandidateModelError(RouterError):
    """Raised when no model in the tier (or fallback tiers) succeeded."""


class CacheError(RouterError):
    """Raised on cache backend failures. Always non-fatal at the caller."""


class ClassificationError(RouterError):
    """Raised when classification fails. Caller should fall back to default tier."""
