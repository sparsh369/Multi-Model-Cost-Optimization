"""Public request/response schemas for the HTTP API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------- requests ----------------


class GenerateRequest(BaseModel):
    """`POST /generate` — single-shot completion."""

    query: str = Field(..., min_length=1, description="User query to route and answer.")
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(None, ge=1, le=32_000)
    override_tier: Literal["low", "medium", "high", "agentic"] | None = Field(
        None,
        description="Bypass the classifier and force a specific tier.",
    )


class ChatMessageIn(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatRequest(BaseModel):
    """`POST /chat` — multi-turn conversation."""

    messages: list[ChatMessageIn] = Field(..., min_length=1)
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(None, ge=1, le=32_000)
    override_tier: Literal["low", "medium", "high", "agentic"] | None = None


# ---------------- responses ----------------


class GenerateResponse(BaseModel):
    request_id: str
    response: str
    model_used: str
    provider: str
    tier: str
    complexity: str
    confidence: float
    latency_ms: int
    estimated_cost: float
    cache_hit: bool
    fallbacks_used: int = 0
    cache_similarity: float | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    components: dict[str, str]
    version: str
