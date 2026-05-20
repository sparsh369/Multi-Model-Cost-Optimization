"""
Shared state object that flows through every node of the LangGraph workflow.

We keep state intentionally flat and JSON-serialisable so it can be:
  * persisted for replay,
  * inspected in tests,
  * snapshotted into the request log without surgery.
"""
from __future__ import annotations

from typing import Any, TypedDict


class OptimizerState(TypedDict, total=False):
    """Mutable bag passed between graph nodes."""

    # --- input ---
    request_id: str
    query: str                              # user-visible last message text
    messages: list[dict[str, str]]          # full ChatMessage history (as dicts)
    override_tier: str | None
    temperature: float
    max_tokens: int | None

    # --- classification ---
    complexity: str                         # "LOW" | "MEDIUM" | "HIGH" | "AGENTIC"
    confidence: float
    classifier_reason: str
    classifier_signals: dict[str, Any]

    # --- cache ---
    cache_hit: bool
    cache_similarity: float | None
    cache_entry_model: str | None

    # --- routing / response ---
    tier: str
    model: str
    provider: str
    response_text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    estimated_cost_usd: float
    fallbacks_used: int
    routing_attempts: list[dict[str, Any]]

    # --- evaluation ---
    shadow: dict[str, Any] | None

    # --- terminal ---
    error: str | None
