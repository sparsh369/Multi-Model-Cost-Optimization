"""
HTTP routes.

The router is intentionally thin: it builds the LangGraph input state,
delegates to `run_request`, and shapes the response. All business logic
lives in the orchestration / router / classifier / cache modules.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import __version__
from app.api.schemas import (
    ChatRequest,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)
from app.cache import get_cache
from app.orchestration import run_request
from app.providers.registry import get_registry

log = logging.getLogger(__name__)

router = APIRouter()


# ---------------- core endpoints ----------------


@router.post("/generate", response_model=GenerateResponse, tags=["completion"])
async def generate(req: GenerateRequest) -> GenerateResponse:
    state = await run_request(
        query=req.query,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        override_tier=req.override_tier,
    )
    if state.get("error") and not state.get("response_text"):
        raise HTTPException(status_code=502, detail=state.get("error"))
    return _to_response(state)


@router.post("/chat", response_model=GenerateResponse, tags=["completion"])
async def chat(req: ChatRequest) -> GenerateResponse:
    state = await run_request(
        messages=[m.model_dump() for m in req.messages],
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        override_tier=req.override_tier,
    )
    if state.get("error") and not state.get("response_text"):
        raise HTTPException(status_code=502, detail=state.get("error"))
    return _to_response(state)


# ---------------- ops endpoints ----------------


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    components: dict[str, str] = {}

    try:
        cache = get_cache()
        stats = await cache.stats()
        components["cache"] = "ok" if "error" not in stats else f"error: {stats['error']}"
    except Exception as e:
        components["cache"] = f"error: {e}"

    try:
        registry = get_registry()
        components["catalog"] = f"ok ({len(registry.tiers())} tiers)"
    except Exception as e:
        components["catalog"] = f"error: {e}"

    status = "ok" if all(v.startswith("ok") for v in components.values()) else "degraded"
    return HealthResponse(status=status, components=components, version=__version__)


@router.get("/metrics", tags=["ops"])
def metrics() -> Response:
    """Prometheus scrape endpoint. Returns latest counters/histograms."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------- helpers ----------------


def _to_response(state) -> GenerateResponse:
    return GenerateResponse(
        request_id=state.get("request_id", ""),
        response=state.get("response_text", ""),
        model_used=state.get("model", ""),
        provider=state.get("provider", ""),
        tier=state.get("tier", ""),
        complexity=state.get("complexity", ""),
        confidence=float(state.get("confidence", 0.0)),
        latency_ms=int(state.get("latency_ms", 0)),
        estimated_cost=float(state.get("estimated_cost_usd", 0.0)),
        cache_hit=bool(state.get("cache_hit", False)),
        fallbacks_used=int(state.get("fallbacks_used", 0)),
        cache_similarity=state.get("cache_similarity"),
    )
