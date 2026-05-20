"""
How another FastAPI service integrates with the optimization gateway.

Drop this into any service. Application code never imports an LLM SDK
directly — it imports `OptimizedLLM` and the gateway picks the cheapest
viable model behind the scenes.
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from app.sdk import OptimizedLLM

llm = OptimizedLLM(base_url="http://router-api:8000", timeout=60.0)

app = FastAPI(title="Sample downstream service")


class AskBody(BaseModel):
    question: str


@app.post("/ask")
async def ask(body: AskBody) -> dict:
    r = await llm.agenerate(body.question)
    return {
        "answer": r.response,
        "_routing": {
            "model": r.model_used,
            "tier": r.tier,
            "complexity": r.complexity,
            "cost_usd": r.estimated_cost,
            "cache_hit": r.cache_hit,
        },
    }
