"""
LangGraph orchestration.

       ┌───────────┐
       │  input    │
       └─────┬─────┘
             ▼
       ┌───────────┐
       │ classifier│
       └─────┬─────┘
             ▼
       ┌───────────┐    cache hit
       │   cache   │──────────────────┐
       └─────┬─────┘                  │
             │ miss                    │
             ▼                         │
       ┌───────────┐                   │
       │  router   │                   │
       └─────┬─────┘                   │
             ▼                         │
       ┌───────────┐                   │
       │ evaluation│  (shadow)         │
       └─────┬─────┘                   │
             ▼                         │
       ┌───────────┐ ◄─────────────────┘
       │  logging  │
       └─────┬─────┘
             ▼
            END

The graph is modular: nodes are plain async functions, each operating on
`OptimizerState`. New nodes (e.g. PII redaction, prompt rewriting, RL
ranking) drop in without changing existing nodes.
"""
from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.cache import CacheEntry, SemanticCache, get_cache
from app.classifiers import Classification, Complexity, RuleBasedClassifier
from app.evaluation.shadow import ShadowTester, get_shadow_tester
from app.logging.metrics import MetricsSink, RequestRecord, get_metrics
from app.orchestration.state import OptimizerState
from app.providers.base import ChatMessage
from app.router.engine import RoutingEngine, get_router
from app.router.policy import RoutingPolicy, get_policy
from app.utils.ids import new_request_id

log = logging.getLogger(__name__)


# ---------------------------- node functions ----------------------------


async def node_input(state: OptimizerState) -> OptimizerState:
    """Normalise input: ensure request_id and that messages/query are coherent."""
    if not state.get("request_id"):
        state["request_id"] = new_request_id()
    messages = state.get("messages") or []
    if not messages and state.get("query"):
        messages = [{"role": "user", "content": state["query"]}]
        state["messages"] = messages
    if not state.get("query") and messages:
        state["query"] = messages[-1].get("content", "")
    state.setdefault("temperature", 0.2)
    state.setdefault("max_tokens", None)
    state.setdefault("override_tier", None)
    state.setdefault("cache_hit", False)
    state.setdefault("routing_attempts", [])
    state.setdefault("fallbacks_used", 0)
    return state


async def node_classifier(state: OptimizerState) -> OptimizerState:
    classifier = RuleBasedClassifier()
    history = [m["content"] for m in state.get("messages", [])[:-1]]
    result: Classification = await classifier.classify(state.get("query", ""), history=history)
    state["complexity"] = result.complexity.value
    state["confidence"] = result.confidence
    state["classifier_reason"] = result.reason
    state["classifier_signals"] = dict(result.signals or {})
    return state


async def node_cache(
    state: OptimizerState,
    *,
    cache: SemanticCache | None = None,
) -> OptimizerState:
    cache = cache or get_cache()
    hit = await cache.lookup(state.get("query", ""))
    if hit is None:
        state["cache_hit"] = False
        state["cache_similarity"] = None
        return state
    entry, sim = hit
    state["cache_hit"] = True
    state["cache_similarity"] = sim
    state["cache_entry_model"] = entry.model
    state["response_text"] = entry.response
    state["model"] = entry.model
    state["provider"] = entry.provider
    state["tier"] = entry.tier
    state["input_tokens"] = 0
    state["output_tokens"] = 0
    state["latency_ms"] = 0
    state["estimated_cost_usd"] = 0.0
    return state


async def node_router(
    state: OptimizerState,
    *,
    router: RoutingEngine | None = None,
    policy: RoutingPolicy | None = None,
) -> OptimizerState:
    router = router or get_router()
    policy = policy or get_policy()

    complexity = Complexity(state.get("complexity", "MEDIUM"))
    tier = policy.tier_for(complexity, override_tier=state.get("override_tier"))

    messages = [ChatMessage(m["role"], m["content"]) for m in state.get("messages", [])]
    t0 = time.perf_counter()
    try:
        result = await router.route(
            messages,
            tier=tier,
            temperature=state.get("temperature", 0.2),
            max_tokens=state.get("max_tokens"),
        )
    except Exception as e:
        state["error"] = f"routing_failed: {e}"
        state["tier"] = tier
        state["model"] = ""
        state["provider"] = ""
        state["response_text"] = ""
        state["input_tokens"] = 0
        state["output_tokens"] = 0
        state["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        state["estimated_cost_usd"] = 0.0
        return state

    state["tier"] = result.tier
    state["model"] = result.model_spec.name
    state["provider"] = result.model_spec.provider
    state["response_text"] = result.response.content
    state["input_tokens"] = result.response.input_tokens
    state["output_tokens"] = result.response.output_tokens
    state["latency_ms"] = result.response.latency_ms
    state["estimated_cost_usd"] = result.estimated_cost_usd
    state["fallbacks_used"] = result.fallbacks_used
    state["routing_attempts"] = result.attempts
    return state


async def node_evaluation(
    state: OptimizerState,
    *,
    shadow: ShadowTester | None = None,
) -> OptimizerState:
    """Optional shadow downgrade test. Strictly non-blocking semantics."""
    if state.get("cache_hit") or state.get("error"):
        return state
    shadow = shadow or get_shadow_tester()
    if not shadow.enabled:
        return state

    messages = [ChatMessage(m["role"], m["content"]) for m in state.get("messages", [])]
    from app.providers.base import LLMResponse  # local to avoid import cycle in TypedDict

    fake_primary = LLMResponse(
        content=state.get("response_text", ""),
        model=state.get("model", ""),
        provider=state.get("provider", ""),
        input_tokens=state.get("input_tokens", 0),
        output_tokens=state.get("output_tokens", 0),
        latency_ms=state.get("latency_ms", 0),
    )
    result = await shadow.maybe_run(
        messages=messages,
        primary_tier=state.get("tier", ""),
        primary_response=fake_primary,
        primary_model=state.get("model", ""),
    )
    if result is not None:
        state["shadow"] = {
            "shadow_tier": result.shadow_tier,
            "shadow_model": result.shadow_model,
            "quality_score": result.quality.score,
            "quality_method": result.quality.method,
            "primary_cost_usd": result.primary_cost_usd,
            "shadow_cost_usd": result.shadow_cost_usd,
            "savings_usd": round(result.primary_cost_usd - result.shadow_cost_usd, 6),
        }
    return state


async def node_logging(
    state: OptimizerState,
    *,
    metrics: MetricsSink | None = None,
    cache: SemanticCache | None = None,
) -> OptimizerState:
    """Persist metrics + warm the cache with a fresh, non-error response."""
    metrics = metrics or get_metrics()
    cache = cache or get_cache()

    extra: dict[str, Any] = {
        "classifier_reason": state.get("classifier_reason"),
        "classifier_signals": state.get("classifier_signals"),
        "routing_attempts": state.get("routing_attempts"),
        "shadow": state.get("shadow"),
        "cache_similarity": state.get("cache_similarity"),
    }
    rec = RequestRecord(
        request_id=state.get("request_id", ""),
        query=state.get("query", ""),
        complexity=state.get("complexity", "UNKNOWN"),
        confidence=float(state.get("confidence", 0.0)),
        tier=state.get("tier", "unknown"),
        model=state.get("model", "unknown"),
        provider=state.get("provider", "unknown"),
        cache_hit=bool(state.get("cache_hit", False)),
        input_tokens=int(state.get("input_tokens", 0)),
        output_tokens=int(state.get("output_tokens", 0)),
        latency_ms=int(state.get("latency_ms", 0)),
        estimated_cost_usd=float(state.get("estimated_cost_usd", 0.0)),
        fallbacks_used=int(state.get("fallbacks_used", 0)),
        error=state.get("error"),
        extra=extra,
    )
    await metrics.record(rec)

    # Warm the cache only on a fresh, non-error response that isn't already a hit.
    if not state.get("cache_hit") and not state.get("error") and state.get("response_text"):
        entry = CacheEntry(
            query=state.get("query", ""),
            response=state.get("response_text", ""),
            model=state.get("model", ""),
            provider=state.get("provider", ""),
            tier=state.get("tier", ""),
            embedding=[],     # cache.store() will fill this
            estimated_cost_usd=float(state.get("estimated_cost_usd", 0.0)),
            metadata={"request_id": state.get("request_id")},
        )
        await cache.store(state.get("query", ""), entry)

    return state


# ---------------------------- graph wiring ----------------------------


def _route_after_cache(state: OptimizerState) -> str:
    return "logging" if state.get("cache_hit") else "router"


def build_graph() -> Any:
    """Compose the workflow. Pure factory — called once at startup."""
    sg: StateGraph = StateGraph(OptimizerState)
    sg.add_node("input", node_input)
    sg.add_node("classifier", node_classifier)
    sg.add_node("cache", node_cache)
    sg.add_node("router", node_router)
    sg.add_node("evaluation", node_evaluation)
    sg.add_node("logging", node_logging)

    sg.add_edge(START, "input")
    sg.add_edge("input", "classifier")
    sg.add_edge("classifier", "cache")
    sg.add_conditional_edges("cache", _route_after_cache, {"router": "router", "logging": "logging"})
    sg.add_edge("router", "evaluation")
    sg.add_edge("evaluation", "logging")
    sg.add_edge("logging", END)
    return sg.compile()


@lru_cache(maxsize=1)
def get_graph() -> Any:
    return build_graph()


async def run_request(
    *,
    query: str | None = None,
    messages: list[dict[str, str]] | None = None,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    override_tier: str | None = None,
) -> OptimizerState:
    """Public entry point: build a state, run the graph, return final state."""
    graph = get_graph()
    initial: OptimizerState = {
        "query": query or "",
        "messages": messages or [],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "override_tier": override_tier,
    }
    final: OptimizerState = await graph.ainvoke(initial)
    return final
