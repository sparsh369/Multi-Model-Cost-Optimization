"""
Request metrics.

We expose two surfaces:

  * Prometheus counters / histograms via `prometheus-client` — scraped at
    `/metrics` by ops tooling.
  * A `MetricsSink.record()` async hook that persists structured request
    rows to Postgres for the nightly log-analysis agent to mine.

Both are best-effort: a failure inside this module never breaks a user
request. We swallow exceptions and log them.

The Postgres persistence is intentionally written via asyncpg directly
(no ORM) — this is a tight hot-path write. The table is auto-created
on first use via `ensure_schema()`.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any

import asyncpg
from prometheus_client import Counter, Histogram

from config.settings import get_settings

log = logging.getLogger(__name__)


# -------- Prometheus instruments ----------------------------------------
REQUESTS_TOTAL = Counter(
    "router_requests_total",
    "Total routed requests",
    labelnames=("tier", "model", "provider", "cache_hit"),
)
REQUEST_LATENCY = Histogram(
    "router_request_latency_seconds",
    "End-to-end request latency",
    labelnames=("tier", "model"),
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120),
)
REQUEST_COST_USD = Counter(
    "router_request_cost_usd_total",
    "Estimated USD spend per request",
    labelnames=("tier", "model", "provider"),
)
PROVIDER_ERRORS = Counter(
    "router_provider_errors_total",
    "Provider errors observed",
    labelnames=("provider", "model", "kind"),
)
CACHE_HITS = Counter("router_cache_hits_total", "Semantic cache hits")
CACHE_MISSES = Counter("router_cache_misses_total", "Semantic cache misses")


# -------- Persistent record ---------------------------------------------


@dataclass(slots=True)
class RequestRecord:
    """One row per routed request. Persisted to Postgres for offline analysis."""

    request_id: str
    query: str
    complexity: str
    confidence: float
    tier: str
    model: str
    provider: str
    cache_hit: bool
    input_tokens: int
    output_tokens: int
    latency_ms: int
    estimated_cost_usd: float
    fallbacks_used: int
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# -------- Sink -----------------------------------------------------------


CREATE_SQL = """
CREATE TABLE IF NOT EXISTS request_log (
    id              BIGSERIAL PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    request_id      TEXT NOT NULL,
    query           TEXT NOT NULL,
    complexity      TEXT NOT NULL,
    confidence      REAL NOT NULL,
    tier            TEXT NOT NULL,
    model           TEXT NOT NULL,
    provider        TEXT NOT NULL,
    cache_hit       BOOLEAN NOT NULL,
    input_tokens    INT NOT NULL,
    output_tokens   INT NOT NULL,
    latency_ms      INT NOT NULL,
    estimated_cost_usd  DOUBLE PRECISION NOT NULL,
    fallbacks_used  INT NOT NULL DEFAULT 0,
    error           TEXT,
    extra           JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS request_log_created_at_idx ON request_log(created_at DESC);
CREATE INDEX IF NOT EXISTS request_log_tier_idx       ON request_log(tier);
"""

INSERT_SQL = """
INSERT INTO request_log (
    request_id, query, complexity, confidence, tier, model, provider,
    cache_hit, input_tokens, output_tokens, latency_ms,
    estimated_cost_usd, fallbacks_used, error, extra
) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15::jsonb);
"""


class MetricsSink:
    """Sink for structured request metrics. Writes to Postgres + Prometheus."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._pool: asyncpg.Pool | None = None
        self._schema_ready: bool = False

    async def _ensure_pool(self) -> asyncpg.Pool | None:
        if self._pool is not None:
            return self._pool
        # asyncpg wants the raw URL without the `+asyncpg` driver suffix.
        dsn = self._settings.postgres_url.replace("+asyncpg", "")
        try:
            self._pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4)
        except Exception as e:
            log.warning("metrics: postgres pool init failed (continuing without persistence): %s", e)
            return None
        if not self._schema_ready:
            try:
                async with self._pool.acquire() as conn:
                    await conn.execute(CREATE_SQL)
                self._schema_ready = True
            except Exception as e:
                log.warning("metrics: schema ensure failed: %s", e)
        return self._pool

    # ------------------------------------------------------------------

    def observe_prometheus(self, rec: RequestRecord) -> None:
        try:
            labels = (rec.tier, rec.model, rec.provider, str(rec.cache_hit).lower())
            REQUESTS_TOTAL.labels(*labels).inc()
            REQUEST_LATENCY.labels(rec.tier, rec.model).observe(rec.latency_ms / 1000.0)
            REQUEST_COST_USD.labels(rec.tier, rec.model, rec.provider).inc(rec.estimated_cost_usd)
            if rec.cache_hit:
                CACHE_HITS.inc()
            else:
                CACHE_MISSES.inc()
            if rec.error:
                PROVIDER_ERRORS.labels(rec.provider, rec.model, "exception").inc()
        except Exception as e:
            log.debug("prometheus emit failed: %s", e)

    async def record(self, rec: RequestRecord) -> None:
        """Persist one record. Best-effort: never raises."""
        self.observe_prometheus(rec)
        pool = await self._ensure_pool()
        if pool is None:
            return
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    INSERT_SQL,
                    rec.request_id, rec.query, rec.complexity, rec.confidence,
                    rec.tier, rec.model, rec.provider, rec.cache_hit,
                    rec.input_tokens, rec.output_tokens, rec.latency_ms,
                    rec.estimated_cost_usd, rec.fallbacks_used, rec.error,
                    json.dumps(rec.extra or {}),
                )
        except Exception as e:
            log.warning("metrics: insert failed (non-fatal): %s", e)

    async def close(self) -> None:
        if self._pool is not None:
            try:
                await self._pool.close()
            except Exception:
                pass


@lru_cache(maxsize=1)
def get_metrics() -> MetricsSink:
    return MetricsSink()
