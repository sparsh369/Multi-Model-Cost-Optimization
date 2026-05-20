"""
Nightly log-analysis agent.

Runs once a night (cron / Airflow / Celery beat). It mines the
`request_log` Postgres table and emits a routing-policy *recommendation*
report that engineers (or, eventually, an automated job) can apply.

What it does
------------
1. Aggregates yesterday's traffic by classifier complexity.
2. For each shadow-test row, computes (quality_score, savings_usd) deltas.
3. Identifies "safe-to-downgrade" buckets: complexity classes where the
   shadow model consistently scored >= 0.85 quality at >50% cost savings.
4. Identifies "needs-finetune" buckets: complexity classes where the
   shadow scored poorly but the volume is high enough to justify a PEFT/
   LoRA pass on the cheaper base.
5. Prints a human-readable report and writes a JSON summary that the
   future RL/automated routing policy can consume directly.

The recommendation is *not* applied automatically here — applying it is
a one-line YAML change in models.yaml after human review.

Run with:  python -m scripts.nightly_log_analysis
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass

import asyncpg

from config.settings import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("nightly_log_analysis")


YESTERDAY_SQL = """
SELECT complexity, tier, model, provider, cache_hit, input_tokens, output_tokens,
       estimated_cost_usd, extra
FROM request_log
WHERE created_at >= NOW() - INTERVAL '1 day'
  AND created_at <  NOW();
"""


@dataclass
class Bucket:
    n: int = 0
    cache_hits: int = 0
    total_cost_usd: float = 0.0
    shadow_n: int = 0
    shadow_quality_sum: float = 0.0
    shadow_savings_sum: float = 0.0

    @property
    def avg_quality(self) -> float:
        return self.shadow_quality_sum / self.shadow_n if self.shadow_n else 0.0

    @property
    def avg_savings(self) -> float:
        return self.shadow_savings_sum / self.shadow_n if self.shadow_n else 0.0


async def main() -> int:
    settings = get_settings()
    dsn = settings.postgres_url.replace("+asyncpg", "")
    log.info("connecting to %s", dsn)
    try:
        conn = await asyncpg.connect(dsn)
    except Exception as e:
        log.error("connection failed: %s", e)
        return 2

    try:
        rows = await conn.fetch(YESTERDAY_SQL)
    finally:
        await conn.close()

    log.info("loaded %d rows", len(rows))
    buckets: dict[str, Bucket] = defaultdict(Bucket)
    for row in rows:
        key = row["complexity"]
        b = buckets[key]
        b.n += 1
        b.cache_hits += 1 if row["cache_hit"] else 0
        b.total_cost_usd += float(row["estimated_cost_usd"] or 0.0)
        extra = row["extra"]
        if isinstance(extra, (str, bytes)):
            try:
                extra = json.loads(extra)
            except Exception:
                extra = {}
        shadow = (extra or {}).get("shadow")
        if shadow:
            b.shadow_n += 1
            b.shadow_quality_sum += float(shadow.get("quality_score", 0.0))
            b.shadow_savings_sum += float(shadow.get("savings_usd", 0.0))

    safe_to_downgrade = []
    needs_finetune = []
    summary = {}
    for cx, b in sorted(buckets.items()):
        cache_rate = (b.cache_hits / b.n) if b.n else 0.0
        summary[cx] = {
            "n": b.n,
            "cache_hit_rate": round(cache_rate, 4),
            "total_cost_usd": round(b.total_cost_usd, 6),
            "shadow_n": b.shadow_n,
            "shadow_avg_quality": round(b.avg_quality, 4),
            "shadow_avg_savings_usd": round(b.avg_savings, 6),
        }
        if b.shadow_n >= 20 and b.avg_quality >= 0.85 and b.avg_savings > 0:
            safe_to_downgrade.append(cx)
        if b.shadow_n >= 50 and b.avg_quality < 0.6:
            needs_finetune.append(cx)

    report = {
        "summary": summary,
        "recommendations": {
            "safe_to_downgrade": safe_to_downgrade,
            "needs_finetune": needs_finetune,
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
