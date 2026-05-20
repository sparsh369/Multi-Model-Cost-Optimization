"""
Smoke test the gateway end-to-end.

Hits a running gateway with a small variety of queries and prints a
table of:
  query | complexity | tier | model | cost | latency

Run with:
    python -m scripts.smoke_test                # against http://localhost:8000
    python -m scripts.smoke_test http://router.internal:8000
"""
from __future__ import annotations

import asyncio
import sys

import httpx

QUERIES = [
    ("Hello!",                                       None),
    ("Summarize: cats are small carnivorous mammals.", None),
    ("Write a SQL query for top-10 customers by revenue.", None),
    ("Debug:\n```python\ndef f(x): return x/0\n```\nWhy does it fail?", None),
    ("First list the tables, then for each table produce a migration script.", None),
]


async def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    print(f"{'query':<60} | {'complexity':<10} | {'tier':<8} | {'model':<22} | {'cost':<10} | {'ms':<6} | cache")
    print("-" * 130)
    async with httpx.AsyncClient(timeout=120) as client:
        for q, override in QUERIES:
            payload = {"query": q, "override_tier": override}
            try:
                r = await client.post(f"{base}/generate", json=payload)
                r.raise_for_status()
                d = r.json()
                print(
                    f"{q[:58]:<60} | {d['complexity']:<10} | {d['tier']:<8} | "
                    f"{d['model_used']:<22} | {d['estimated_cost']:<10.6f} | "
                    f"{d['latency_ms']:<6} | {d['cache_hit']}"
                )
            except Exception as e:
                print(f"{q[:58]:<60} | ERROR: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
