"""
Idempotently create the `request_log` table in Postgres.

Useful for local dev and as a sanity check in CI before the first
request hits the gateway. In production the metrics sink will
auto-create the schema on first write, so this is optional.

Run with:  python -m scripts.init_db
"""
from __future__ import annotations

import asyncio
import logging
import sys

import asyncpg

from app.logging.metrics import CREATE_SQL
from config.settings import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("init_db")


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
        await conn.execute(CREATE_SQL)
        log.info("schema ensured")
    finally:
        await conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
