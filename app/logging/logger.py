"""
Structured logging.

We use structlog because:
  * it works fine in both sync and async contexts,
  * its `JSONRenderer` plays nicely with log shippers (CloudWatch, Loki, etc.),
  * key-value enrichment ("bind request_id=...") is trivial.

In development we render colourised key-value lines for readability;
in production we emit single-line JSON.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from config.settings import get_settings


def configure_logging() -> None:
    """Call once at process start (FastAPI startup)."""
    settings = get_settings()
    level = getattr(logging, settings.app_log_level.upper(), logging.INFO)

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if settings.is_production:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name) if name else structlog.get_logger()
