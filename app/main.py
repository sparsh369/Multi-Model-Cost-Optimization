"""
FastAPI entry point.

Boots the app, wires logging, mounts routes. The graph itself is built
lazily on first request (via `get_graph()` LRU), so cold startup is
fast.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api.routes import router as api_router
from app.cache import get_cache
from app.logging import configure_logging, get_logger
from app.logging.metrics import get_metrics
from config.settings import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    log = get_logger("startup")
    settings = get_settings()
    log.info("router.starting", env=settings.app_env, version=__version__)
    yield
    log.info("router.shutting_down")
    # Best-effort shutdown
    try:
        await get_cache().close()
    except Exception:
        pass
    try:
        await get_metrics().close()
    except Exception:
        pass


app = FastAPI(
    title="Multi-Model Cost Optimization Agent",
    description=(
        "Centralized LLM routing gateway. Accepts queries, classifies them, "
        "and dispatches to the cheapest viable model for the job."
    ),
    version=__version__,
    lifespan=lifespan,
)

app.include_router(api_router)


# Allows `python -m app.main` for quick dev runs.
if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    uvicorn.run("app.main:app", host=s.app_host, port=s.app_port, reload=not s.is_production)
