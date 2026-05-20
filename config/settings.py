"""
Application settings.

All configuration is loaded from environment variables (via .env in dev)
and from `config/models.yaml` for the model catalog. Nothing should be
hardcoded outside of these two sources.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
MODELS_YAML = CONFIG_DIR / "models.yaml"


class Settings(BaseSettings):
    """Strongly-typed application settings sourced from env / .env."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------- App ----------
    app_name: str = "multi-model-router"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_log_level: str = "INFO"

    # ---------- Provider keys (LiteLLM reads these directly) ----------
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    groq_api_key: str | None = None
    mistral_api_key: str | None = None
    openrouter_api_key: str | None = None
    together_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    # ---------- Redis ----------
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 86_400
    cache_similarity_threshold: float = 0.93
    cache_enabled: bool = True

    # ---------- Postgres ----------
    postgres_url: str = "postgresql+asyncpg://router:router@localhost:5432/router"
    postgres_sync_url: str = "postgresql://router:router@localhost:5432/router"

    # ---------- Routing ----------
    routing_default_tier: str = "medium"
    routing_max_retries: int = 2
    routing_request_timeout_s: int = 60

    # ---------- Shadow / evaluation ----------
    shadow_enabled: bool = False
    shadow_sample_rate: float = 0.05

    # ---------- Observability ----------
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # ---------- Embeddings ----------
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor — call this everywhere instead of instantiating."""
    return Settings()


@lru_cache(maxsize=1)
def get_model_catalog() -> dict[str, Any]:
    """Load and cache `config/models.yaml`. Returns the parsed dict."""
    if not MODELS_YAML.exists():
        raise FileNotFoundError(f"Model catalog not found at {MODELS_YAML}")
    with MODELS_YAML.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def reload_model_catalog() -> dict[str, Any]:
    """Bust the cache and reload — useful for hot-reload during dev."""
    get_model_catalog.cache_clear()
    return get_model_catalog()
