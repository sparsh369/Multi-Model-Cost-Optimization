"""
Provider abstraction.

Every concrete provider (OpenAI, Anthropic, Groq, Mistral, OpenRouter, Ollama)
implements `BaseLLMProvider`. The router only ever talks to this interface,
so swapping providers or adding new ones never touches routing logic.

In practice we use a single `LiteLLMProvider` that delegates to LiteLLM for
all providers, but the interface is kept open so a team can plug in a
custom client (e.g. an internal vLLM cluster) without modification.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal


# ---------- Public DTOs --------------------------------------------------

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(slots=True)
class ChatMessage:
    role: Role
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class ModelSpec:
    """
    A single addressable model. Parsed from `config/models.yaml`.

    `name` is the *internal* friendly identifier (e.g. ``claude-haiku``);
    `model` is the LiteLLM-qualified identifier (e.g. ``anthropic/claude-3-5-haiku-20241022``).
    """

    name: str
    provider: str
    model: str
    cost_per_1m_input: float
    cost_per_1m_output: float
    max_tokens: int = 4096
    timeout_s: int = 60
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, data: dict[str, Any]) -> "ModelSpec":
        return cls(
            name=data["name"],
            provider=data["provider"],
            model=data["model"],
            cost_per_1m_input=float(data.get("cost_per_1m_input", 0.0)),
            cost_per_1m_output=float(data.get("cost_per_1m_output", 0.0)),
            max_tokens=int(data.get("max_tokens", 4096)),
            timeout_s=int(data.get("timeout_s", 60)),
            extra={k: v for k, v in data.items() if k not in {
                "name", "provider", "model", "cost_per_1m_input",
                "cost_per_1m_output", "max_tokens", "timeout_s",
            }},
        )


@dataclass(slots=True)
class LLMResponse:
    """Normalized response shape returned by every provider."""

    content: str
    model: str                  # The actual upstream model used.
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    raw: dict[str, Any] | None = None   # Original provider payload (for debug).


# ---------- Interface ----------------------------------------------------


class BaseLLMProvider(ABC):
    """Abstract interface every concrete provider must implement."""

    name: str  # e.g. "openai", "anthropic"

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
        spec: ModelSpec,
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """One-shot chat completion."""

    @abstractmethod
    async def stream(
        self,
        messages: list[ChatMessage],
        spec: ModelSpec,
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Token-by-token streaming completion."""

    @abstractmethod
    async def embeddings(
        self,
        texts: list[str],
        *,
        model: str,
    ) -> list[list[float]]:
        """Return one embedding vector per input text."""
