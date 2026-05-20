"""
Classifier interface.

A classifier turns a (user_query, optional history) tuple into a
`Classification` object: a discrete `Complexity` bucket plus a
confidence score and a brief reason. The router consumes this output.

Two implementations ship today:
  - RuleBasedClassifier  -> deterministic heuristics, zero cost, default.
  - (extension point)    -> drop in an ML/LLM classifier later by
                            implementing this interface.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class Complexity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    AGENTIC = "AGENTIC"


@dataclass(slots=True)
class Classification:
    complexity: Complexity
    confidence: float                 # 0..1
    reason: str                       # short human-readable trace
    signals: dict[str, float | int | bool] | None = None


class BaseClassifier(ABC):
    @abstractmethod
    async def classify(self, query: str, history: list[str] | None = None) -> Classification: ...
