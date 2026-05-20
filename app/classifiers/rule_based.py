"""
Rule-based query complexity classifier.

Signals we look at (cheap, deterministic):

  * Token / character length              -> longer => more complex
  * Presence of code fences / function defs
  * Presence of reasoning / planning keywords
  * Multi-step / agentic indicators ("then", "after that", "step by step")
  * Math / equation density
  * Question-answer triviality (greetings, FAQ-shaped, single short clause)

Each signal contributes points to a tier score. The highest-scoring
bucket wins. Confidence is the margin between the winner and runner-up,
normalised to [0,1].

The heuristic is intentionally simple: it is fast, free, and explains
itself in the `reason` field. When we eventually train an ML classifier
on real traffic, it slots in behind the same `BaseClassifier` interface
without changing routing.
"""
from __future__ import annotations

import re

from app.classifiers.base import BaseClassifier, Classification, Complexity

# ----- compiled patterns (module-level for speed) ------------------------
CODE_FENCE = re.compile(r"```[\w]*\n")
INLINE_CODE = re.compile(r"`[^`\n]+`")
FUNCTION_DEF = re.compile(r"\b(def|class|function|async\s+def|fn|public\s+\w+)\s+\w+\s*\(")
SQL_HINT = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|JOIN|GROUP\s+BY|ORDER\s+BY)\b", re.IGNORECASE)
MATH_HINT = re.compile(r"[=∑∫√≈≠≤≥]|\\frac|\\sum|\\int")

REASONING_TOKENS = (
    "why", "explain", "analyze", "compare", "trade-off", "tradeoffs",
    "design", "architecture", "optimize", "refactor", "debug", "diagnose",
    "root cause", "step by step", "reason about",
)
AGENTIC_TOKENS = (
    "plan and execute", "multi-step", "autonomous", "first .* then", "after that",
    "for each", "iterate over", "agent", "workflow", "tool use", "use the tools",
    "fetch .* then", "loop through",
)
TRIVIAL_TOKENS = (
    "hello", "hi ", "hey", "thanks", "thank you", "good morning", "good night",
    "summarize", "tl;dr", "tldr", "what is", "define", "translate",
)


class RuleBasedClassifier(BaseClassifier):
    """Deterministic classifier with explainable signals."""

    def __init__(
        self,
        *,
        low_max_chars: int = 200,
        medium_max_chars: int = 1200,
    ) -> None:
        self._low_max_chars = low_max_chars
        self._medium_max_chars = medium_max_chars

    async def classify(self, query: str, history: list[str] | None = None) -> Classification:
        q = (query or "").strip()
        if not q:
            return Classification(Complexity.LOW, 1.0, "empty query", {"len": 0})

        lower = q.lower()
        n_chars = len(q)

        has_code = bool(CODE_FENCE.search(q) or FUNCTION_DEF.search(q) or len(INLINE_CODE.findall(q)) >= 2)
        has_sql = bool(SQL_HINT.search(q))
        has_math = bool(MATH_HINT.search(q))
        n_reasoning = sum(1 for kw in REASONING_TOKENS if kw in lower)
        n_agentic = sum(1 for kw in AGENTIC_TOKENS if re.search(kw, lower))
        n_trivial = sum(1 for kw in TRIVIAL_TOKENS if kw in lower)
        n_sentences = q.count(".") + q.count("?") + q.count("!")

        # ---- score each tier ----
        scores = {
            Complexity.LOW: 0.0,
            Complexity.MEDIUM: 0.0,
            Complexity.HIGH: 0.0,
            Complexity.AGENTIC: 0.0,
        }

        # Length-based prior.
        if n_chars <= self._low_max_chars:
            scores[Complexity.LOW] += 2.0
        elif n_chars <= self._medium_max_chars:
            scores[Complexity.MEDIUM] += 2.0
        else:
            scores[Complexity.HIGH] += 2.0

        # Trivial signals dominate short queries.
        if n_trivial and n_chars <= 300:
            scores[Complexity.LOW] += 2.5

        # Structured tasks -> medium.
        if has_sql:
            scores[Complexity.MEDIUM] += 2.0
        if has_code and not has_sql:
            scores[Complexity.HIGH] += 1.5

        # Reasoning intent pushes higher.
        if n_reasoning >= 1:
            scores[Complexity.HIGH] += 1.0 + 0.5 * n_reasoning
        if has_math:
            scores[Complexity.HIGH] += 1.0

        # Agentic indicators.
        if n_agentic >= 1:
            scores[Complexity.AGENTIC] += 2.0 + 0.5 * n_agentic
        # Multi-sentence + reasoning => often agentic.
        if n_sentences >= 4 and n_reasoning >= 2:
            scores[Complexity.AGENTIC] += 1.0

        # Long history implies an ongoing complex thread.
        if history and len(history) >= 6:
            scores[Complexity.HIGH] += 0.5

        winner, runner_up = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
        winner_tier, winner_score = winner
        gap = winner_score - runner_up[1]
        confidence = max(0.0, min(1.0, gap / 3.0))

        reason = (
            f"len={n_chars}, code={int(has_code)}, sql={int(has_sql)}, "
            f"math={int(has_math)}, reasoning_hits={n_reasoning}, "
            f"agentic_hits={n_agentic}, trivial_hits={n_trivial}"
        )

        return Classification(
            complexity=winner_tier,
            confidence=confidence,
            reason=reason,
            signals={
                "len": n_chars,
                "has_code": has_code,
                "has_sql": has_sql,
                "has_math": has_math,
                "reasoning_hits": n_reasoning,
                "agentic_hits": n_agentic,
                "trivial_hits": n_trivial,
                "sentences": n_sentences,
            },
        )
