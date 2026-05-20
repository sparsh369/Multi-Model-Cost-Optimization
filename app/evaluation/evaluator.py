"""
Quality evaluation.

The evaluator scores a `candidate` response against a `reference` response
for the same query, returning a `QualityScore` in [0, 1].

We ship two implementations:
  - LexicalEvaluator   -> cheap, deterministic. ROUGE-ish + length penalty.
  - LLMJudgeEvaluator  -> small judge model rates "candidate vs reference".

The Evaluator interface lets nightly log-analysis use the lexical one for
volume, and weekly audits use the LLM judge for fidelity.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.providers.base import ChatMessage
from app.providers.registry import ProviderRegistry, get_registry


@dataclass(slots=True)
class QualityScore:
    score: float           # 0..1, higher = candidate ~ reference
    method: str            # "lexical" | "llm_judge"
    rationale: str = ""


class Evaluator(ABC):
    @abstractmethod
    async def score(self, query: str, reference: str, candidate: str) -> QualityScore: ...


class LexicalEvaluator(Evaluator):
    """Token-overlap (Jaccard) + length-ratio penalty. Free and deterministic."""

    async def score(self, query: str, reference: str, candidate: str) -> QualityScore:
        ref_tokens = set(_tokenize(reference))
        cand_tokens = set(_tokenize(candidate))
        if not ref_tokens or not cand_tokens:
            return QualityScore(0.0, "lexical", "empty response")
        jaccard = len(ref_tokens & cand_tokens) / max(1, len(ref_tokens | cand_tokens))
        # Length penalty: heavily truncated responses lose.
        len_ratio = min(len(candidate), len(reference)) / max(len(candidate), len(reference), 1)
        score = 0.7 * jaccard + 0.3 * len_ratio
        return QualityScore(
            round(score, 4),
            "lexical",
            f"jaccard={jaccard:.3f} len_ratio={len_ratio:.3f}",
        )


class LLMJudgeEvaluator(Evaluator):
    """
    LLM-as-judge. Uses a `medium` tier model to score the candidate against
    the reference. Output is parsed from a forced "Score: <int 0-10>" line.
    """

    PROMPT = (
        "You are a strict evaluator. Compare a CANDIDATE answer to a REFERENCE "
        "answer for the same question.\n"
        "Return only one line:\n"
        '  Score: <integer 0-10>\n'
        "10 = the candidate fully matches the reference's correctness and depth. "
        "0 = the candidate is wrong or unrelated.\n"
        "Be concise."
    )

    def __init__(self, judge_tier: str = "medium", registry: ProviderRegistry | None = None) -> None:
        self._registry = registry or get_registry()
        self._judge_spec = self._registry.candidates(judge_tier)[0]

    async def score(self, query: str, reference: str, candidate: str) -> QualityScore:
        provider = self._registry.provider_for(self._judge_spec)
        messages = [
            ChatMessage("system", self.PROMPT),
            ChatMessage(
                "user",
                f"QUESTION:\n{query}\n\nREFERENCE:\n{reference}\n\nCANDIDATE:\n{candidate}",
            ),
        ]
        try:
            resp = await provider.generate(messages, self._judge_spec, temperature=0.0, max_tokens=32)
        except Exception as e:  # judge failures shouldn't propagate
            return QualityScore(0.0, "llm_judge", f"judge_error: {e}")
        score_int = _parse_score(resp.content)
        return QualityScore(
            round(score_int / 10.0, 4),
            "llm_judge",
            f"raw='{resp.content.strip()[:120]}'",
        )


# -------------------- helpers ----------------------


def _tokenize(text: str) -> list[str]:
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if t]


def _parse_score(raw: str) -> int:
    for line in raw.splitlines():
        line = line.strip().lower()
        if line.startswith("score:"):
            try:
                return max(0, min(10, int(line.split(":", 1)[1].strip().split()[0])))
            except (ValueError, IndexError):
                continue
    return 0
