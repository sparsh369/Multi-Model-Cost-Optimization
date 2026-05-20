"""Classifier behaviour against the golden dataset."""
from __future__ import annotations

import pytest

from app.classifiers import Complexity, RuleBasedClassifier


# Ordered low -> agentic so we can do "at least as complex as" comparisons.
ORDER = {Complexity.LOW: 0, Complexity.MEDIUM: 1, Complexity.HIGH: 2, Complexity.AGENTIC: 3}


@pytest.mark.asyncio
async def test_empty_query_is_low():
    c = RuleBasedClassifier()
    res = await c.classify("")
    assert res.complexity == Complexity.LOW
    assert res.confidence == 1.0


@pytest.mark.asyncio
async def test_golden_dataset_no_downgrade(golden_dataset):
    """
    The classifier should never *downgrade* below the labelled expectation
    — upgrades are acceptable (some queries are ambiguous).
    """
    c = RuleBasedClassifier()
    wrong = []
    for sample in golden_dataset:
        res = await c.classify(sample["query"])
        expected = Complexity(sample["expected_complexity"])
        if ORDER[res.complexity] < ORDER[expected]:
            wrong.append((sample["id"], expected.value, res.complexity.value, res.reason))
    assert not wrong, f"Downgrades on {len(wrong)} samples: {wrong[:3]}"


@pytest.mark.asyncio
async def test_agentic_signals_promote():
    c = RuleBasedClassifier()
    q = "First plan the migration, then iterate over each table and produce a script."
    res = await c.classify(q)
    assert res.complexity == Complexity.AGENTIC


@pytest.mark.asyncio
async def test_code_block_promotes_to_high():
    c = RuleBasedClassifier()
    q = "Debug this:\n```python\ndef foo(x):\n  return x/0\n```\nExplain why it fails."
    res = await c.classify(q)
    assert res.complexity == Complexity.HIGH
