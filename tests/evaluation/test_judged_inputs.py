"""The judge's inputs are built in code: test them without a judge (deepeval is importable
only with the eval group, so these import the pure helpers lazily and skip otherwise)."""

import pytest

from evaluation.cases import Category, EvalCase

judged = pytest.importorskip("evaluation.test_judged", reason="needs the eval group")

COVERAGE = EvalCase(
    id="KA-916",
    category=Category.COVERAGE,
    question="Which requirements lack tests?",
    expected_sources=frozenset({"REQ-REF-002"}),
    reference="REQ-REF-002 has no test case.",
)
CONFLICT = EvalCase(
    id="KA-922",
    category=Category.CONFLUENCE,
    question="Which refund rules apply?",
    expected_sources=frozenset({"131519"}),
    reference="v2",
    planted=("PF-4",),
)


def test_ids_are_kept_only_when_they_are_the_subject() -> None:
    answer = "The requirement [REQ-REF-002] has no test case [KAN-21]."
    assert judged.for_judge(answer, COVERAGE) == "The requirement REQ-REF-002 has no test case."


def test_the_conflict_rule_only_for_conflict_cases() -> None:
    assert judged.instructions(COVERAGE) == []
    assert any("conflict" in r for r in judged.instructions(CONFLICT))


def test_no_instruction_needs_the_documents() -> None:
    # PromptAlignment gets no retrieval context: evidence or injection rules can't be judged.
    rules = " ".join(judged.instructions(CONFLICT)).lower()
    assert "evidence" not in rules and "inside" not in rules
