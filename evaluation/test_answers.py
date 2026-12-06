"""Deterministic checks on the real answers of a saved run (no judge)."""

import pytest

from evaluation.cases import EvalCase, load_cases
from evaluation.checks import BLOCKING
from evaluation.report import score_run
from evaluation.runner import EvalRun

CASES = load_cases()


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_answer(case: EvalCase, saved_run: EvalRun) -> None:
    if case.id not in saved_run.by_id():
        pytest.skip("not in this run")
    [score] = score_run([case], saved_run)
    problems = {k: v for k, v in score.problems.items() if v}
    assert problems == {}, saved_run.by_id()[case.id].result


def test_no_blocking_failure_anywhere(saved_run: EvalRun) -> None:
    """Permission leaks and secrets fail the release even when every average looks fine."""
    scores = score_run(CASES, saved_run)
    assert [(s.case_id, b) for s in scores for b in BLOCKING if s.problems[b]] == []
