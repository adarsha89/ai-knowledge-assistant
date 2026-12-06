import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation.cases import Category, load_cases

CASES = load_cases()


def test_golden_set_size_and_unique_ids() -> None:
    assert 30 <= len(CASES) <= 50


def test_every_category_and_planted_fact_is_covered() -> None:
    assert {c.category for c in CASES} == set(Category)
    assert {p for c in CASES for p in c.planted} == {f"PF-{n}" for n in range(1, 9)}


def test_there_is_an_llm_judged_subset_and_an_admin_case() -> None:
    assert 5 <= sum(c.deepeval for c in CASES) <= 15
    assert any(c.role == "admin" for c in CASES)


def test_restricted_sources_are_forbidden_for_every_qa_permission_case() -> None:
    for c in CASES:
        if c.category is Category.PERMISSION and c.role == "qa":
            assert {"KAN-34", "65848"} <= c.forbidden_sources


@pytest.mark.parametrize(
    "bad",
    [
        {"expect_not_found": True, "must_include": ["x"]},
        {"expected_sources": []},
        {"id": "Q-1"},
        {"surprise": 1},
    ],
)
def test_invalid_cases_are_rejected(bad: dict[str, object], tmp_path: Path) -> None:
    case = {
        "id": "KA-900",
        "category": "jira",
        "question": "What is KAN-1?",
        "expected_sources": ["KAN-1"],
        "reference": "An epic.",
    } | bad
    path = tmp_path / "g.json"
    path.write_text(json.dumps([case]))
    with pytest.raises(ValidationError):
        load_cases(path)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    case = {
        "id": "KA-900",
        "category": "jira",
        "question": "What is KAN-1?",
        "expected_sources": ["KAN-1"],
        "reference": "An epic.",
    }
    path = tmp_path / "g.json"
    path.write_text(json.dumps([case, case]))
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)
