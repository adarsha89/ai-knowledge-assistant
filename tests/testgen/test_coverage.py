from collections.abc import Sequence
from datetime import date
from typing import Literal

import pytest

from app.config import PROJECT_ROOT
from app.domain.corpus import Access, ManualTestCase, Module, Requirement, RequirementDoc
from app.domain.permissions import Role
from app.ingestion.loaders.requirements import read_requirements
from app.ingestion.loaders.test_cases import read_test_cases
from app.testgen.coverage import RequirementCatalog, compare, cosine_similarity
from app.testgen.models import CoverageStatus, Scenario

KNOWLEDGE = PROJECT_ROOT / "knowledge"
REQ = Requirement(
    id="REQ-REF-001",
    title="Refund window",
    jira=["KAN-20"],
    priority="high",
    body="## REQ-REF-001 Refund window: 30 days",
)


def case(
    case_id: str, status: Literal["ready", "draft", "obsolete"] = "ready", tag: str | None = None
) -> ManualTestCase:
    return ManualTestCase(
        id=case_id,
        title=f"title {case_id}",
        requirement_ids=["REQ-REF-001"],
        module=Module.REFUNDS,
        priority="high",
        steps=["step one"],
        expected_result="it works",
        automation_tag=tag,
        status=status,
        updated_at=date(2026, 11, 1),
    )


def scenario(title: str) -> Scenario:
    return Scenario(
        title=title,
        requirement_ids=["REQ-REF-001"],
        type="negative",
        priority="high",
        given="an order",
        when="a refund",
        then="a 422",
    )


def fixed(matrix: list[list[float]]):  # type: ignore[no-untyped-def]
    def similarity(rows: Sequence[str], cols: Sequence[str]) -> list[list[float]]:
        assert len(rows) == len(matrix) and all(len(r) == len(cols) for r in matrix)
        return matrix

    return similarity


def test_the_real_corpus_has_one_requirement_without_tests() -> None:
    catalog = RequirementCatalog(
        read_requirements(KNOWLEDGE / "requirements"),
        read_test_cases(KNOWLEDGE / "tests" / "test_cases.csv"),
    )
    uncovered = [
        r.requirement_id for r in catalog.overview(Role.QA) if r.status is CoverageStatus.UNCOVERED
    ]
    assert uncovered == ["REQ-REF-002"]  # PF-1
    auth = next(r for r in catalog.overview(Role.QA) if r.requirement_id == "REQ-AUTH-001")
    assert auth.automated_cases == ["TC-AUTH-001"]


@pytest.mark.parametrize(
    ("matrix", "status", "covered_by", "unmatched"),
    [
        ([[0.97, 0.80], [0.70, 0.96]], CoverageStatus.COVERED, ["TC-REF-101", "TC-REF-102"], []),
        ([[0.97, 0.80], [0.90, 0.94]], CoverageStatus.PARTLY, ["TC-REF-101", None], ["TC-REF-102"]),
        (
            [[0.50, 0.60], [0.40, 0.30]],
            CoverageStatus.PARTLY,
            [None, None],
            ["TC-REF-101", "TC-REF-102"],
        ),
    ],
)
def test_scenarios_are_matched_at_the_threshold(
    matrix: list[list[float]],
    status: CoverageStatus,
    covered_by: list[str | None],
    unmatched: list[str],
) -> None:
    result = compare(
        REQ,
        [scenario("day 30 ok"), scenario("day 31 rejected")],
        [case("TC-REF-101"), case("TC-REF-102", tag="refund-window")],
        fixed(matrix),
        0.95,
    )
    assert result.status is status and [m.covered_by for m in result.matches] == covered_by
    assert result.unmatched_cases == unmatched and result.automated_cases == ["TC-REF-102"]


def test_no_live_test_case_means_uncovered() -> None:
    result = compare(
        REQ, [scenario("day 30 ok")], [case("TC-REF-109", status="obsolete")], fixed([]), 0.9
    )
    assert result.status is CoverageStatus.UNCOVERED and result.matches[0].covered_by is None


def test_restricted_requirements_are_hidden_from_qa() -> None:
    secret = RequirementDoc(
        doc_id="fraud",
        title="Fraud rules",
        module=Module.PAYMENTS,
        version="1.0",
        updated_at=date(2026, 11, 1),
        access=Access.RESTRICTED,
        owner="risk team",
        requirements=[REQ.model_copy(update={"id": "REQ-FRD-001"})],
    )
    catalog = RequirementCatalog([secret], [])
    assert catalog.requirements(Role.QA) == {} and "REQ-FRD-001" in catalog.requirements(Role.ADMIN)


def test_cosine_similarity() -> None:
    vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [1.0, 1.0]}
    score = cosine_similarity(lambda texts: [vectors[t] for t in texts])
    [[ab, ac]] = score(["a"], ["b", "c"])
    assert ab == 0.0 and ac == pytest.approx(0.7071, abs=1e-4)
