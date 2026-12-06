"""The committed corpus is consistent across sources (it is the evaluation ground truth)."""

import json
from functools import cache

import pytest
import yaml

from app.config import get_settings
from app.domain.corpus import ManualTestCase, RequirementDoc
from app.ingestion.loaders.requirements import read_requirements
from app.ingestion.loaders.test_cases import read_test_cases

EXPECTED_REQ_IDS = (
    {f"REQ-AUTH-00{n}" for n in range(1, 5)}
    | {"REQ-CAT-001", "REQ-CAT-002"}
    | {f"REQ-CART-00{n}" for n in range(1, 4)}
    | {f"REQ-CHK-00{n}" for n in range(1, 4)}
    | {"REQ-ORD-001", "REQ-PAY-001", "REQ-REF-001", "REQ-REF-002", "REQ-USR-001"}
)
REAL_AUTOMATION_TAGS = {
    "login-valid-credentials",
    "login-invalid-password",
    "login-locked-out-user",
    "cart-add-product",
    "api-create-user",
    "api-fetch-user-by-id",
}


@cache
def jira_labels() -> dict[str, set[str]]:
    pages = sorted((get_settings().knowledge_dir / "jira").glob("search_jql_page*.json"))
    issues = [i for p in pages for i in json.loads(p.read_text(encoding="utf-8"))["issues"]]
    return {i["key"]: set(i["fields"]["labels"]) for i in issues}


@pytest.fixture(scope="module")
def docs() -> list[RequirementDoc]:
    return read_requirements(get_settings().requirements_dir)


@pytest.fixture(scope="module")
def cases() -> list[ManualTestCase]:
    return read_test_cases(get_settings().test_cases_csv)


def test_requirement_ids_match_readme(docs: list[RequirementDoc]) -> None:
    assert {r.id for d in docs for r in d.requirements} == EXPECTED_REQ_IDS


def test_requirement_jira_keys_exist_and_carry_the_label(docs: list[RequirementDoc]) -> None:
    labels = jira_labels()
    for req in (r for d in docs for r in d.requirements):
        for key in req.jira:
            assert req.id in labels[key], f"{key} has no label {req.id}"


def test_pf1_ref_002_has_no_test_case(cases: list[ManualTestCase]) -> None:
    assert not [c.id for c in cases if "REQ-REF-002" in c.requirement_ids]


def test_automation_tags_are_real(cases: list[ManualTestCase]) -> None:
    assert {c.automation_tag for c in cases if c.automation_tag} <= REAL_AUTOMATION_TAGS


def test_openapi_traceability_ids_exist() -> None:
    labels = jira_labels()
    for spec_path in sorted((get_settings().knowledge_dir / "api").glob("*.yaml")):
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        for path_item in spec["paths"].values():
            for op in (v for v in path_item.values() if isinstance(v, dict)):
                assert set(op.get("x-requirement-ids", [])) <= EXPECTED_REQ_IDS
                assert set(op.get("x-jira", [])) <= labels.keys()


def test_every_other_requirement_has_a_test_case(cases: list[ManualTestCase]) -> None:
    covered = {rid for c in cases for rid in c.requirement_ids}
    assert covered == EXPECTED_REQ_IDS - {"REQ-REF-002"}


def test_corpus_sizes(docs: list[RequirementDoc], cases: list[ManualTestCase]) -> None:
    assert 5 <= len(docs) <= 8
    assert 30 <= len(cases) <= 50


def test_test_case_ids_match_a_requirement_area(cases: list[ManualTestCase]) -> None:
    # TC-CHK-003 must cover at least one REQ-CHK-…: keeps IDs readable for reviewers
    for case in cases:
        area = case.id.split("-")[1]
        assert any(rid.split("-")[1] == area for rid in case.requirement_ids), case.id
