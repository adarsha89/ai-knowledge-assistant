import pytest
from pydantic import ValidationError

from app.config import PROJECT_ROOT
from app.domain.permissions import Role
from app.ingestion.loaders.requirements import read_requirements
from app.ingestion.loaders.test_cases import read_test_cases
from app.prompts.registry import get_prompt
from app.testgen.coverage import RequirementCatalog
from app.testgen.generator import GenerationError, ScenarioGenerator, to_drafts
from app.testgen.models import CoverageStatus, Scenario, ScenarioSet
from tests.support import ADMIN, QA, StructuredScript, StubRetriever, chunk, structured

KNOWLEDGE = PROJECT_ROOT / "knowledge"
CATALOG = RequirementCatalog(
    read_requirements(KNOWLEDGE / "requirements"),
    read_test_cases(KNOWLEDGE / "tests" / "test_cases.csv"),
)
EVIDENCE = (chunk("REQ-REF-002", "Refund status: requested -> approved | rejected -> completed."),)


def scenario(title: str, *ids: str, kind: str = "negative") -> Scenario:
    return Scenario.model_validate(
        {
            "title": title,
            "requirement_ids": list(ids or ["REQ-REF-002"]),
            "type": kind,
            "priority": "high",
            "given": "a rejected refund",
            "when": "GET /refunds/{id}",
            "then": "status rejected with a rejection_reason",
        }
    )


def generator(model: StructuredScript, retriever: StubRetriever | None = None) -> ScenarioGenerator:
    return ScenarioGenerator(
        model,
        retriever or StubRetriever(EVIDENCE),
        CATALOG,
        lambda rows, cols: [[0.5] * len(cols) for _ in rows],  # nothing matches
        get_prompt("scenario_generation", "v1").render(),
    )


async def test_valid_scenarios_come_back_with_coverage() -> None:
    model = StructuredScript(
        messages=iter([]),
        outputs=[
            structured(
                ScenarioSet(
                    scenarios=[
                        scenario("Rejected refund shows its reason"),
                        scenario("Approved refund completes", kind="positive"),
                    ]
                )
            )
        ],
    )
    retriever = StubRetriever(EVIDENCE)
    result = await generator(model, retriever).generate("REQ-REF-002", QA)
    assert [s.title for s in result.scenarios] == [
        "Rejected refund shows its reason",
        "Approved refund completes",
    ]
    assert result.attempts == 1 and result.rejected == []
    [cov] = result.coverage
    assert cov.requirement_id == "REQ-REF-002" and cov.status is CoverageStatus.UNCOVERED  # PF-1
    assert retriever.calls[0][0].startswith("REQ-REF-002 ")  # searched by id + title
    [messages] = model.seen
    assert messages[-1].text.startswith('<evidence cite="REQ-REF-002"')
    assert messages[-1].text.endswith("Target: REQ-REF-002")


async def test_invalid_ids_get_one_retry_with_the_reasons() -> None:
    bad = ScenarioSet(
        scenarios=[
            scenario("Invented requirement", "REQ-XYZ-001"),
            scenario("Real but not in evidence", "REQ-PAY-001"),
        ]
    )
    good = ScenarioSet(scenarios=[scenario("Rejected refund shows its reason")])
    model = StructuredScript(messages=iter([]), outputs=[structured(bad), structured(good)])
    result = await generator(model).generate("refund status", QA)
    assert result.attempts == 2 and [s.title for s in result.scenarios] == [
        "Rejected refund shows its reason"
    ]
    feedback = model.seen[1][-1].text
    assert "unknown requirement ids ['REQ-XYZ-001']" in feedback
    assert "ids not in the evidence ['REQ-PAY-001']" in feedback


async def test_still_invalid_after_retry_is_rejected_not_kept() -> None:
    mixed = ScenarioSet(
        scenarios=[scenario("Good one"), scenario("Bad one", "REQ-XYZ-001"), scenario("good one")]
    )
    model = StructuredScript(messages=iter([]), outputs=[structured(mixed), structured(mixed)])
    result = await generator(model).generate("refund status", QA)
    assert [s.title for s in result.scenarios] == ["Good one"]
    assert [r.reason for r in result.rejected] == [
        "unknown requirement ids ['REQ-XYZ-001']",
        "duplicate title",
    ]


async def test_unparseable_output_is_retried_then_fails() -> None:
    error = ValidationError.from_exception_data("ScenarioSet", [])
    model = StructuredScript(
        messages=iter([]), outputs=[structured(error=error), structured(error=ValueError("x"))]
    )
    with pytest.raises(GenerationError, match="after 2 attempts"):
        await generator(model).generate("refund status", QA)
    assert "does not match the schema" in model.seen[1][-1].text


async def test_no_evidence_no_generation() -> None:
    model = StructuredScript(messages=iter([]), outputs=[])
    with pytest.raises(GenerationError, match="no evidence"):
        await generator(model, StubRetriever()).generate("teleportation", QA)
    assert model.seen == []


@pytest.mark.parametrize("target", ["x", "y" * 201])
async def test_target_length(target: str) -> None:
    with pytest.raises(ValueError):
        await generator(StructuredScript(messages=iter([]))).generate(target, ADMIN)


def test_scenarios_become_approvable_drafts() -> None:
    [draft] = to_drafts(
        [scenario("Rejected refund shows its reason")], CATALOG.requirements(Role.QA)
    )
    assert (draft.story_key, draft.requirement_ids, draft.type) == (
        "KAN-21",
        ["REQ-REF-002"],
        "negative",
    )
    assert draft.preconditions == "a rejected refund" and draft.steps == ["GET /refunds/{id}"]
