"""FR5 structured outputs: generated scenarios, and how they compare with existing tests."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.domain.corpus import Priority, RequirementId

Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=400)]


class Scenario(BaseModel):
    """One Given/When/Then scenario. Traceability is mandatory: at least one requirement."""

    model_config = ConfigDict(extra="forbid")

    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=150)]
    requirement_ids: list[RequirementId] = Field(min_length=1, max_length=5)
    type: Literal["positive", "negative", "boundary"]
    priority: Priority
    given: Line
    when: Line
    then: Line


class ScenarioSet(BaseModel):
    """What the model must return (structured output); validated again in code."""

    model_config = ConfigDict(extra="forbid")

    scenarios: list[Scenario] = Field(min_length=1, max_length=10)


class Rejected(BaseModel):
    scenario: Scenario
    reason: str


class CoverageStatus(StrEnum):
    COVERED = "covered"  # existing tests match every generated scenario
    PARTLY = "partly_covered"  # some scenarios have a matching test, some don't
    UNCOVERED = "uncovered"  # no existing test at all


class ScenarioMatch(BaseModel):
    scenario: Scenario
    covered_by: str | None  # the existing test case id, or None: a gap
    similarity: float


class RequirementCoverage(BaseModel):
    requirement_id: str
    title: str
    status: CoverageStatus
    manual_cases: list[str]
    automated_cases: list[str]  # manual cases that carry a Playwright tag
    matches: list[ScenarioMatch] = []  # only when scenarios were generated
    unmatched_cases: list[str] = []  # existing cases no scenario maps to: maybe redundant
