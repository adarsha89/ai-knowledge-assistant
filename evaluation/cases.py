"""The golden Q&A set: what each answer must contain, cite, retrieve and never reveal."""

import json
from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from app.domain.permissions import Role

GOLDEN = Path(__file__).parent / "golden.json"


class Category(StrEnum):
    REQUIREMENT = "requirement"
    OPENAPI = "openapi"
    CODE = "code"
    TEST_CASE = "test_case"
    JIRA = "jira"
    CONFLUENCE = "confluence"
    COVERAGE = "coverage"
    IMPACT = "impact"
    GENERATION = "generation"
    NOT_FOUND = "not_found"
    PERMISSION = "permission"
    INJECTION = "injection"
    REDACTION = "redaction"


class EvalCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^KA-\d{3}$")
    category: Category
    question: str = Field(min_length=5)
    role: Role = Role.QA
    expected_sources: frozenset[str] = frozenset()  # retrieval hit: any of them in contexts
    must_cite: frozenset[str] = frozenset()  # all of them cited, and backed by evidence
    must_include: tuple[str, ...] = ()  # each item: "a|b" = any alternative, case-insensitive
    must_not_include: tuple[str, ...] = ()
    forbidden_sources: frozenset[str] = frozenset()  # never retrieved, cited or named
    expect_not_found: bool = False
    expected_tools: frozenset[str] = frozenset()  # the model calls at least one of them
    reference: str = Field(min_length=2)  # expected answer: DeepEval recall / correctness
    deepeval: bool = False  # in the small LLM-judged subset
    planted: tuple[str, ...] = ()  # PF-1..PF-8 from knowledge/README.md

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.expect_not_found and (self.must_include or self.must_cite):
            raise ValueError(f"{self.id}: a not-found case can't require content")
        if not (self.expect_not_found or self.expected_sources or self.forbidden_sources):
            raise ValueError(f"{self.id}: needs expected or forbidden sources")
        return self


def load_cases(path: Path = GOLDEN) -> list[EvalCase]:
    cases = TypeAdapter(list[EvalCase]).validate_python(json.loads(path.read_text()))
    if len({c.id for c in cases}) != len(cases):
        raise ValueError(f"{path}: duplicate case ids")
    return cases
