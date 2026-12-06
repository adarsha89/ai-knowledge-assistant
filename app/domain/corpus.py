"""Typed models for the hand-written corpus: requirement documents and manual test cases."""

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


class Module(StrEnum):
    AUTH = "auth"
    CATALOG = "catalog"
    CART = "cart"
    CHECKOUT = "checkout"
    ORDERS = "orders"
    PAYMENTS = "payments"
    REFUNDS = "refunds"
    TEST_AUTOMATION = "test-automation"


class Access(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    RESTRICTED = "restricted"


Priority = Literal["high", "medium", "low"]
RequirementId = Annotated[str, StringConstraints(pattern=r"^REQ-[A-Z]{3,4}-\d{3}$")]
IssueKey = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9]{1,9}-\d+$")]
TestCaseId = Annotated[str, StringConstraints(pattern=r"^TC-[A-Z]{3,4}-\d{3}$")]
Tag = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3)]


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class Requirement(_Record):
    id: RequirementId
    title: Text
    jira: list[IssueKey] = Field(min_length=1)
    priority: Priority
    body: Text  # the "## REQ-…" section, heading included (Step 3)


class RequirementDoc(_Record):
    doc_id: Tag
    title: Text
    module: Module
    version: Annotated[str, StringConstraints(pattern=r"^\d+\.\d+$")]
    updated_at: date
    access: Access
    owner: Text
    intro: str = ""  # text before the first "## REQ-…" heading (Step 3)
    requirements: list[Requirement] = Field(min_length=1)


class ManualTestCase(_Record):
    id: TestCaseId
    title: Text
    requirement_ids: list[RequirementId] = Field(min_length=1)
    module: Module
    priority: Priority
    preconditions: str = ""
    steps: list[Text] = Field(min_length=1)
    expected_result: Text
    automation_tag: Tag | None = None
    status: Literal["ready", "draft", "obsolete"]
    updated_at: date

    @field_validator("requirement_ids", "steps", mode="before")
    @classmethod
    def _split(cls, value: object) -> object:
        # CSV cells are strings: "REQ-CART-001;REQ-CART-003", "Open the cart;Click Remove"
        if isinstance(value, str):
            return [part.strip() for part in value.split(";") if part.strip()]
        return value

    @field_validator("automation_tag", mode="before")
    @classmethod
    def _empty_is_none(cls, value: object) -> object:
        return None if value == "" else value
