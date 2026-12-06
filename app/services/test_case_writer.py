"""FR6 `create_test_cases`: drafts → preview + pending approval → approved exact payload → Jira."""

import json
from collections.abc import Collection
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.clients.atlassian import AtlassianHttp
from app.domain.approvals import Approval, ApprovalStatus, ApprovalStore
from app.domain.corpus import IssueKey, Priority, RequirementId, Text
from app.domain.errors import ApprovalError, InvalidArgument, NotFound, UpstreamError
from app.domain.permissions import Caller
from app.services.jira import JiraService

ACTION = "create_test_cases"
TEST_CASE_LABEL = "test-case"
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=200)]


class TestCaseDraft(BaseModel):
    """One proposed test case. Becomes a Jira Task linked to `story_key`."""

    __test__ = False
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    title: Title
    story_key: IssueKey
    requirement_ids: list[RequirementId] = Field(min_length=1, max_length=10)
    type: Literal["positive", "negative", "boundary"]
    priority: Priority
    preconditions: str = Field(default="", max_length=1000)
    steps: list[Text] = Field(min_length=1, max_length=20)
    expected_result: Text


class Preview(BaseModel):
    approval_id: str
    status: ApprovalStatus
    expires_at: datetime
    payload_hash: str
    test_cases: list[TestCaseDraft]
    next_step: str


class Created(BaseModel):
    approval_id: str
    issue_keys: list[str]


class TestCaseWriter(Protocol):
    async def create(self, draft: TestCaseDraft) -> str: ...  # returns the new issue key


def _adf(draft: TestCaseDraft) -> dict[str, Any]:
    def paragraph(text: str) -> dict[str, Any]:
        return {"type": "paragraph", "content": [{"type": "text", "text": text}]}

    steps = {
        "type": "orderedList",
        "content": [{"type": "listItem", "content": [paragraph(s)]} for s in draft.steps],
    }
    return {
        "type": "doc",
        "version": 1,
        "content": [
            paragraph(f"Type: {draft.type}. Priority: {draft.priority}."),
            paragraph(f"Requirements: {', '.join(draft.requirement_ids)}"),
            paragraph(f"Preconditions: {draft.preconditions or 'none'}"),
            steps,
            paragraph(f"Expected result: {draft.expected_result}"),
        ],
    }


class JiraTestCaseWriter:
    """POST /rest/api/3/issue (Task) + POST /rest/api/3/issueLink (Relates → story)."""

    def __init__(self, http: AtlassianHttp, project_key: str) -> None:
        self._http, self._project = http, project_key

    async def create(self, draft: TestCaseDraft) -> str:
        fields = {
            "project": {"key": self._project},
            "issuetype": {"name": "Task"},
            "summary": draft.title,
            "description": _adf(draft),
            "labels": [TEST_CASE_LABEL, f"tc-type-{draft.type}", *draft.requirement_ids],
        }
        created = await self._http.request("POST", "/rest/api/3/issue", json={"fields": fields})
        key = str(created["key"])
        await self._http.request(
            "POST",
            "/rest/api/3/issueLink",
            json={
                "type": {"name": "Relates"},
                "inwardIssue": {"key": key},
                "outwardIssue": {"key": draft.story_key},
            },
        )
        return key


class OutboxTestCaseWriter:
    """Recorded/offline mode: append to a local JSONL outbox instead of writing to Jira."""

    def __init__(self, path: Path) -> None:
        self._path = path

    async def create(self, draft: TestCaseDraft) -> str:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        existing = self._path.read_text().splitlines() if self._path.exists() else []
        key = f"OFFLINE-{len(existing) + 1}"
        with self._path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"key": key, **draft.model_dump(mode="json")}) + "\n")
        return key


class CreateTestCasesService:
    def __init__(
        self,
        approvals: ApprovalStore,
        writer: TestCaseWriter,
        jira: JiraService,
        requirement_ids: Collection[str],
    ) -> None:
        self._approvals, self._writer, self._jira = approvals, writer, jira
        self._requirement_ids = frozenset(requirement_ids)

    async def _validate(self, drafts: list[TestCaseDraft], caller: Caller) -> list[Any]:
        if not 1 <= len(drafts) <= 10:
            raise InvalidArgument("send 1 to 10 test cases")
        unknown = sorted({r for d in drafts for r in d.requirement_ids} - self._requirement_ids)
        if unknown:
            raise InvalidArgument(f"unknown requirement ids: {unknown}")
        for story in sorted({d.story_key for d in drafts}):
            try:
                await self._jira.get_issue(story, caller)  # also enforces the caller's role
            except NotFound:
                raise NotFound(f"story {story} not found") from None
        return [d.model_dump(mode="json") for d in drafts]

    async def preview(self, drafts: list[TestCaseDraft], caller: Caller) -> Preview:
        payload = await self._validate(drafts, caller)
        approval = self._approvals.request(ACTION, payload, caller)
        return Preview(
            approval_id=approval.id,
            status=approval.status,
            expires_at=approval.expires_at,
            payload_hash=approval.payload_hash,
            test_cases=drafts,
            next_step=(
                "Nothing was written. A person must approve this exact preview: the approval "
                f"card in the chat UI, POST /approvals/{approval.id}, or `uv run python -m "
                f"app.mcp approvals approve {approval.id} --user {caller.user}`. An MCP client "
                "then calls create_test_cases again with the same test_cases, confirm=true "
                f"and approval_id={approval.id}."
            ),
        )

    async def confirm(
        self, drafts: list[TestCaseDraft], approval_id: str, caller: Caller
    ) -> Created:
        payload = await self._validate(drafts, caller)
        self._approvals.consume(approval_id, ACTION, payload, caller)
        keys: list[str] = []
        try:
            for draft in drafts:
                keys.append(await self._writer.create(draft))
        except Exception as error:
            detail = f"created {keys} before failing: {type(error).__name__}"
            self._approvals.finish(approval_id, caller.user, ok=False, result=detail)
            raise UpstreamError(f"Jira write failed; {detail}") from error
        self._approvals.finish(approval_id, caller.user, ok=True, result=",".join(keys))
        return Created(approval_id=approval_id, issue_keys=keys)

    # --- The human decision (API / UI, Step 6): the write uses the stored, approved payload --
    def approval(self, approval_id: str, caller: Caller) -> Approval:
        """Only the requester sees an approval; for anyone else it doesn't exist."""
        try:
            approval = self._approvals.get(approval_id)
        except ApprovalError:
            raise NotFound(f"approval {approval_id} not found") from None
        if approval.requested_by != caller.user or approval.action != ACTION:
            raise NotFound(f"approval {approval_id} not found")
        return approval

    async def approve(self, approval_id: str, caller: Caller) -> Created:
        """A person approves the preview they saw; the exact stored drafts are written once."""
        approval = self.approval(approval_id, caller)
        self._approvals.decide(approval_id, caller.user, approve=True)
        drafts = [TestCaseDraft.model_validate(d) for d in approval.payload]
        return await self.confirm(drafts, approval_id, caller)

    def reject(self, approval_id: str, caller: Caller) -> Approval:
        self.approval(approval_id, caller)
        return self._approvals.decide(approval_id, caller.user, approve=False)
