import json
from pathlib import Path

import httpx
import pytest
import respx

from app.clients.atlassian import AtlassianHttp
from app.domain.approvals import ApprovalStatus, ApprovalStore
from app.domain.errors import ApprovalError, InvalidArgument, NotFound, UpstreamError
from app.domain.permissions import Caller, Role
from app.services.jira import JiraService
from app.services.test_case_writer import (
    CreateTestCasesService,
    JiraTestCaseWriter,
    OutboxTestCaseWriter,
    TestCaseDraft,
)
from tests.support import ADMIN, QA, DraftFactory

REQS = {"REQ-REF-001", "REQ-REF-002", "REQ-PAY-001"}


class RecordingWriter:
    def __init__(self, fail_after: int | None = None) -> None:
        self.created: list[TestCaseDraft] = []
        self.fail_after = fail_after

    async def create(self, draft: TestCaseDraft) -> str:
        if self.fail_after is not None and len(self.created) == self.fail_after:
            raise httpx.ConnectError("jira down")
        self.created.append(draft)
        return f"KAN-{100 + len(self.created)}"


def service(
    approvals: ApprovalStore, jira: JiraService, writer: RecordingWriter
) -> CreateTestCasesService:
    return CreateTestCasesService(approvals, writer, jira, REQS)


async def test_preview_writes_nothing(
    approvals: ApprovalStore, jira: JiraService, draft: DraftFactory
) -> None:
    writer = RecordingWriter()
    preview = await service(approvals, jira, writer).preview([draft()], QA)
    assert preview.status is ApprovalStatus.PENDING and writer.created == []
    assert preview.approval_id in preview.next_step


async def test_approved_exact_payload_is_written_once(
    approvals: ApprovalStore, jira: JiraService, draft: DraftFactory
) -> None:
    writer = RecordingWriter()
    svc = service(approvals, jira, writer)
    preview = await svc.preview([draft(), draft(type="boundary")], QA)
    with pytest.raises(ApprovalError, match="pending"):
        await svc.confirm([draft(), draft(type="boundary")], preview.approval_id, QA)
    approvals.decide(preview.approval_id, "alice", approve=True)
    with pytest.raises(ApprovalError) as changed:
        await svc.confirm([draft(), draft(type="positive")], preview.approval_id, QA)
    assert changed.value.code == "payload_changed"
    created = await svc.confirm([draft(), draft(type="boundary")], preview.approval_id, QA)
    assert created.issue_keys == ["KAN-101", "KAN-102"] and len(writer.created) == 2
    with pytest.raises(ApprovalError, match="used"):
        await svc.confirm([draft(), draft(type="boundary")], preview.approval_id, QA)
    assert len(writer.created) == 2


async def test_qa_cannot_link_a_restricted_story(
    approvals: ApprovalStore, jira: JiraService, draft: DraftFactory
) -> None:
    svc = service(approvals, jira, RecordingWriter())
    with pytest.raises(NotFound, match="KAN-34"):
        await svc.preview([draft(story_key="KAN-34", requirement_ids=["REQ-PAY-001"])], QA)
    assert approvals.list() == []  # nothing pending was even created
    assert await svc.preview([draft(story_key="KAN-34")], ADMIN)


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"requirement_ids": ["REQ-XYZ-999"]}, "unknown requirement ids"),
        ({"story_key": "KAN-999"}, "KAN-999 not found"),
    ],
)
async def test_unknown_references_are_rejected(
    approvals: ApprovalStore,
    jira: JiraService,
    draft: DraftFactory,
    changes: dict[str, object],
    error: str,
) -> None:
    with pytest.raises((InvalidArgument, NotFound), match=error):
        await service(approvals, jira, RecordingWriter()).preview([draft(**changes)], QA)


async def test_write_failure_is_reported_and_audited(
    approvals: ApprovalStore, jira: JiraService, draft: DraftFactory
) -> None:
    svc = service(approvals, jira, RecordingWriter(fail_after=1))
    drafts = [draft(), draft(type="boundary")]
    preview = await svc.preview(drafts, QA)
    approvals.decide(preview.approval_id, "alice", approve=True)
    with pytest.raises(UpstreamError, match=r"created \['KAN-101'\]"):
        await svc.confirm(drafts, preview.approval_id, QA)
    assert approvals.get(preview.approval_id).status is ApprovalStatus.FAILED
    assert approvals.audit_log()[-1].event == "write_failed"


async def test_jira_writer_creates_a_task_and_links_the_story(draft: DraftFactory) -> None:
    async with httpx.AsyncClient(base_url="https://x.atlassian.net") as client:
        with respx.mock(base_url="https://x.atlassian.net") as mock:
            issue = mock.post("/rest/api/3/issue").respond(201, json={"key": "KAN-200"})
            link = mock.post("/rest/api/3/issueLink").respond(201)
            key = await JiraTestCaseWriter(AtlassianHttp(client), "KAN").create(draft())
    assert key == "KAN-200"
    fields = json.loads(issue.calls.last.request.content)["fields"]
    assert fields["issuetype"] == {"name": "Task"} and fields["project"] == {"key": "KAN"}
    assert fields["labels"] == ["test-case", "tc-type-negative", "REQ-REF-002"]
    assert fields["description"]["type"] == "doc"
    assert json.loads(link.calls.last.request.content) == {
        "type": {"name": "Relates"},
        "inwardIssue": {"key": "KAN-200"},
        "outwardIssue": {"key": "KAN-21"},
    }


async def test_outbox_writer_numbers_entries(tmp_path: Path, draft: DraftFactory) -> None:
    writer = OutboxTestCaseWriter(tmp_path / "outbox.jsonl")
    assert [await writer.create(draft()), await writer.create(draft())] == [
        "OFFLINE-1",
        "OFFLINE-2",
    ]
    lines = (tmp_path / "outbox.jsonl").read_text().splitlines()
    assert json.loads(lines[1])["story_key"] == "KAN-21"


@pytest.mark.parametrize(
    "changes",
    [{"title": "x"}, {"steps": []}, {"type": "smoke"}, {"story_key": "kan 1"}, {"extra": 1}],
)
def test_draft_validation(draft: DraftFactory, changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        draft(**changes)


async def test_a_person_approves_the_stored_preview(
    approvals: ApprovalStore, jira: JiraService, draft: DraftFactory
) -> None:
    writer = RecordingWriter()
    svc = service(approvals, jira, writer)
    preview = await svc.preview([draft(), draft(type="boundary")], QA)
    assert svc.approval(preview.approval_id, QA).status is ApprovalStatus.PENDING
    created = await svc.approve(preview.approval_id, QA)  # no drafts passed: the stored ones
    assert created.issue_keys == ["KAN-101", "KAN-102"]
    assert [d.type for d in writer.created] == ["negative", "boundary"]
    with pytest.raises(ApprovalError, match="used"):
        await svc.approve(preview.approval_id, QA)


async def test_someone_elses_approval_does_not_exist(
    approvals: ApprovalStore, jira: JiraService, draft: DraftFactory
) -> None:
    svc = service(approvals, jira, RecordingWriter())
    preview = await svc.preview([draft()], QA)
    bob = Caller("bob", Role.QA)
    with pytest.raises(NotFound):
        svc.approval(preview.approval_id, bob)
    with pytest.raises(NotFound):
        svc.reject(preview.approval_id, bob)
    with pytest.raises(NotFound):
        await svc.approve(preview.approval_id, bob)
    with pytest.raises(NotFound):
        svc.approval("appr-404", QA)
    assert svc.reject(preview.approval_id, QA).status is ApprovalStatus.REJECTED
