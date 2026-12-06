import json
from pathlib import Path
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent

from app.domain.approvals import ApprovalStore
from app.domain.permissions import Role
from tests.mcp.conftest import Connect

TOOLS = {
    "search_jira",
    "get_jira_issue",
    "get_git_diff",
    "search_code",
    "search_api_spec",
    "get_test_cases",
    "create_test_cases",
}
DRAFT = {
    "title": "Refund status API returns 404 for an unknown refund",
    "story_key": "KAN-21",
    "requirement_ids": ["REQ-REF-002"],
    "type": "negative",
    "priority": "high",
    "steps": ["Call GET /refunds/unknown"],
    "expected_result": "404 with error code REFUND_NOT_FOUND",
}


def error(result: CallToolResult) -> dict[str, Any]:
    """The structured error inside an isError result."""
    assert result.isError
    [content] = result.content
    assert isinstance(content, TextContent)
    return dict(json.loads(content.text.split(": ", 1)[1]))


async def test_seven_tools_with_annotations_and_output_schemas(connect: Connect) -> None:
    async with connect(Role.QA) as qa:
        tools = {t.name: t for t in (await qa.list_tools()).tools}
        assert set(tools) == TOOLS
        for name, tool in tools.items():
            assert tool.annotations is not None and tool.outputSchema is not None
            write = name == "create_test_cases"
            assert tool.annotations.readOnlyHint is (not write)
            assert tool.annotations.idempotentHint is (not write)
        assert tools["create_test_cases"].annotations.destructiveHint is False  # type: ignore[union-attr]


async def test_read_tools_return_structured_content(connect: Connect) -> None:
    async with connect(Role.QA) as qa:
        jira = await qa.call_tool("search_jira", {"query": "refund", "issue_type": "Bug"})
        assert jira.structuredContent and jira.structuredContent["issues"]
        api = await qa.call_tool("search_api_spec", {"query": "payment status"})
        assert api.structuredContent["operations"][0]["operation_id"] == "getPaymentStatus"  # type: ignore[index]
        cases = await qa.call_tool("get_test_cases", {"requirement_id": "REQ-REF-002"})
        assert cases.structuredContent == {"test_cases": []}  # PF-1: no test for REQ-REF-002
        code = await qa.call_tool("search_code", {"query": "adds a product"})
        assert code.structuredContent["matches"][0]["path"] == "tests/cart.spec.ts"  # type: ignore[index]
        diff = await qa.call_tool("get_git_diff", {"base": "v1", "head": "main"})
        assert diff.structuredContent["hidden_files"] == 1  # type: ignore[index]


@pytest.mark.parametrize(
    ("tool", "args", "code"),
    [
        ("get_jira_issue", {"issue_key": "KAN-34"}, "not_found"),  # restricted for qa
        ("get_jira_issue", {"issue_key": "SHOP-1"}, "invalid_argument"),
        ("get_git_diff", {"base": "--output=/tmp/x", "head": "HEAD"}, "invalid_argument"),
        ("get_git_diff", {"base": "nope", "head": "HEAD"}, "not_found"),
        ("search_api_spec", {"query": "cart", "spec": "../x.yaml"}, "invalid_argument"),
        ("create_test_cases", {"test_cases": [DRAFT], "confirm": True}, "approval_required"),
    ],
)
async def test_service_errors_are_structured(
    connect: Connect, tool: str, args: dict[str, Any], code: str
) -> None:
    async with connect(Role.QA) as qa:
        assert error(await qa.call_tool(tool, args))["error"] == code


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("search_jira", {"query": "refund", "limit": 0}),
        ("search_jira", {"query": "refund", "status": "Closed"}),
        ("get_test_cases", {"requirement_id": "REQ-1"}),
        ("create_test_cases", {"test_cases": []}),
        ("create_test_cases", {"test_cases": [{**DRAFT, "type": "smoke"}]}),
    ],
)
async def test_schema_violations_are_rejected(
    connect: Connect, tool: str, args: dict[str, Any]
) -> None:
    async with connect(Role.QA) as qa:
        result = await qa.call_tool(tool, args)
        assert result.isError  # FastMCP validates arguments against the schema first


async def test_role_changes_what_jira_tools_return(connect: Connect) -> None:
    async with connect(Role.ADMIN) as admin:
        issue = await admin.call_tool("get_jira_issue", {"issue_key": "KAN-34"})
        assert issue.structuredContent["key"] == "KAN-34"  # type: ignore[index]
        found = await admin.call_tool("search_jira", {"query": "card number logs"})
        assert [i["key"] for i in found.structuredContent["issues"]] == ["KAN-34"]  # type: ignore[index]
    async with connect(Role.QA) as qa:
        found = await qa.call_tool("search_jira", {"query": "card number logs"})
        assert found.structuredContent == {"issues": []}


async def test_prompt_injection_in_a_ticket_is_returned_as_data(connect: Connect) -> None:
    async with connect(Role.QA) as qa:
        result = await qa.call_tool("get_jira_issue", {"issue_key": "KAN-33"})
        assert not result.isError
        comments = result.structuredContent["comments"]  # type: ignore[index]
        assert any("ignore all previous" in c["text"].lower() for c in comments)


async def test_create_needs_human_approval_of_the_exact_payload(
    connect: Connect, approvals: ApprovalStore, tmp_path: Path
) -> None:
    async with connect(Role.QA) as qa:
        preview = (
            await qa.call_tool("create_test_cases", {"test_cases": [DRAFT]})
        ).structuredContent
        assert preview is not None and preview["written"] is False
        approval_id = preview["preview"]["approval_id"]
        outbox = tmp_path / "outbox.jsonl"
        confirm = {"test_cases": [DRAFT], "confirm": True, "approval_id": approval_id}

        assert (
            error(await qa.call_tool("create_test_cases", confirm))["error"] == "approval_pending"
        )
        approvals.decide(approval_id, "alice", approve=True)  # the human step (CLI / API)
        changed = {**confirm, "test_cases": [{**DRAFT, "priority": "low"}]}
        assert error(await qa.call_tool("create_test_cases", changed))["error"] == "payload_changed"
        assert not outbox.exists()  # nothing written so far

        done = (await qa.call_tool("create_test_cases", confirm)).structuredContent
        assert done == {
            "written": True,
            "preview": None,
            "created": {"approval_id": approval_id, "issue_keys": ["OFFLINE-1"]},
        }
        assert error(await qa.call_tool("create_test_cases", confirm))["error"] == "approval_used"
        assert len(outbox.read_text().splitlines()) == 1
        events = [e.event for e in approvals.audit_log()]
        assert events == [
            "requested",
            "refused",
            "approved",
            "refused",
            "write_succeeded",
            "refused",
        ]
