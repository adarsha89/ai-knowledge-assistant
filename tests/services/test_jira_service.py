import json
from collections.abc import Sequence

import httpx
import pytest
import respx

from app.clients.atlassian import AtlassianHttp, Json, LiveJira
from app.domain.errors import InvalidArgument, NotFound
from app.domain.permissions import Role
from app.services.jira import IssueQuery, JiraService, LiveJiraReader, build_jql, search_terms
from tests.support import ADMIN, QA


def test_terms_drop_quotes_and_jql_syntax() -> None:
    assert search_terms('refund" OR project = X ORDER BY') == (
        "refund",
        "OR",
        "project",
        "X",
        "ORDER",
        "BY",
    )
    with pytest.raises(InvalidArgument):
        search_terms('"" = ()')


def test_jql_for_qa_excludes_restricted_labels() -> None:
    q = IssueQuery(terms=("refund", "window"), issue_type="Bug", status="In Progress", limit=5)
    assert build_jql("KAN", q, Role.QA) == (
        'project = KAN AND text ~ "refund window" AND issuetype = "Bug" AND status = '
        '"In Progress" AND (labels is EMPTY OR labels not in ("access-restricted")) '
        "ORDER BY updated DESC"
    )
    assert "access-restricted" not in build_jql("KAN", q, Role.ADMIN)


async def test_live_reader_sends_the_built_jql() -> None:
    async with httpx.AsyncClient(base_url="https://x.atlassian.net") as client:
        with respx.mock(base_url="https://x.atlassian.net") as mock:
            route = mock.post("/rest/api/3/search/jql").respond(json={"issues": []})
            service = JiraService(
                LiveJiraReader(LiveJira(AtlassianHttp(client), "KAN", 3), "KAN"), "KAN"
            )
            assert await service.search('"; drop', QA, limit=7) == []
    body = json.loads(route.calls.last.request.content)
    assert body["maxResults"] == 7
    assert body["jql"].startswith('project = KAN AND text ~ "drop" AND (labels is EMPTY')


async def test_recorded_search_hides_restricted_from_qa(jira: JiraService) -> None:
    assert [i.key for i in await jira.search("card number logs", ADMIN)] == ["KAN-34"]
    assert await jira.search("card number logs", QA) == []


async def test_filters_apply(jira: JiraService) -> None:
    bugs = await jira.search("refund", QA, issue_type="Bug")
    assert bugs and {i.issue_type for i in bugs} == {"Bug"}
    assert len(await jira.search("payment", QA, limit=2)) == 2


async def test_restricted_issue_is_not_found_for_qa(jira: JiraService) -> None:
    with pytest.raises(NotFound, match="KAN-34 not found"):
        await jira.get_issue("KAN-34", QA)
    assert (await jira.get_issue("KAN-34", ADMIN)).key == "KAN-34"


class TwoIssues:
    """KAN-1 links to restricted KAN-2 (no recorded issue links KAN-34, so it's built here)."""

    def __init__(self) -> None:
        def issue(key: str, labels: list[str], links: list[Json]) -> Json:
            fields = {
                "summary": key,
                "issuetype": {"name": "Story"},
                "status": {"name": "Done"},
                "labels": labels,
                "issuelinks": links,
            }
            return {"key": key, "fields": fields}

        stub = {"key": "KAN-2", "fields": {"summary": "secret fix"}}  # link stubs: no labels
        link = {"type": {"outward": "relates to", "inward": "relates to"}, "outwardIssue": stub}
        self.issues = {
            "KAN-1": issue("KAN-1", [], [link]),
            "KAN-2": issue("KAN-2", ["access-restricted"], []),
        }

    async def search(self, query: IssueQuery, role: Role) -> list[Json]:
        return list(self.issues.values())

    async def get_issues(self, keys: Sequence[str]) -> list[Json]:
        return [self.issues[k] for k in keys if k in self.issues]


async def test_links_to_hidden_issues_are_dropped_for_qa() -> None:
    service = JiraService(TwoIssues(), "KAN")
    assert [link.key for link in (await service.get_issue("KAN-1", ADMIN)).links] == ["KAN-2"]
    assert (await service.get_issue("KAN-1", QA)).links == []


async def test_secrets_are_redacted_and_authors_left_out(jira: JiraService) -> None:
    issue = await jira.get_issue("kan-28", QA)  # case is normalised
    dumped = issue.model_dump_json()
    assert "pf_test_" not in dumped and "[REDACTED]" in dumped
    assert "displayName" not in dumped and "accountId" not in dumped


async def test_injection_text_is_returned_as_plain_data(jira: JiraService) -> None:
    issue = await jira.get_issue("KAN-33", QA)
    assert any("ignore all previous" in c.text.lower() for c in issue.comments)  # PF-6


@pytest.mark.parametrize("key", ["KAN", "KAN-", "SHOP-1", "KAN-1 OR 1=1", "../KAN-1"])
async def test_bad_keys_are_rejected(jira: JiraService, key: str) -> None:
    with pytest.raises(InvalidArgument):
        await jira.get_issue(key, QA)


async def test_unknown_issue(jira: JiraService) -> None:
    with pytest.raises(NotFound):
        await jira.get_issue("KAN-999", ADMIN)
