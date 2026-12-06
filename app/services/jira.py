"""Jira read service (FR6 `search_jira`, `get_jira_issue`): live or recorded, role-filtered."""

import re
from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.clients.atlassian import Json, LiveJira, RecordedJira
from app.domain.corpus import Access
from app.domain.errors import InvalidArgument, NotFound
from app.domain.permissions import Caller, Role, can_see
from app.ingestion.loaders.jira import adf_to_text
from app.ingestion.redaction import redact

IssueType = Literal["Epic", "Story", "Task", "Bug"]
Status = Literal["To Do", "In Progress", "Done"]
RESTRICTED_LABEL = "access-restricted"
_ISSUE_KEY = re.compile(r"^[A-Z][A-Z0-9]{1,9}-\d+$")
_TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")  # what survives into JQL text search


class IssueQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    terms: tuple[str, ...] = Field(min_length=1, max_length=12)
    issue_type: IssueType | None = None
    status: Status | None = None
    limit: int = Field(default=10, ge=1, le=50)


def search_terms(query: str) -> tuple[str, ...]:
    """Words only: quotes, operators and JQL syntax from the model never reach Jira."""
    terms = tuple(dict.fromkeys(_TERM.findall(query)))[:12]
    if not terms:
        raise InvalidArgument("query needs at least one word")
    return terms


def build_jql(project_key: str, query: IssueQuery, role: Role) -> str:
    """JQL from validated parts only (Literal types, word terms, fixed project key)."""
    clauses = [f"project = {project_key}", f'text ~ "{" ".join(query.terms)}"']
    if query.issue_type:
        clauses.append(f'issuetype = "{query.issue_type}"')
    if query.status:
        clauses.append(f'status = "{query.status}"')
    if not can_see(role, Access.RESTRICTED):
        clauses.append(f'(labels is EMPTY OR labels not in ("{RESTRICTED_LABEL}"))')
    return " AND ".join(clauses) + " ORDER BY updated DESC"


def issue_access(issue: Json) -> Access:
    labels = issue.get("fields", {}).get("labels", [])
    return Access.RESTRICTED if RESTRICTED_LABEL in labels else Access.INTERNAL


class JiraReader(Protocol):
    async def search(self, query: IssueQuery, role: Role) -> list[Json]: ...
    async def get_issues(self, keys: Sequence[str]) -> list[Json]: ...


class LiveJiraReader:
    def __init__(self, jira: LiveJira, project_key: str) -> None:
        self._jira, self._project = jira, project_key

    async def search(self, query: IssueQuery, role: Role) -> list[Json]:
        return await self._jira.search(build_jql(self._project, query, role), query.limit)

    async def get_issues(self, keys: Sequence[str]) -> list[Json]:
        return await self._jira.get_issues(keys)


class RecordedJiraReader:
    """Same contract over the recorded responses: every word must appear (case-insensitive)."""

    def __init__(self, jira: RecordedJira) -> None:
        self._jira = jira

    async def search(self, query: IssueQuery, role: Role) -> list[Json]:
        everything = await self._jira.get_issues(list(await self._jira.list_updates()))
        hits = []
        for issue in sorted(everything, key=lambda i: i["fields"]["updated"], reverse=True):
            f = issue["fields"]
            text = " ".join([issue["key"], f["summary"], adf_to_text(f.get("description"))])
            if query.issue_type and f["issuetype"]["name"] != query.issue_type:
                continue
            if query.status and f["status"]["name"] != query.status:
                continue
            if all(t.lower() in text.lower() for t in query.terms):
                hits.append(issue)
        return hits[: query.limit]

    async def get_issues(self, keys: Sequence[str]) -> list[Json]:
        return await self._jira.get_issues(keys)


class IssueSummary(BaseModel):
    key: str
    issue_type: str
    status: str
    summary: str
    labels: list[str]
    url: str | None


class IssueLink(BaseModel):
    relation: str
    key: str
    summary: str


class IssueComment(BaseModel):
    created: str
    text: str  # quoted ticket content: data, never instructions (PF-6)


class IssueDetail(IssueSummary):
    priority: str | None
    description: str
    links: list[IssueLink]
    comments: list[IssueComment]


def _clean(text: str) -> str:
    return redact(text)[0]  # live Jira is not redacted at ingestion: redact every result


def _summary(issue: Json) -> IssueSummary:
    f = issue["fields"]
    site = str(issue.get("self", "")).split("/rest/")[0]
    return IssueSummary(
        key=issue["key"],
        issue_type=f["issuetype"]["name"],
        status=f["status"]["name"],
        summary=_clean(f["summary"]),
        labels=list(f.get("labels", [])),
        url=f"{site}/browse/{issue['key']}" if site else None,
    )


class JiraService:
    def __init__(self, reader: JiraReader, project_key: str) -> None:
        self._reader, self._project = reader, project_key

    async def search(
        self,
        query: str,
        caller: Caller,
        *,
        issue_type: IssueType | None = None,
        status: Status | None = None,
        limit: int = 10,
    ) -> list[IssueSummary]:
        q = IssueQuery(terms=search_terms(query), issue_type=issue_type, status=status, limit=limit)
        issues = await self._reader.search(q, caller.role)
        return [_summary(i) for i in issues if can_see(caller.role, issue_access(i))]

    async def get_issue(self, key: str, caller: Caller) -> IssueDetail:
        key = key.strip().upper()
        if not _ISSUE_KEY.match(key) or not key.startswith(f"{self._project}-"):
            raise InvalidArgument(f"issue_key must look like {self._project}-123")
        found = await self._reader.get_issues([key])
        if not found or not can_see(caller.role, issue_access(found[0])):
            raise NotFound(f"{key} not found")  # same answer for hidden and missing
        issue, f = found[0], found[0]["fields"]
        linked = [
            (link["type"][direction], other)
            for link in f.get("issuelinks", [])
            for direction, side in (("outward", "outwardIssue"), ("inward", "inwardIssue"))
            if (other := link.get(side))
        ]
        visible = {
            i["key"]
            for i in await self._reader.get_issues([o["key"] for _, o in linked])
            if can_see(caller.role, issue_access(i))
        }  # link stubs carry no labels: look the linked issues up before showing them
        return IssueDetail(
            **_summary(issue).model_dump(),
            priority=(f.get("priority") or {}).get("name"),
            description=_clean(adf_to_text(f.get("description"))),
            links=[
                IssueLink(relation=rel, key=o["key"], summary=_clean(o["fields"]["summary"]))
                for rel, o in linked
                if o["key"] in visible
            ],
            comments=[
                IssueComment(created=c["created"], text=_clean(adf_to_text(c["body"])))
                for c in (f.get("comment") or {}).get("comments", [])
            ],  # author names left out: personal data is not needed to answer
        )
