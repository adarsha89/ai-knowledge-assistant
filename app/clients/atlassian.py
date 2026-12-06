"""Jira Cloud v3 + Confluence Cloud v2 sources: live (httpx) or recorded (local JSON)."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

from app.config import Settings

Json = dict[str, Any]
Sleep = Callable[[float], Awaitable[None]]

# Same list the recordings were made with (knowledge/seed/seed_atlassian.py).
JIRA_FIELDS = [
    "summary",
    "issuetype",
    "status",
    "priority",
    "labels",
    "parent",
    "description",
    "comment",
    "issuelinks",
    "created",
    "updated",
    "reporter",
    "assignee",
    "resolution",
    "project",
]
_ISSUE_KEY = re.compile(r"^[A-Z][A-Z0-9]{1,9}-\d+$")
_RETRYABLE = frozenset({429, 500, 502, 503, 504})


class AtlassianError(RuntimeError):
    """An Atlassian call failed. The message never contains credentials."""


def parse_jira_datetime(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%f%z")  # 2026-12-04T10:09:56.245+0000


class AtlassianHttp:
    """Retries 429/5xx (honouring Retry-After), maps auth errors, returns JSON."""

    def __init__(
        self, client: httpx.AsyncClient, *, max_attempts: int = 3, sleep: Sleep = asyncio.sleep
    ) -> None:
        self._client = client
        self._max_attempts = max_attempts
        self._sleep = sleep  # injected: tests pass a fake, so they never wait

    async def request(
        self, method: str, url: str, *, retry_5xx: bool | None = None, **kwargs: Any
    ) -> Json:
        """`429` is always retried (not processed). `5xx` only for reads: a POST that creates
        something may have succeeded before the error, and a retry would create it twice."""
        if retry_5xx is None:
            retry_5xx = method.upper() in ("GET", "HEAD", "OPTIONS")
        for attempt in range(1, self._max_attempts + 1):
            response = await self._client.request(method, url, **kwargs)
            retryable = response.status_code == 429 or (
                retry_5xx and response.status_code in _RETRYABLE
            )
            if retryable and attempt < self._max_attempts:
                await self._sleep(_retry_delay(response, attempt))
                continue
            if response.status_code in (401, 403):
                raise AtlassianError(
                    f"{response.status_code} from Atlassian for {url}: check ATLASSIAN_EMAIL, "
                    "ATLASSIAN_API_TOKEN and the account's access"
                )
            if response.is_error:
                raise AtlassianError(f"{response.status_code} from Atlassian for {url}")
            if not response.content:  # e.g. 201/204 from POST /issueLink
                return {}
            data: Json = response.json()
            return data
        raise AssertionError("unreachable")


async def verify_credentials(http: AtlassianHttp) -> None:
    """Fail fast on a rejected token. Jira's search answers an anonymous caller with 200 and
    no issues, so without this a revoked token looks like an empty project."""
    me = await http.request("GET", "/rest/api/3/myself")
    if not me.get("accountId"):
        raise AtlassianError("Atlassian did not identify the caller: check ATLASSIAN_* settings")


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    retry_after = response.headers.get("Retry-After", "")
    return float(retry_after) if retry_after.isdigit() else float(2**attempt)


def make_http_client(settings: Settings) -> httpx.AsyncClient:
    if not (settings.atlassian_site and settings.atlassian_email and settings.atlassian_api_token):
        raise AtlassianError("live mode needs ATLASSIAN_SITE, ATLASSIAN_EMAIL, ATLASSIAN_API_TOKEN")
    return httpx.AsyncClient(
        base_url=str(settings.atlassian_site).rstrip("/"),
        auth=httpx.BasicAuth(
            settings.atlassian_email, settings.atlassian_api_token.get_secret_value()
        ),
        headers={"Accept": "application/json"},
        timeout=settings.request_timeout_s,
    )


# ---------------------------------------------------------------- Jira


class JiraSource(Protocol):
    async def list_updates(self) -> dict[str, datetime]: ...  # key -> updated (cheap)
    async def get_issues(self, keys: Sequence[str]) -> list[Json]: ...  # full fields


class LiveJira:
    def __init__(self, http: AtlassianHttp, project_key: str, max_pages: int) -> None:
        self._http, self._project, self._max_pages = http, project_key, max_pages

    async def _search(self, jql: str, fields: list[str]) -> list[Json]:
        body: Json = {"jql": jql, "fields": fields, "expand": "names", "maxResults": 100}
        issues: list[Json] = []
        for _ in range(self._max_pages):
            page = await self._http.request(
                "POST",
                "/rest/api/3/search/jql",
                json=body,
                retry_5xx=True,  # read-only POST
            )
            issues.extend(page.get("issues", []))
            token = page.get("nextPageToken")
            if page.get("isLast", True) or not token:
                return issues
            body = {**body, "nextPageToken": token}
        raise AtlassianError(f"more than {self._max_pages} pages for {jql!r}: raise the cap")

    async def search(self, jql: str, limit: int) -> list[Json]:
        """One page of full issues for a JQL the caller built from validated parts (Step 5)."""
        body: Json = {"jql": jql, "fields": JIRA_FIELDS, "maxResults": limit}
        page = await self._http.request(
            "POST",
            "/rest/api/3/search/jql",
            json=body,
            retry_5xx=True,  # read-only POST
        )
        return list(page.get("issues", []))

    async def list_updates(self) -> dict[str, datetime]:
        issues = await self._search(f"project = {self._project} ORDER BY key ASC", ["updated"])
        return {i["key"]: parse_jira_datetime(i["fields"]["updated"]) for i in issues}

    async def get_issues(self, keys: Sequence[str]) -> list[Json]:
        bad = [k for k in keys if not _ISSUE_KEY.match(k)]
        if bad:
            raise ValueError(f"invalid issue keys: {bad}")  # JQL is built from validated keys only
        issues: list[Json] = []
        for start in range(0, len(keys), 50):
            batch = ", ".join(keys[start : start + 50])
            jql = f"project = {self._project} AND key in ({batch}) ORDER BY key ASC"
            issues.extend(await self._search(jql, JIRA_FIELDS))
        return issues


class RecordedJira:
    """Serves knowledge/jira/search_jql_page*.json: no network, same shape as LiveJira."""

    def __init__(self, directory: Path) -> None:
        pages = sorted(directory.glob("search_jql_page*.json"))
        if not pages:
            raise AtlassianError(f"no recorded Jira pages in {directory}")
        self._issues = [i for p in pages for i in json.loads(p.read_text("utf-8"))["issues"]]

    async def list_updates(self) -> dict[str, datetime]:
        return {i["key"]: parse_jira_datetime(i["fields"]["updated"]) for i in self._issues}

    async def get_issues(self, keys: Sequence[str]) -> list[Json]:
        wanted = set(keys)
        return [i for i in self._issues if i["key"] in wanted]


# ---------------------------------------------------------------- Confluence


class ConfluenceSource(Protocol):
    async def list_pages(self) -> list[Json]: ...  # storage body + "labels" merged in


class LiveConfluence:
    def __init__(self, http: AtlassianHttp, space_key: str, max_pages: int) -> None:
        self._http, self._space, self._max_pages = http, space_key, max_pages

    async def list_pages(self) -> list[Json]:
        spaces = await self._http.request(
            "GET", "/wiki/api/v2/spaces", params={"keys": self._space}
        )
        if not spaces.get("results"):
            raise AtlassianError(f"Confluence space {self._space!r} not found")
        space_id = spaces["results"][0]["id"]
        url: str | None = f"/wiki/api/v2/spaces/{space_id}/pages?body-format=storage&limit=25"
        pages: list[Json] = []
        for _ in range(self._max_pages):
            if url is None:
                break
            page = await self._http.request("GET", url)
            for item in page.get("results", []):
                # Labels carry access + status, and a label change doesn't bump the page
                # version, so they are fetched on every run.
                item["labels"] = await self._http.request(
                    "GET", f"/wiki/api/v2/pages/{item['id']}/labels", params={"limit": 50}
                )
                pages.append(item)
            url = page.get("_links", {}).get("next")  # relative: /wiki/api/v2/...&cursor=...
        else:
            raise AtlassianError(f"more than {self._max_pages} Confluence pages: raise the cap")
        return pages


class RecordedConfluence:
    def __init__(self, directory: Path) -> None:
        pages = sorted(directory.glob("pages_page*.json"))
        if not pages:
            raise AtlassianError(f"no recorded Confluence pages in {directory}")
        self._pages = [r for p in pages for r in json.loads(p.read_text("utf-8"))["results"]]

    async def list_pages(self) -> list[Json]:
        return self._pages
