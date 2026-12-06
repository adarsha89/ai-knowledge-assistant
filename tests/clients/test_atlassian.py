import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from app.clients.atlassian import (
    AtlassianError,
    AtlassianHttp,
    LiveConfluence,
    LiveJira,
    verify_credentials,
)
from app.config import PROJECT_ROOT

SITE = "https://example.atlassian.net"
RECORDED = json.loads((PROJECT_ROOT / "knowledge/jira/search_jql_page1.json").read_text())


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(base_url=SITE, auth=httpx.BasicAuth("qa@example.com", "tok")) as c:
        yield c


@respx.mock
async def test_jira_paginates_with_next_page_token(client: httpx.AsyncClient) -> None:
    first = {"issues": RECORDED["issues"][:20], "nextPageToken": "abc", "isLast": False}
    second = {"issues": RECORDED["issues"][20:], "isLast": True}
    route = respx.post(f"{SITE}/rest/api/3/search/jql").mock(
        side_effect=[httpx.Response(200, json=first), httpx.Response(200, json=second)]
    )
    updates = await LiveJira(AtlassianHttp(client), "KAN", max_pages=5).list_updates()
    assert len(updates) == 34 and route.call_count == 2
    assert json.loads(route.calls[1].request.content)["nextPageToken"] == "abc"
    assert route.calls[0].request.headers["Authorization"].startswith("Basic ")


@respx.mock
async def test_429_waits_for_retry_after_then_succeeds(client: httpx.AsyncClient) -> None:
    respx.post(f"{SITE}/rest/api/3/search/jql").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "2"}),
            httpx.Response(200, json={"issues": [], "isLast": True}),
        ]
    )
    sleep = FakeSleep()
    await LiveJira(AtlassianHttp(client, sleep=sleep), "KAN", max_pages=5).list_updates()
    assert sleep.calls == [2.0]


@respx.mock
async def test_5xx_gives_up_after_max_attempts(client: httpx.AsyncClient) -> None:
    route = respx.post(f"{SITE}/rest/api/3/search/jql").mock(return_value=httpx.Response(503))
    sleep = FakeSleep()
    with pytest.raises(AtlassianError, match="503"):
        await LiveJira(AtlassianHttp(client, sleep=sleep), "KAN", max_pages=5).list_updates()
    assert route.call_count == 3 and sleep.calls == [2.0, 4.0]


@respx.mock
async def test_401_is_mapped_without_leaking_the_token(client: httpx.AsyncClient) -> None:
    respx.post(f"{SITE}/rest/api/3/search/jql").mock(return_value=httpx.Response(401))
    with pytest.raises(AtlassianError, match="ATLASSIAN_API_TOKEN") as error:
        await LiveJira(AtlassianHttp(client), "KAN", max_pages=5).list_updates()
    assert "tok" not in str(error.value).replace("TOKEN", "")


async def test_invalid_issue_keys_never_reach_jql(client: httpx.AsyncClient) -> None:
    with pytest.raises(ValueError, match="invalid issue keys"):
        await LiveJira(AtlassianHttp(client), "KAN", max_pages=5).get_issues(
            ["KAN-1) OR project = SECRET"]
        )


@respx.mock
async def test_page_cap_stops_runaway_pagination(client: httpx.AsyncClient) -> None:
    endless = {"issues": [], "nextPageToken": "again", "isLast": False}
    respx.post(f"{SITE}/rest/api/3/search/jql").mock(return_value=httpx.Response(200, json=endless))
    with pytest.raises(AtlassianError, match="more than 2 pages"):
        await LiveJira(AtlassianHttp(client), "KAN", max_pages=2).list_updates()


@respx.mock
async def test_confluence_follows_cursor_and_merges_labels(client: httpx.AsyncClient) -> None:
    respx.get(f"{SITE}/wiki/api/v2/spaces", params={"keys": "SF"}).mock(
        return_value=httpx.Response(200, json={"results": [{"id": "9"}]})
    )
    respx.get(f"{SITE}/wiki/api/v2/spaces/9/pages").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "results": [{"id": "1"}],
                    "_links": {"next": "/wiki/api/v2/spaces/9/pages?cursor=c2"},
                },
            ),
            httpx.Response(200, json={"results": [{"id": "2"}], "_links": {}}),
        ]
    )
    respx.get(url__regex=rf"{SITE}/wiki/api/v2/pages/\d+/labels.*").mock(
        return_value=httpx.Response(200, json={"results": [{"name": "access-internal"}]})
    )
    pages = await LiveConfluence(AtlassianHttp(client), "SF", max_pages=5).list_pages()
    assert [p["id"] for p in pages] == ["1", "2"]
    assert pages[0]["labels"]["results"][0]["name"] == "access-internal"


@respx.mock
async def test_a_creating_post_is_not_retried_on_5xx(client: httpx.AsyncClient) -> None:
    """The issue may exist after a 502: retrying would create a duplicate (Step 5)."""
    route = respx.post(f"{SITE}/rest/api/3/issue").mock(return_value=httpx.Response(502))
    sleep = FakeSleep()
    with pytest.raises(AtlassianError, match="502"):
        await AtlassianHttp(client, sleep=sleep).request("POST", "/rest/api/3/issue", json={})
    assert route.call_count == 1 and sleep.calls == []


@respx.mock
async def test_a_creating_post_is_retried_on_429(client: httpx.AsyncClient) -> None:
    route = respx.post(f"{SITE}/rest/api/3/issue").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "1"}),
            httpx.Response(201, json={"key": "KAN-200"}),
        ]
    )
    result = await AtlassianHttp(client, sleep=FakeSleep()).request("POST", "/rest/api/3/issue")
    assert result == {"key": "KAN-200"} and route.call_count == 2


@respx.mock
async def test_empty_success_body_is_an_empty_dict(client: httpx.AsyncClient) -> None:
    respx.post(f"{SITE}/rest/api/3/issueLink").mock(return_value=httpx.Response(201))
    assert await AtlassianHttp(client).request("POST", "/rest/api/3/issueLink", json={}) == {}


@respx.mock
async def test_a_rejected_token_fails_before_any_sync(client: httpx.AsyncClient) -> None:
    # Jira's search would answer 200 with no issues; /myself says what's really wrong.
    respx.get(f"{SITE}/rest/api/3/myself").mock(return_value=httpx.Response(401))
    with pytest.raises(AtlassianError, match="ATLASSIAN_API_TOKEN"):
        await verify_credentials(AtlassianHttp(client))


@respx.mock
async def test_valid_credentials_pass(client: httpx.AsyncClient) -> None:
    respx.get(f"{SITE}/rest/api/3/myself").mock(
        return_value=httpx.Response(200, json={"accountId": "abc"})
    )
    await verify_credentials(AtlassianHttp(client))


@respx.mock
async def test_an_anonymous_answer_is_rejected(client: httpx.AsyncClient) -> None:
    respx.get(f"{SITE}/rest/api/3/myself").mock(return_value=httpx.Response(200, json={}))
    with pytest.raises(AtlassianError, match="did not identify"):
        await verify_credentials(AtlassianHttp(client))
