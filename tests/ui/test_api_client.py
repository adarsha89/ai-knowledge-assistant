from collections.abc import Iterator

import httpx
import pytest
import respx

from ui.api_client import ApiClient, ApiError, Citation, citation_markdown

API = "http://api.test"
REPLY = {
    "session_id": "s1",
    "answer": "Refunds [REQ-REF-002].",
    "citations": [
        {
            "cite": "REQ-REF-002",
            "source_type": "requirement",
            "title": "Refund status",
            "locations": ["Refunds"],
            "url": None,
        }
    ],
    "unsupported_citations": [],
    "not_found": False,
    "tools_used": [{"name": "search_knowledge", "is_error": False, "automatic": True}],
    "pending_approval": None,
    "prompt_version": "assistant_system@v1#a/b",
}


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=API, assert_all_called=False) as router:
        yield router


def test_chat_sends_token_and_filters(api: respx.MockRouter) -> None:
    route = api.post("/chat").respond(json=REPLY)
    reply = ApiClient(API, "qa-token").chat("s1", "refunds?", ["jira"], ["refunds"])
    assert reply.citations[0].cite == "REQ-REF-002"
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer qa-token"
    assert b'"filters":{"source_types":["jira"],"modules":["refunds"]}' in request.content


@pytest.mark.parametrize(
    ("response", "status", "message"),
    [
        (httpx.Response(401), 401, "check the token"),
        (httpx.Response(422, json={"detail": [{"msg": "too long"}]}), 422, "too long"),
        (
            httpx.Response(
                409, json={"error": "approval_used", "message": "approval already used"}
            ),
            409,
            "already used",
        ),
        (
            httpx.Response(503, json={"detail": "the language model is not reachable"}),
            503,
            "not reachable",
        ),
        (httpx.Response(500, text="boom"), 500, "boom"),
    ],
)
def test_errors_become_readable_messages(
    api: respx.MockRouter, response: httpx.Response, status: int, message: str
) -> None:
    api.post("/chat").mock(return_value=response)
    with pytest.raises(ApiError) as error:
        ApiClient(API, "t").chat("s1", "q", [], [])
    assert error.value.status == status and message in error.value.message


@pytest.mark.parametrize(
    ("side_effect", "status"), [(httpx.ReadTimeout("slow"), 504), (httpx.ConnectError("down"), 503)]
)
def test_timeouts_and_connection_errors(
    api: respx.MockRouter, side_effect: Exception, status: int
) -> None:
    api.post("/chat").mock(side_effect=side_effect)
    with pytest.raises(ApiError) as error:
        ApiClient(API, "t").chat("s1", "q", [], [])
    assert error.value.status == status


def test_decide(api: respx.MockRouter) -> None:
    route = api.post("/approvals/appr-1").respond(
        json={"approval_id": "appr-1", "status": "used", "issue_keys": ["OFFLINE-1"]}
    )
    assert ApiClient(API, "t").decide("appr-1", "approve").issue_keys == ["OFFLINE-1"]
    assert route.calls.last.request.content == b'{"decision":"approve"}'


def test_citation_markdown() -> None:
    linked = Citation(
        cite="KAN-19", source_type="jira", title="Status", locations=[], url="https://x/KAN-19"
    )
    assert citation_markdown(linked) == "[KAN-19](https://x/KAN-19) Status (jira)"
    mention = Citation(
        cite="REQ-REF-001",
        source_type="confluence",
        title="Refund rules v2",
        locations=["Eligibility"],
        url=None,
        mentioned_in="131519",
    )
    assert citation_markdown(mention) == (
        "`REQ-REF-001` Refund rules v2 (confluence) · Eligibility — mentioned in `131519`"
    )
