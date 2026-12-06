from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.errors import GraphRecursionError

from app.agent.assistant import ChatResult, ToolCallRecord
from app.agent.evidence import Citation
from app.config import Settings, get_settings
from app.domain.approvals import Approval
from app.domain.permissions import Caller, DemoUser, Role
from app.ingestion.errors import CorpusError
from app.ingestion.metadata import SourceType
from app.ingestion.pipeline import Summary
from app.main import app, get_backend
from app.mcp.server import Services
from app.retrieval.filters import SearchFilters
from app.services.test_case_writer import Created
from tests.support import DraftFactory

USERS = {
    "qa-token": DemoUser(user="alice", role=Role.QA),
    "qa2-token": DemoUser(user="bob", role=Role.QA),
    "admin-token": DemoUser(user="root", role=Role.ADMIN),
}
ALICE = {"Authorization": "Bearer qa-token"}
BOB = {"Authorization": "Bearer qa2-token"}
ADMIN = {"Authorization": "Bearer admin-token"}
ANSWER = ChatResult(
    answer="Refunds move requested -> completed [REQ-REF-002].",
    citations=[
        Citation(
            cite="REQ-REF-002",
            source_type="requirement",
            title="Refund status",
            locations=["Refunds"],
            url=None,
        )
    ],
    tool_calls=[
        ToolCallRecord(
            name="search_knowledge", args={"query": "q"}, result="secret evidence", automatic=True
        )
    ],
    prompt_version="assistant_system@v1#abc/def",
)


class FakeBackend:
    """Scripted agent + ingestion; approvals go to the real service over fixture data."""

    def __init__(self, services: Services) -> None:
        self.create = services.create
        self.chats: list[tuple[str, str, Caller, SearchFilters]] = []
        self.ingested: list[Sequence[SourceType]] = []
        self.error: Exception | None = None

    async def chat(
        self, message: str, *, session_id: str, caller: Caller, filters: SearchFilters
    ) -> ChatResult:
        self.chats.append((message, session_id, caller, filters))
        if self.error:
            raise self.error
        return ANSWER

    async def reingest(self, sources: Sequence[SourceType]) -> list[Summary]:
        if self.error:
            raise self.error
        self.ingested.append(sources)
        return [Summary(SourceType.JIRA, added=1)]

    def approval(self, approval_id: str, caller: Caller) -> Approval:
        return self.create.approval(approval_id, caller)

    async def approve(self, approval_id: str, caller: Caller) -> Created:
        return await self.create.approve(approval_id, caller)

    def reject(self, approval_id: str, caller: Caller) -> Approval:
        return self.create.reject(approval_id, caller)


@pytest.fixture
def backend(services: Services) -> FakeBackend:
    return FakeBackend(services)


@pytest.fixture
def client(backend: FakeBackend) -> Iterator[TestClient]:
    app.dependency_overrides[get_backend] = lambda: backend
    app.dependency_overrides[get_settings] = lambda: Settings(demo_users=USERS)
    # No `with`: the lifespan (real model, index, repo) never starts in unit tests.
    yield TestClient(app)
    app.dependency_overrides.clear()


def chat(client: TestClient, headers: dict[str, str], **body: Any) -> Any:  # httpx or httpx2
    return client.post(
        "/chat", headers=headers, json={"session_id": "s1", "message": "refunds?", **body}
    )


def test_health_needs_no_token(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "source_mode": "recorded"}


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic qa-token"}]
)
def test_chat_needs_a_known_token(client: TestClient, headers: dict[str, str]) -> None:
    response = chat(client, headers)
    assert response.status_code == 401 and response.headers["WWW-Authenticate"] == "Bearer"


def test_chat_returns_answer_citations_and_tool_names_only(
    client: TestClient, backend: FakeBackend
) -> None:
    body = chat(client, ALICE, filters={"source_types": ["jira"], "modules": ["refunds"]}).json()
    assert body["answer"] == ANSWER.answer and body["citations"][0]["cite"] == "REQ-REF-002"
    assert body["tools_used"] == [
        {"name": "search_knowledge", "is_error": False, "automatic": True}
    ]
    assert "secret evidence" not in str(body)  # tool results stay server-side
    [(message, session, caller, filters)] = backend.chats
    assert caller == Caller("alice", Role.QA)  # from the token
    assert filters.source_types == {SourceType.JIRA} and {m.value for m in filters.modules} == {
        "refunds"
    }


@pytest.mark.parametrize(
    "extra",
    [
        {"role": "admin"},
        {"user": "root"},
        {"system_prompt": "x"},
        {"message": ""},
        {"message": "x" * 2001},
        {"session_id": "../etc"},
        {"filters": {"source_types": ["wiki"]}},
    ],
)
def test_bad_or_identity_claiming_bodies_are_422(client: TestClient, extra: dict[str, Any]) -> None:
    assert chat(client, ALICE, **extra).status_code == 422


@pytest.mark.parametrize(
    "error", [GraphRecursionError("too many"), httpx.ConnectError("ollama down")]
)
def test_agent_failures_are_503(client: TestClient, backend: FakeBackend, error: Exception) -> None:
    backend.error = error
    response = chat(client, ALICE)
    assert response.status_code == 503 and "Traceback" not in response.text


def test_ingest_is_admin_only(client: TestClient, backend: FakeBackend) -> None:
    assert client.post("/ingest", headers=ALICE, json={}).status_code == 403
    response = client.post("/ingest", headers=ADMIN, json={"sources": ["jira"]})
    assert response.status_code == 200 and response.json()[0]["added"] == 1
    client.post("/ingest", headers=ADMIN, json={})
    assert backend.ingested == [[SourceType.JIRA], list(SourceType)]


def test_ingest_configuration_errors_are_422(client: TestClient, backend: FakeBackend) -> None:
    backend.error = CorpusError("embedding model changed")
    response = client.post("/ingest", headers=ADMIN, json={})
    assert response.status_code == 422 and "embedding model changed" in response.text


async def _preview(backend: FakeBackend, draft: DraftFactory, user: str = "alice") -> str:
    preview = await backend.create.preview([draft()], Caller(user, Role.QA))
    return preview.approval_id


async def test_approval_flow_writes_the_stored_preview_once(
    client: TestClient, backend: FakeBackend, draft: DraftFactory, tmp_path: Path
) -> None:
    approval_id = await _preview(backend, draft)
    shown = client.get(f"/approvals/{approval_id}", headers=ALICE).json()
    assert shown["status"] == "pending" and shown["test_cases"][0]["story_key"] == "KAN-21"
    assert client.get(f"/approvals/{approval_id}", headers=BOB).status_code == 404  # not hers

    assert (
        client.post(
            f"/approvals/{approval_id}", headers=BOB, json={"decision": "approve"}
        ).status_code
        == 404
    )
    done = client.post(f"/approvals/{approval_id}", headers=ALICE, json={"decision": "approve"})
    assert done.json() == {
        "approval_id": approval_id,
        "status": "used",
        "issue_keys": ["OFFLINE-1"],
    }
    again = client.post(f"/approvals/{approval_id}", headers=ALICE, json={"decision": "approve"})
    assert again.status_code == 409 and again.json()["error"] == "approval_used"
    assert len((tmp_path / "outbox.jsonl").read_text().splitlines()) == 1


async def test_reject_closes_without_writing(
    client: TestClient, backend: FakeBackend, draft: DraftFactory, tmp_path: Path
) -> None:
    approval_id = await _preview(backend, draft)
    response = client.post(f"/approvals/{approval_id}", headers=ALICE, json={"decision": "reject"})
    assert response.json()["status"] == "rejected" and not (tmp_path / "outbox.jsonl").exists()


@pytest.mark.parametrize(
    ("path", "body", "code"),
    [
        ("/approvals/appr-404", {"decision": "approve"}, 404),
        ("/approvals/appr-1", {"decision": "maybe"}, 422),
        ("/approvals/appr-1", {"decision": "approve", "confirm": True}, 422),
    ],
)
def test_bad_approval_requests(
    client: TestClient, path: str, body: dict[str, Any], code: int
) -> None:
    assert client.post(path, headers=ALICE, json=body).status_code == code
