"""The UI's only way to the backend: typed calls to the FastAPI app (no app imports)."""

from datetime import datetime
from typing import Any, Literal

import httpx
from pydantic import BaseModel


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


class Citation(BaseModel):
    cite: str
    source_type: str
    title: str
    locations: list[str]
    url: str | None
    mentioned_in: str | None = None


class Draft(BaseModel):
    title: str
    story_key: str
    requirement_ids: list[str]
    type: str
    priority: str
    steps: list[str]
    expected_result: str


class PendingApproval(BaseModel):
    approval_id: str
    expires_at: datetime
    test_cases: list[Draft]


class ToolUse(BaseModel):
    name: str
    is_error: bool
    automatic: bool


class ChatReply(BaseModel):
    session_id: str
    answer: str
    citations: list[Citation]
    unsupported_citations: list[str]
    not_found: bool
    tools_used: list[ToolUse]
    pending_approval: PendingApproval | None
    prompt_version: str


class DecisionResult(BaseModel):
    approval_id: str
    status: str
    issue_keys: list[str] = []


def _message(response: httpx.Response) -> str:
    try:
        body: Any = response.json()
    except ValueError:
        return response.text[:200] or response.reason_phrase
    if isinstance(body, dict):
        detail = body.get("message") or body.get("detail")
        if isinstance(detail, list):  # FastAPI 422: [{"loc": ..., "msg": ...}]
            return "; ".join(str(d.get("msg", d)) for d in detail)
        if detail:
            return str(detail)
    return response.reason_phrase


class ApiClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout_s: float = 180.0,  # local models are slow: see the latency table in guidance
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout_s,
            transport=transport,
        )

    def _call(self, method: str, path: str, json: Any = None) -> Any:
        try:
            response = self._http.request(method, path, json=json)
        except httpx.TimeoutException:
            raise ApiError(504, "the assistant took too long to answer") from None
        except httpx.TransportError:
            raise ApiError(503, "the API is not reachable; is `fastapi dev` running?") from None
        if response.status_code == 401:
            raise ApiError(401, "invalid or missing token: check the token in the sidebar")
        if response.is_error:
            raise ApiError(response.status_code, _message(response))
        return response.json()

    def chat(
        self, session_id: str, message: str, source_types: list[str], modules: list[str]
    ) -> ChatReply:
        body = {
            "session_id": session_id,
            "message": message,
            "filters": {"source_types": source_types, "modules": modules},
        }
        return ChatReply.model_validate(self._call("POST", "/chat", body))

    def decide(self, approval_id: str, decision: Literal["approve", "reject"]) -> DecisionResult:
        result = self._call("POST", f"/approvals/{approval_id}", {"decision": decision})
        return DecisionResult.model_validate(result)

    def close(self) -> None:
        self._http.close()


def citation_markdown(c: Citation) -> str:
    """`[KAN-19](url) Payment status … · location`: clickable when the source has a URL."""
    label = f"[{c.cite}]({c.url})" if c.url else f"`{c.cite}`"
    where = f" · {', '.join(c.locations[:3])}" if c.locations else ""
    via = f" — mentioned in `{c.mentioned_in}`" if c.mentioned_in else ""
    return f"{label} {c.title} ({c.source_type}){where}{via}"
