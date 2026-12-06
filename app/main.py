"""FR8 HTTP adapter: contract, auth, dependency injection, error mapping. No agent logic.

`uv run fastapi dev app/main.py` (or `fastapi run`). Every route except /health needs a demo
bearer token from APP_DEMO_USERS; the caller's user and role come only from that token.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Literal, Protocol

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, ConfigDict, Field

from app.agent.assistant import ChatResult, PendingApproval
from app.agent.evidence import Citation
from app.agent.wiring import AssistantRuntime, open_runtime
from app.config import Settings, get_settings
from app.domain.approvals import Approval, ApprovalStatus
from app.domain.corpus import Module
from app.domain.errors import ApprovalError, ServiceError
from app.domain.permissions import Caller, Role, find_demo_user
from app.ingestion.errors import CorpusError
from app.ingestion.metadata import SourceType
from app.ingestion.pipeline import Summary
from app.retrieval.filters import SearchFilters
from app.services.test_case_writer import Created, TestCaseDraft

log = logging.getLogger(__name__)


class Backend(Protocol):
    """What the API needs. AssistantRuntime + the create service satisfy it; tests fake it."""

    async def chat(
        self, message: str, *, session_id: str, caller: Caller, filters: SearchFilters
    ) -> ChatResult: ...

    async def reingest(self, sources: Sequence[SourceType]) -> list[Summary]: ...

    def approval(self, approval_id: str, caller: Caller) -> Approval: ...

    async def approve(self, approval_id: str, caller: Caller) -> Created: ...

    def reject(self, approval_id: str, caller: Caller) -> Approval: ...


class RuntimeBackend:
    """Adapts the AssistantRuntime (agent + services) to the Backend protocol."""

    def __init__(self, runtime: AssistantRuntime) -> None:
        self._rt = runtime
        self._ingesting = asyncio.Lock()

    async def chat(
        self, message: str, *, session_id: str, caller: Caller, filters: SearchFilters
    ) -> ChatResult:
        return await self._rt.agent.chat(
            message, session_id=session_id, caller=caller, filters=filters
        )

    async def reingest(self, sources: Sequence[SourceType]) -> list[Summary]:
        if self._ingesting.locked():
            raise HTTPException(status.HTTP_409_CONFLICT, detail="ingestion already running")
        async with self._ingesting:
            return await self._rt.reingest(sources)

    def approval(self, approval_id: str, caller: Caller) -> Approval:
        return self._rt.services.create.approval(approval_id, caller)

    async def approve(self, approval_id: str, caller: Caller) -> Created:
        return await self._rt.services.create.approve(approval_id, caller)

    def reject(self, approval_id: str, caller: Caller) -> Approval:
        return self._rt.services.create.reject(approval_id, caller)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Startup builds everything once and fails fast: prompt vars, index, repo checkout.
    async with open_runtime(get_settings()) as runtime:
        app.state.backend = RuntimeBackend(runtime)
        yield


app = FastAPI(title="ShopFlow Knowledge Assistant", version="0.1.0", lifespan=lifespan)
api = APIRouter()


# --- Contract ---------------------------------------------------------------------------
class ChatFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_types: list[SourceType] = Field(default_factory=list, max_length=6)
    modules: list[Module] = Field(default_factory=list, max_length=8)


class ChatRequest(BaseModel):
    # extra="forbid": a body with role, user or system_prompt is a 422 — a client can't pick
    # an identity or change the prompt.
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    message: str = Field(min_length=1, max_length=2000)
    filters: ChatFilters = ChatFilters()


class ToolUse(BaseModel):
    name: str
    is_error: bool
    automatic: bool


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[Citation]
    unsupported_citations: list[str]
    not_found: bool
    tools_used: list[ToolUse]  # names only: args and results stay server-side (traces)
    pending_approval: PendingApproval | None
    prompt_version: str


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: list[SourceType] = Field(default_factory=list)  # empty: all sources


class ApprovalView(BaseModel):
    approval_id: str
    status: ApprovalStatus
    expires_at: datetime
    test_cases: list[TestCaseDraft]
    result: str | None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]


class DecisionResult(BaseModel):
    approval_id: str
    status: ApprovalStatus
    issue_keys: list[str] = []


# --- Dependencies (the seams tests override) --------------------------------------------
_bearer = HTTPBearer(auto_error=False)  # our own 401 with a WWW-Authenticate header


def current_caller(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Caller:
    """FR7: user and role come from the demo token, never from the body or the message."""
    user = find_demo_user(creds.credentials, settings.demo_users) if creds else None
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Caller(user=user.user, role=user.role)


def admin_caller(caller: Annotated[Caller, Depends(current_caller)]) -> Caller:
    if caller.role is not Role.ADMIN:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="admin only")
    return caller


def get_backend(request: Request) -> Backend:
    backend: Backend | None = getattr(request.app.state, "backend", None)
    if backend is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="assistant not ready")
    return backend


CallerDep = Annotated[Caller, Depends(current_caller)]
BackendDep = Annotated[Backend, Depends(get_backend)]


# --- Error mapping: domain errors -> HTTP, never a stack trace ----------------------------
_STATUS = {
    "invalid_argument": status.HTTP_422_UNPROCESSABLE_CONTENT,
    "not_found": status.HTTP_404_NOT_FOUND,
    "approval_not_found": status.HTTP_404_NOT_FOUND,
    "not_requester": status.HTTP_404_NOT_FOUND,  # someone else's approval doesn't exist for you
    "permission_denied": status.HTTP_403_FORBIDDEN,
    "upstream_error": status.HTTP_502_BAD_GATEWAY,
}


@app.exception_handler(ServiceError)
async def service_error(_: Request, error: ServiceError) -> JSONResponse:
    code = status.HTTP_409_CONFLICT if isinstance(error, ApprovalError) else 400
    code = _STATUS.get(error.code, code)
    return JSONResponse({"error": error.code, "message": error.message}, status_code=code)


# --- Routes -----------------------------------------------------------------------------
@api.get("/health")
async def health(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, str]:
    return {"status": "ok", "source_mode": settings.source_mode}


@api.post("/chat")
async def chat(body: ChatRequest, caller: CallerDep, backend: BackendDep) -> ChatResponse:
    filters = SearchFilters(
        source_types=frozenset(body.filters.source_types), modules=frozenset(body.filters.modules)
    )
    try:
        result = await backend.chat(
            body.message, session_id=body.session_id, caller=caller, filters=filters
        )
    except GraphRecursionError:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="the assistant needed too many steps; ask a narrower question",
        ) from None
    except (httpx.ConnectError, ConnectionError):
        log.warning("model unreachable", exc_info=True)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail="the language model is not reachable"
        ) from None
    return ChatResponse(
        session_id=body.session_id,
        answer=result.answer,
        citations=result.citations,
        unsupported_citations=result.unsupported_citations,
        not_found=result.not_found,
        tools_used=[
            ToolUse(name=t.name, is_error=t.is_error, automatic=t.automatic)
            for t in result.tool_calls
        ],
        pending_approval=result.pending_approval,
        prompt_version=result.prompt_version,
    )


@api.post("/ingest")
async def ingest(
    body: IngestRequest,
    _: Annotated[Caller, Depends(admin_caller)],
    backend: BackendDep,
) -> list[Summary]:
    try:
        return await backend.reingest(body.sources or list(SourceType))
    except CorpusError as error:  # a configuration problem: say what to fix
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(error)) from None


@api.get("/approvals/{approval_id}")
async def get_approval(approval_id: str, caller: CallerDep, backend: BackendDep) -> ApprovalView:
    a = backend.approval(approval_id, caller)
    drafts = [TestCaseDraft.model_validate(d) for d in a.payload]
    return ApprovalView(
        approval_id=a.id,
        status=a.status,
        expires_at=a.expires_at,
        test_cases=drafts,
        result=a.result,
    )


@api.post("/approvals/{approval_id}")
async def decide(
    approval_id: str, body: Decision, caller: CallerDep, backend: BackendDep
) -> DecisionResult:
    """The human step: approve writes the exact stored preview once; reject closes it."""
    if body.decision == "reject":
        rejected = backend.reject(approval_id, caller)
        return DecisionResult(approval_id=approval_id, status=rejected.status)
    created = await backend.approve(approval_id, caller)
    return DecisionResult(
        approval_id=approval_id, status=ApprovalStatus.USED, issue_keys=created.issue_keys
    )


app.include_router(api)
