"""Shared test helpers (plain code, not fixtures): callers, a fake clock, git."""

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dc_field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from app.domain.permissions import Caller, Role
from app.retrieval.filters import SearchFilters
from app.retrieval.hybrid import RetrievalResult, RetrievedChunk, Strategy
from app.services.test_case_writer import TestCaseDraft

QA = Caller("alice", Role.QA)
ADMIN = Caller("root", Role.ADMIN)
DraftFactory = Callable[..., TestCaseDraft]  # the `draft` fixture: draft(type="boundary")
GIT = shutil.which("git") or "git"


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(  # noqa: S603
        [GIT, *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


class ScriptedChatModel(GenericFakeChatModel):
    """A chat model with a fixed script of replies that records what it was sent.

    `bind_tools` returns self: the agent binds its tools, the script decides the calls.
    """

    seen: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def script(*replies: AIMessage) -> ScriptedChatModel:
    return ScriptedChatModel(messages=iter(replies))


def call(name: str, call_id: str = "c1", **args: Any) -> AIMessage:
    """An AIMessage that asks for one tool call."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def chunk(source_id: str, text: str, **meta: Any) -> RetrievedChunk:
    metadata = {
        "source_id": source_id,
        "source_type": "requirement",
        "title": f"title of {source_id}",
        "location": "",
        "access": "internal",
        "updated_at": "2026-11-01T00:00:00+00:00",
        **meta,
    }
    return RetrievedChunk(f"{source_id}#0", text, metadata, 0.9, 1, 1)


@dataclass
class StubRetriever:
    """Fixed chunks; records each search's query, role and filters."""

    chunks: tuple[RetrievedChunk, ...] = ()
    calls: list[tuple[str, Role, SearchFilters]] = dc_field(default_factory=list)

    def search(
        self, query: str, *, role: Role, filters: SearchFilters | None = None, k: int = 5
    ) -> RetrievalResult:
        filters = filters or SearchFilters()
        self.calls.append((query, role, filters))
        return RetrievalResult(query, role, filters, Strategy.HYBRID_RERANK, True, self.chunks[:k])


class StructuredScript(ScriptedChatModel):
    """`with_structured_output(..., include_raw=True)` replays fixed {raw, parsed, error} dicts."""

    outputs: list[dict[str, Any]] = Field(default_factory=list)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        replies = iter(self.outputs)

        def answer(messages: list[BaseMessage]) -> dict[str, Any]:
            self.seen.append(list(messages))
            return next(replies)

        return RunnableLambda(answer)


def structured(parsed: Any = None, error: Exception | None = None) -> dict[str, Any]:
    return {"raw": AIMessage("{...}"), "parsed": parsed, "parsing_error": error}
