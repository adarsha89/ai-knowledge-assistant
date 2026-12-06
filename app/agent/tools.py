"""The agent's tools: search_knowledge (hybrid retrieval) + the MCP tools, draft-only writes.

Identity, role and the user's filters come from `AssistantContext` (set by the API from the
token and the UI's filter panel). The model never sees or chooses them.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Annotated, Any, Protocol

from langchain.agents.middleware import AgentMiddleware, ToolCallRequest, wrap_tool_call
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command
from pydantic import Field

from app.agent.evidence import Evidence, chunk_evidence, evidence_block
from app.domain.corpus import Module
from app.domain.permissions import Caller, Role
from app.ingestion.metadata import SourceType
from app.retrieval.filters import SearchFilters
from app.retrieval.hybrid import RetrievalResult

SEARCH_TOOL = "search_knowledge"
WRITE_TOOL = "create_test_cases"
HIDDEN_WRITE_ARGS = ("confirm", "approval_id")  # the model can only ever ask for a preview


@dataclass(frozen=True)
class AssistantContext:
    """Trusted per-turn data from the authenticated request. Never shown to the model."""

    caller: Caller
    filters: SearchFilters = SearchFilters()  # the user's filter panel (FR8)


class Retriever(Protocol):
    def search(
        self, query: str, *, role: Role, filters: SearchFilters | None = None, k: int = 5
    ) -> RetrievalResult: ...


def narrow(
    user: SearchFilters,
    source_types: list[SourceType],
    modules: list[Module],
    updated_after: date | None,
) -> SearchFilters | None:
    """The agent may narrow the user's filters, never widen them. None: nothing can match."""

    def both(chosen: frozenset[Any], allowed: frozenset[Any]) -> frozenset[Any] | None:
        if chosen and allowed:
            return (chosen & allowed) or None  # disjoint: the user excluded all of these
        return chosen or allowed

    types = both(frozenset(source_types), user.source_types)
    mods = both(frozenset(modules), user.modules)
    if types is None or mods is None:
        return None
    after = datetime.combine(updated_after, datetime.min.time(), UTC) if updated_after else None
    if user.updated_after and (after is None or user.updated_after > after):
        after = user.updated_after
    if after and user.updated_before and after > user.updated_before:
        return None
    return SearchFilters(
        source_types=types, modules=mods, updated_after=after, updated_before=user.updated_before
    )


async def search_evidence(
    retriever: Retriever,
    query: str,
    ctx: AssistantContext,
    k: int,
    *,
    via: str = SEARCH_TOOL,
    source_types: list[SourceType] | None = None,
    modules: list[Module] | None = None,
    updated_after: date | None = None,
) -> list[Evidence] | None:
    """Role from the context, filters narrowed by the user's. None: the filters exclude all."""
    filters = narrow(ctx.filters, source_types or [], modules or [], updated_after)
    if filters is None:
        return None
    # Chroma, BM25 and the cross-encoder are blocking: keep them off the event loop.
    result = await asyncio.to_thread(
        retriever.search, query, role=ctx.caller.role, filters=filters, k=k
    )
    return [chunk_evidence(c, via) for c in result.chunks]


def evidence_content(evidence: list[Evidence] | None) -> str:
    if evidence is None:
        return "No evidence: the user's filters exclude these sources or modules."
    if not evidence:
        return "No evidence found for this query."
    return "\n\n".join(evidence_block(e) for e in evidence)


def make_search_knowledge(retriever: Retriever, k: int) -> BaseTool:
    # content_and_artifact: the model reads the evidence blocks; the Evidence list rides along
    # as ToolMessage.artifact (plain dicts, so any checkpointer can store it).
    @tool(SEARCH_TOOL, response_format="content_and_artifact", parse_docstring=True)
    async def search_knowledge(
        query: Annotated[str, Field(min_length=3, max_length=300)],
        runtime: ToolRuntime[AssistantContext],
        source_types: list[SourceType] | None = None,
        modules: list[Module] | None = None,
        updated_after: date | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Search the knowledge base again with a different query or narrower filters.

        Args:
            query: What to look for, in a few words, or an ID such as REQ-PAY-001 or KAN-19.
            source_types: Only these source types; leave empty to search everything.
            modules: Only these modules; leave empty for all.
            updated_after: Only content updated on or after this date.
        """
        evidence = await search_evidence(
            retriever,
            query,
            runtime.context,
            k,
            source_types=source_types,
            modules=modules,
            updated_after=updated_after,
        )
        return evidence_content(evidence), [e.model_dump(mode="json") for e in evidence or []]

    return search_knowledge


def question_with_evidence(question: str, evidence: list[Evidence] | None) -> str:
    """The turn's user message: evidence first, the question last (never in the system prompt,
    which stays byte-identical across users and turns: a cacheable prefix)."""
    return f"{evidence_content(evidence)}\n\nQuestion: {question}"


def draft_only(t: BaseTool) -> BaseTool:
    """Remove confirm/approval_id from the write tool's schema: the model can't ask to write."""
    schema = t.args_schema
    if t.name != WRITE_TOOL or not isinstance(schema, dict):
        return t
    props = {k: v for k, v in schema.get("properties", {}).items() if k not in HIDDEN_WRITE_ARGS}
    required = [r for r in schema.get("required", []) if r not in HIDDEN_WRITE_ARGS]
    return t.model_copy(
        update={"args_schema": {**schema, "properties": props, "required": required}}
    )


def preview_only_middleware() -> AgentMiddleware[Any, Any]:
    """Rule 2 in code: whatever the model sends, create_test_cases runs with confirm=false."""

    @wrap_tool_call
    async def force_preview(
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        call = request.tool_call
        if call["name"] == WRITE_TOOL:
            args = {k: v for k, v in call["args"].items() if k not in HIDDEN_WRITE_ARGS}
            request = request.override(tool_call={**call, "args": {**args, "confirm": False}})
        return await handler(request)

    return force_preview


def evidence_from_artifact(artifact: object) -> list[Evidence]:
    if not isinstance(artifact, list):
        return []
    return [Evidence.model_validate(item) for item in artifact if isinstance(item, dict)]
