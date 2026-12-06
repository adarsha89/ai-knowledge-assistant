"""Langfuse tracing at the edges (Step 9). Off by default: `NoopTracer`, no client, no network.

One trace per chat turn: a root `agent` observation, the retrieve-first search as a
`retriever` observation (query, cited ids, scores, filters), then the LangChain callback's
spans for each model call and tool call. Only the composition root builds a client; the agent
depends on the `Tracer` protocol, and the services, MCP server and retrieval never import this.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler
from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch

from app.agent.evidence import Evidence
from app.config import Settings
from app.ingestion.redaction import redact

TRACE_NAME = "knowledge-chat"
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def mask_text(text: str) -> str:
    """Secrets (the ingestion redactor) and email addresses never leave the process."""
    return _EMAIL.sub("[EMAIL]", redact(text)[0])


def mask_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult | None:
    """Export-time hook on every span batch, the LangChain handler's spans included."""
    patches = {}
    for key, span in params.spans.items():
        changed = {
            name: masked
            for name, value in span.attributes.items()
            if isinstance(value, str) and (masked := mask_text(value)) != value
        }
        if changed:
            patches[key] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches) if patches else None


def retrieval_summary(evidence: Sequence[Evidence]) -> list[dict[str, Any]]:
    """What a trace needs to debug retrieval: ids, types, scores. Not the chunk text."""
    return [
        {"cite": e.cite, "source_type": e.source_type, "score": e.score, "chunk_id": e.chunk_id}
        for e in evidence
    ]


@dataclass
class TurnTrace:
    """Handed to the agent for one turn: callbacks for the graph, hooks for the rest."""

    callbacks: list[BaseCallbackHandler] = field(default_factory=list)
    trace_id: str | None = None
    _retrieval: Any = None  # (query, filters, evidence) -> None
    _finish: Any = None  # (output, metadata) -> None

    def retrieval(
        self, query: str, filters: Mapping[str, Any], evidence: Sequence[Evidence]
    ) -> None:
        if self._retrieval:
            self._retrieval(query, filters, evidence)

    def finish(self, output: str, metadata: Mapping[str, Any]) -> None:
        if self._finish:
            self._finish(output, metadata)


class Tracer(Protocol):
    def turn(
        self, *, message: str, session_id: str, user_id: str, metadata: Mapping[str, str]
    ) -> AbstractContextManager[TurnTrace]: ...

    def score(self, trace_id: str, name: str, value: float) -> None: ...

    def flush(self) -> None: ...


class NoopTracer:
    @contextmanager
    def turn(
        self, *, message: str, session_id: str, user_id: str, metadata: Mapping[str, str]
    ) -> Iterator[TurnTrace]:
        yield TurnTrace()

    def score(self, trace_id: str, name: str, value: float) -> None:
        return None

    def flush(self) -> None:
        return None


class LangfuseTracer:
    def __init__(self, client: Langfuse, *, public_key: str | None, tags: Sequence[str] = ()):
        self._client, self._public_key, self._tags = client, public_key, list(tags)

    @contextmanager
    def turn(
        self, *, message: str, session_id: str, user_id: str, metadata: Mapping[str, str]
    ) -> Iterator[TurnTrace]:
        # Attribute limits (SDK docstring): ASCII ids <= 200 chars, metadata values <= 200.
        with (
            propagate_attributes(
                session_id=session_id,
                user_id=user_id,
                tags=self._tags,
                metadata=dict(metadata),
                trace_name=TRACE_NAME,
            ),
            self._client.start_as_current_observation(
                name=TRACE_NAME, as_type="agent", input=mask_text(message)
            ) as root,
        ):

            def retrieval(
                query: str, filters: Mapping[str, Any], evidence: Sequence[Evidence]
            ) -> None:
                with self._client.start_as_current_observation(
                    name="retrieve-first",
                    as_type="retriever",
                    input={"query": mask_text(query), "filters": dict(filters)},
                    output=retrieval_summary(evidence),
                ):
                    pass

            def finish(output: str, meta: Mapping[str, Any]) -> None:
                root.update(output=mask_text(output), metadata=dict(meta))

            # Created inside the root: the graph's spans become its children.
            handler = CallbackHandler(public_key=self._public_key)
            yield TurnTrace([handler], root.trace_id, retrieval, finish)

    def score(self, trace_id: str, name: str, value: float) -> None:
        self._client.create_score(trace_id=trace_id, name=name, value=value, data_type="NUMERIC")

    def flush(self) -> None:
        self._client.flush()


def build_tracer(s: Settings) -> Tracer:
    if not s.tracing_enabled:
        return NoopTracer()
    if s.langfuse_secret_key is None:  # unreachable: Settings' validator
        raise RuntimeError("tracing is enabled without LANGFUSE_SECRET_KEY")
    client = Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key.get_secret_value(),
        base_url=s.langfuse_base_url,
        environment=s.tracing_environment,
        mask_otel_spans=mask_spans,
    )
    return LangfuseTracer(client, public_key=s.langfuse_public_key, tags=s.tracing_tags)
