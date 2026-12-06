from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langfuse import Langfuse
from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError

from app.agent.assistant import KnowledgeAgent
from app.agent.evidence import Evidence
from app.agent.tools import SEARCH_TOOL
from app.config import Settings, get_settings
from app.mcp.server import Services
from app.observability import (
    TRACE_NAME,
    LangfuseTracer,
    NoopTracer,
    TurnTrace,
    build_tracer,
    mask_spans,
    mask_text,
)
from app.prompts.registry import get_prompt
from tests.support import QA, StubRetriever, call, chunk, script


class RecordingTracer:
    """Records what the agent reports; a real LangfuseTracer is never built in tests."""

    def __init__(self) -> None:
        self.turns: list[dict[str, Any]] = []
        self.retrievals: list[tuple[str, dict[str, Any], list[str]]] = []
        self.finished: list[tuple[str, dict[str, Any]]] = []
        self.scores: list[tuple[str, str, float]] = []

    @contextmanager
    def turn(
        self, *, message: str, session_id: str, user_id: str, metadata: Mapping[str, str]
    ) -> Iterator[TurnTrace]:
        self.turns.append({"message": message, "session": session_id, "user": user_id, **metadata})

        def retrieval(q: str, f: Mapping[str, Any], ev: Sequence[Evidence]) -> None:
            self.retrievals.append((q, dict(f), [e.cite for e in ev]))

        def finish(output: str, meta: Mapping[str, Any]) -> None:
            self.finished.append((output, dict(meta)))

        yield TurnTrace([], "trace-1", retrieval, finish)

    def score(self, trace_id: str, name: str, value: float) -> None:
        self.scores.append((trace_id, name, value))

    def flush(self) -> None:
        return None


async def test_a_turn_reports_retrieval_answer_and_scores(services: Services) -> None:
    tracer = RecordingTracer()
    retriever = StubRetriever((chunk("REQ-REF-001", "30 days"),))
    model = script(AIMessage("30 days [REQ-REF-001] and [REQ-XYZ-999]."))
    agent = KnowledgeAgent(model, retriever, services, get_prompt().render(), tracer=tracer)

    await agent.chat("Refund window?", session_id="s1", caller=QA)

    [turn] = tracer.turns
    assert (turn["session"], turn["user"], turn["role"]) == ("s1", QA.user, "qa")
    assert turn["prompt_version"].startswith("assistant_system@v4#")
    assert tracer.retrievals == [("Refund window?", {}, ["REQ-REF-001"])]
    [(output, meta)] = tracer.finished
    assert output.startswith("30 days") and meta["citations"] == ["REQ-REF-001"]
    assert meta["unsupported_citations"] == ["REQ-XYZ-999"]
    assert tracer.scores == [
        ("trace-1", "unsupported_citations", 1),
        ("trace-1", "not_found", 0.0),
    ]


def test_tracing_is_off_by_default() -> None:
    assert isinstance(build_tracer(get_settings()), NoopTracer)
    with NoopTracer().turn(message="m", session_id="s", user_id="u", metadata={}) as t:
        t.retrieval("q", {}, [])
        t.finish("a", {})
        assert t.callbacks == [] and t.trace_id is None


def test_tracing_needs_both_keys() -> None:
    with pytest.raises(ValidationError, match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"):
        Settings(tracing_enabled=True, _env_file=None)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("mail ana@example.com now", "mail [EMAIL] now"),
        ('api_key = "pf_test_FAKE12345678"', "[REDACTED]"),
        ("Refund within 30 days [REQ-REF-001]", "Refund within 30 days [REQ-REF-001]"),
    ],
)
def test_mask_text(text: str, masked: str) -> None:
    assert masked in mask_text(text)
    assert "ana@example.com" not in mask_text(text) and "FAKE12345678" not in mask_text(text)


def span(span_id: str, attributes: dict[str, str | int]) -> tuple[OtelSpanIdentifier, OtelSpanData]:
    key = OtelSpanIdentifier(trace_id="0" * 32, span_id=span_id)
    data = OtelSpanData(
        trace_id="0" * 32,
        span_id=span_id,
        parent_span_id=None,
        name="llm",
        instrumentation_scope_name=None,
        instrumentation_scope_version=None,
        attributes=attributes,
        resource_attributes={},
    )
    return key, data


def test_mask_spans_patches_only_changed_attributes() -> None:
    a, b = span("a" * 16, {"x": "ana@example.com", "n": 3}), span("b" * 16, {"y": "ok"})
    result = mask_spans(params=MaskOtelSpansParams(spans=dict([a, b])))
    assert result is not None and list(result.span_patches) == [a[0]]
    patch = result.span_patches[a[0]]
    assert patch is not None and patch.set_attributes == {"x": "[EMAIL]"}


def _attr(span: ReadableSpan, name: str) -> Any:
    return (span.attributes or {}).get(name)


async def test_the_real_langfuse_tracer_exports_one_masked_trace(services: Services) -> None:
    """The real SDK end to end, offline: spans go to an in-memory OTel exporter and the
    score API to an httpx MockTransport. Proves the trace tree Langfuse would show."""
    exporter = InMemorySpanExporter()
    requests: list[httpx.Request] = []

    def api(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={})

    client = Langfuse(
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        base_url="http://langfuse.invalid",
        environment="test",
        span_exporter=exporter,
        mask_otel_spans=mask_spans,
        httpx_client=httpx.Client(transport=httpx.MockTransport(api)),
    )
    tracer = LangfuseTracer(client, public_key="pk-lf-test", tags=["test"])
    model = script(
        call(SEARCH_TOOL, query="refund window"),
        AIMessage("30 days [REQ-REF-001]. Questions: ana@example.com"),
    )
    retriever = StubRetriever((chunk("REQ-REF-001", "30 days"),))
    agent = KnowledgeAgent(model, retriever, services, get_prompt().render(), tracer=tracer)
    try:
        await agent.chat("Refund window? I am ana@example.com", session_id="s1", caller=QA)
        tracer.flush()
    finally:
        client.shutdown()

    spans = exporter.get_finished_spans()
    by_type: dict[str, list[ReadableSpan]] = {}
    for s in spans:
        by_type.setdefault(_attr(s, "langfuse.observation.type"), []).append(s)

    [root] = [s for s in spans if s.parent is None]
    assert root.name == TRACE_NAME and _attr(root, "langfuse.observation.type") == "agent"
    assert len({s.context.trace_id for s in spans}) == 1  # one trace per turn
    [retrieval] = by_type["retriever"]
    assert retrieval.name == "retrieve-first" and retrieval.parent is not None
    assert retrieval.parent.span_id == root.context.span_id
    assert '"REQ-REF-001"' in _attr(retrieval, "langfuse.observation.output")
    assert len(by_type["generation"]) == 2  # tool call, then the answer
    assert [t.name for t in by_type["tool"]] == [SEARCH_TOOL]
    for s in spans:  # trace attributes are propagated to every span
        assert (_attr(s, "session.id"), _attr(s, "user.id")) == ("s1", QA.user)
        assert _attr(s, "langfuse.trace.metadata.prompt_version").startswith('"assistant_system@')
        assert "ana@example.com" not in str(dict(s.attributes or {}))  # masked at export
    assert _attr(root, "langfuse.observation.output") == "30 days [REQ-REF-001]. Questions: [EMAIL]"

    [scores] = [r for r in requests if r.url.path == "/api/public/scores"]
    body = scores.content.decode()
    assert '"unsupported_citations"' in body and '"not_found"' in body
    assert format(root.context.trace_id, "032x") in body
