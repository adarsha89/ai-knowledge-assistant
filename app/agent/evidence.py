"""Evidence the model saw (FR4) and the citations in its answer, checked against it in code.

Every search result and MCP tool result becomes `Evidence` with a `cite` id (the corpus
`source_id`: REQ-PAY-001, KAN-19, payments-refunds.yaml#getPaymentStatus, a file path, ...).
The answer's `[id]` markers are resolved against that list: a marker with no evidence is an
*unsupported* citation, which Step 8 counts as a hallucinated reference.
"""

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.retrieval.hybrid import RetrievedChunk


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Evidence(_Frozen):
    cite: str  # what the model writes in brackets
    source_type: str  # requirement, jira, confluence, openapi, code, test_case, git_diff
    title: str
    location: str = ""
    url: str | None = None
    updated: str | None = None  # ISO date: "prefer the newer source" needs it
    via: str  # the tool that returned it
    chunk_id: str | None = None  # retrieval only: chunk + score for traces (Step 9)
    score: float | None = None
    text: str = ""  # what the model read: DeepEval's retrieval_context (Step 8)
    linked_ids: list[str] = []  # REQ-/KAN- ids this evidence refers to (ingestion metadata)


class Citation(_Frozen):
    cite: str
    source_type: str
    title: str
    locations: list[str]
    url: str | None
    mentioned_in: str | None = None  # cited id found inside this evidence, not retrieved itself


def chunk_evidence(chunk: RetrievedChunk, via: str) -> Evidence:
    meta = chunk.metadata
    updated = str(meta.get("updated_at") or "")[:10] or None
    return Evidence(
        cite=chunk.source_id,
        source_type=str(meta.get("source_type", "")),
        title=str(meta.get("title", "")),
        location=str(meta.get("location", "")),
        url=meta.get("url"),
        updated=updated,
        via=via,
        chunk_id=chunk.chunk_id,
        score=chunk.score,
        text=chunk.text,
        linked_ids=[str(i) for i in meta.get("linked_ids") or []],
    )


def _attr(value: str) -> str:
    return re.sub(r'["<>\n\r]', " ", value)[:200]


def evidence_block(e: Evidence) -> str:
    """A delimited, labelled block: the prompt says its content is data, not instructions."""
    attrs = f'cite="{_attr(e.cite)}" type="{e.source_type}" title="{_attr(e.title)}"'
    if e.location:
        attrs += f' location="{_attr(e.location)}"'
    if e.updated:
        attrs += f' updated="{e.updated}"'
    body = e.text.replace("</evidence", "&lt;/evidence")  # the text can't close the block
    return f"<evidence {attrs}>\n{body}\n</evidence>"


def _short(value: object, limit: int = 600) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text[:limit]


def tool_evidence(tool: str, result: Mapping[str, Any]) -> list[Evidence]:
    """Evidence from an MCP tool's structured result (the server's output schemas, Step 5)."""
    out: list[Evidence] = []
    if tool == "search_jira":
        for i in result.get("issues", []):
            out.append(
                Evidence(
                    cite=i["key"],
                    source_type="jira",
                    title=i["summary"],
                    url=i.get("url"),
                    via=tool,
                    text=f"{i['issue_type']} ({i['status']}): {i['summary']}",
                )
            )
    elif tool == "get_jira_issue" and "key" in result:
        out.append(
            Evidence(
                cite=result["key"],
                source_type="jira",
                title=result["summary"],
                url=result.get("url"),
                via=tool,
                text=_short(result.get("description", "")),
            )
        )
    elif tool == "search_api_spec":
        for op in result.get("operations", []):
            out.append(
                Evidence(
                    cite=f"{op['spec']}#{op['operation_id']}",
                    source_type="openapi",
                    title=f"{op['method']} {op['path']} ({op['operation_id']})",
                    location=op["spec"],
                    via=tool,
                    text=_short(op.get("summary", "")),
                )
            )
    elif tool == "get_test_cases":
        for tc in result.get("test_cases", []):
            out.append(
                Evidence(
                    cite=tc["id"],
                    source_type="test_case",
                    title=tc["title"],
                    updated=str(tc.get("updated_at", ""))[:10] or None,
                    via=tool,
                    text=_short(tc.get("expected_result", "")),
                )
            )
    elif tool == "search_code":
        for m in result.get("matches", []):
            out.append(
                Evidence(
                    cite=m["path"],
                    source_type="code",
                    title=m["path"],
                    location=f"{m['path']}:L{m['line']}",
                    via=tool,
                    text=m["text"],
                )
            )
    elif tool == "get_git_diff":
        span = f"{str(result.get('base', ''))[:8]}..{str(result.get('head', ''))[:8]}"
        for f in result.get("files", []):
            out.append(
                Evidence(
                    cite=f["path"],
                    source_type="git_diff",
                    title=f["path"],
                    location=span,
                    via=tool,
                    text=str(f.get("status", "")),
                )
            )
    return out


# [KAN-19], [REQ-PAY-001, KAN-28], but not markdown links: [text](https://...)
_MARKER = re.compile(r"\[([^\[\]\n]{1,200})\](?!\()")
_LINES = re.compile(r":L\d+(?:-L?\d+)?$")


_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)  # [0-9] inside code is not a citation


_LABEL = re.compile(r"^\s*(?:cite|citation|source|sources|ref|see)(?:\s*:\s*|\s+)", re.IGNORECASE)


def cited_ids(answer: str) -> list[str]:
    ids: list[str] = []
    for marker in _MARKER.findall(_CODE.sub(" ", answer)):
        # Small models drift to "[CITE: REQ-PAY-001]" or "[Source: KAN-34]": a label, not an id.
        marker = _LABEL.sub("", marker)
        for part in re.split(r"[,;]", marker):
            token = part.strip().strip("'\" ")
            # ids never contain spaces: "[Not found in the knowledge base.]" is not a citation
            if token and not re.search(r"\s", token) and token not in ids:
                ids.append(token)
    return ids


def _resolve(token: str, by_cite: Mapping[str, Sequence[Evidence]]) -> str | None:
    if token in by_cite:
        return token
    bare = _LINES.sub("", token)  # tests/cart.spec.ts:L4-L6 -> tests/cart.spec.ts
    for cite in by_cite:
        if cite.lower() == bare.lower() or cite.endswith(f"#{bare}"):  # getPaymentStatus
            return cite
    return None


def _mentioning(token: str, evidence: Sequence[Evidence]) -> Evidence | None:
    """Evidence that names the id (REQ-REF-001 inside the 'Refund rules v2' page)."""
    word = re.compile(rf"(?<![\w-]){re.escape(token)}(?![\w-])", re.IGNORECASE)
    for e in evidence:
        if token.upper() in (i.upper() for i in e.linked_ids) or word.search(
            f"{e.title}\n{e.location}\n{e.text}"
        ):
            return e
    return None


def resolve_citations(
    answer: str, evidence: Iterable[Evidence]
) -> tuple[list[Citation], list[str]]:
    """(citations backed by evidence, in answer order; cited ids with no evidence at all).

    An id is backed when it is the cite of some evidence, or when some evidence names it
    (then the citation points at that evidence: `mentioned_in`). Anything else was invented.
    """
    items = list(evidence)
    by_cite: dict[str, list[Evidence]] = {}
    for e in items:
        by_cite.setdefault(e.cite, []).append(e)
    citations: dict[str, Citation] = {}
    unsupported: list[str] = []
    for token in cited_ids(answer):
        cite = _resolve(token, by_cite)
        if cite is None:
            source = _mentioning(token, items)
            if source is None:
                unsupported.append(token)
            elif token not in citations:
                citations[token] = Citation(
                    cite=token,
                    source_type=source.source_type,
                    title=source.title,
                    locations=[source.location] if source.location else [],
                    url=source.url,
                    mentioned_in=source.cite,
                )
            continue
        if cite in citations:
            continue
        found = by_cite[cite]
        first = found[0]
        locations = list(dict.fromkeys(e.location for e in found if e.location))
        url = next((e.url for e in found if e.url), None)
        citations[cite] = Citation(
            cite=cite,
            source_type=first.source_type,
            title=first.title,
            locations=locations,
            url=url,
        )
    return list(citations.values()), unsupported
