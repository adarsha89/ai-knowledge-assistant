"""Jira issues → one chunk per issue (+ long comments as their own chunks)."""

import re
from typing import Any

from app.clients.atlassian import Json, parse_jira_datetime
from app.domain.corpus import Access, Module
from app.ingestion.metadata import Chunk, ChunkMetadata, SourceDocument, SourceType

LONG_COMMENT_CHARS = 600


def reference_pattern(project_key: str) -> re.Pattern[str]:
    """REQ-… IDs and issue keys of *this* Jira project (not UTF-8, SHA-256, PAY-000123)."""
    return re.compile(rf"\b(?:REQ-[A-Z]{{3,4}}-\d{{3}}|{re.escape(project_key)}-\d+)\b")


def adf_to_text(node: Any) -> str:
    """Flatten Atlassian Document Format to Markdown-like text."""
    return re.sub(r"\n{3,}", "\n\n", _adf(node)).strip()


def _adf(node: Any, depth: int = 0) -> str:
    if isinstance(node, list):
        return "".join(_adf(child, depth) for child in node)
    if not isinstance(node, dict):
        return ""
    kind = node.get("type")
    inner = "".join(_adf(child, depth) for child in node.get("content", []))
    if kind == "text":
        text = str(node.get("text", ""))
        if any(mark.get("type") == "code" for mark in node.get("marks", [])):
            return f"`{text}`"
        return text
    if kind == "heading":
        return f"\n\n{'#' * int(node.get('attrs', {}).get('level', 2))} {inner}\n\n"
    if kind == "paragraph":
        return f"{inner}\n\n"
    if kind in ("bulletList", "orderedList"):
        items = (_adf(child, depth + 1).strip() for child in node.get("content", []))
        return "\n".join(f"{'  ' * depth}- {item}" for item in items) + "\n\n"
    if kind == "codeBlock":
        return f"\n```\n{inner}\n```\n\n"
    if kind == "hardBreak":
        return "\n"
    return inner  # doc, listItem, unknown nodes: keep their text


def _labels(fields: Json, prefix: str) -> list[str]:
    return [label[len(prefix) :] for label in fields.get("labels", []) if label.startswith(prefix)]


def issue_document(issue: Json, *, project_key: str) -> SourceDocument:
    key, fields = issue["key"], issue["fields"]
    site = str(issue.get("self", "")).split("/rest/")[0]
    description = adf_to_text(fields.get("description"))
    links = [
        f"{link['type'][direction]} {other['key']} ({other['fields']['summary']})"
        for link in fields.get("issuelinks", [])
        for direction, side in (("outward", "outwardIssue"), ("inward", "inwardIssue"))
        if (other := link.get(side))
    ]
    comments = [
        (adf_to_text(c["body"]), c["created"])
        for c in (fields.get("comment") or {}).get("comments", [])
    ]
    short = [text for text, _ in comments if len(text) <= LONG_COMMENT_CHARS]
    text = "\n\n".join(
        part
        for part in (
            f"{key}: {fields['summary']}",
            f"Type: {fields['issuetype']['name']}. Status: {fields['status']['name']}. "
            f"Priority: {(fields.get('priority') or {}).get('name', 'none')}.",
            description,
            "Links:\n" + "\n".join(f"- {link}" for link in links) if links else "",
            "Comments:\n" + "\n".join(f"- {c}" for c in short) if short else "",
        )
        if part
    )
    modules = [Module(m) for m in _labels(fields, "component-") if m in Module]
    requirement_labels = {f"REQ-{r}" for r in _labels(fields, "REQ-")}
    mentioned = set(reference_pattern(project_key).findall(text))
    linked = sorted((requirement_labels | mentioned) - {key})
    base = ChunkMetadata(
        source_type=SourceType.JIRA,
        source_id=key,
        doc_id=f"{SourceType.JIRA}:{key}",
        title=fields["summary"],
        modules=modules,
        location=key,
        linked_ids=linked,
        updated_at=parse_jira_datetime(fields["updated"]),
        access=Access.RESTRICTED
        if "access-restricted" in fields.get("labels", [])
        else Access.INTERNAL,
        status=fields["status"]["name"],
        url=f"{site}/browse/{key}" if site else None,
        test_tags=_labels(fields, "test-tag-"),
    )
    chunks = [Chunk.build(text, base)]
    for n, (comment, created) in enumerate(comments, start=1):
        if len(comment) > LONG_COMMENT_CHARS:
            chunks.append(
                Chunk.build(
                    f"{key}: {fields['summary']}\nComment {n} ({created}):\n{comment}",
                    base.model_copy(update={"location": f"{key} > comment {n}"}),
                )
            )
    return SourceDocument(base.doc_id, SourceType.JIRA, tuple(chunks))
