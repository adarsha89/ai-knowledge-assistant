"""Incremental ingestion: skip unchanged, replace changed, remove deleted (FR1)."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from langchain_chroma import Chroma

from app.clients.atlassian import ConfluenceSource, JiraSource
from app.config import Settings
from app.ingestion.errors import EmptySourceError
from app.ingestion.index import indexed_documents
from app.ingestion.loaders.code import RepoSource, code_documents
from app.ingestion.loaders.confluence import page_document
from app.ingestion.loaders.jira import issue_document
from app.ingestion.loaders.openapi import openapi_documents
from app.ingestion.loaders.requirements import requirement_documents
from app.ingestion.loaders.test_cases import manual_case_documents
from app.ingestion.metadata import Chunk, SourceDocument, SourceType
from app.ingestion.redaction import redact


@dataclass
class Summary:
    source_type: SourceType
    added: int = 0
    updated: int = 0
    removed: int = 0
    skipped: int = 0
    redactions: int = 0  # how many values were redacted, never which


def _redacted(doc: SourceDocument) -> tuple[SourceDocument, int]:
    """Redact every chunk before hashing and embedding: one place, no loader can forget."""
    total, chunks = 0, []
    for chunk in doc.chunks:
        text, count = redact(chunk.text)
        total += count
        chunks.append(Chunk.build(text, chunk.metadata) if count else chunk)
    return replace(doc, chunks=tuple(chunks)), total


def sync_documents(
    store: Chroma,
    source_type: SourceType,
    documents: Iterable[SourceDocument],
    *,
    listed_ids: set[str] | None = None,
) -> Summary:
    """Make the index match `documents` for one source type.

    `listed_ids`: every doc_id that still exists at the source, when `documents` holds only
    the changed ones (Jira incremental sync). Default: the loaded documents are the full set.
    """
    summary = Summary(source_type)
    indexed = indexed_documents(store, source_type)
    seen: set[str] = set()
    for raw in documents:
        if raw.source_type is not source_type:
            raise ValueError(f"{raw.doc_id} is not a {source_type} document")
        doc, count = _redacted(raw)
        summary.redactions += count
        seen.add(doc.doc_id)
        doc_hash = doc.doc_hash
        old = indexed.get(doc.doc_id)
        if old and old.doc_hash == doc_hash:
            summary.skipped += 1
            continue
        if old:
            store.delete(ids=list(old.chunk_ids))  # replace as a unit: no orphaned chunks
            summary.updated += 1
        else:
            summary.added += 1
        ids = [f"{doc.doc_id}::{n:04d}" for n in range(len(doc.chunks))]
        metadatas = [{**c.metadata.to_chroma(), "doc_hash": doc_hash} for c in doc.chunks]
        store.add_texts([c.text for c in doc.chunks], metadatas=metadatas, ids=ids)

    still_there = listed_ids if listed_ids is not None else seen
    if indexed and not (still_there or seen):
        raise EmptySourceError(
            f"{source_type}: the source listed nothing, but the index holds {len(indexed)} "
            "documents. Refusing to delete them all: check the credentials and the source; to "
            "really empty it, delete the index and ingest again."
        )
    for doc_id in indexed.keys() - still_there - seen:
        store.delete(ids=list(indexed[doc_id].chunk_ids))
        summary.removed += 1
    return summary


async def sync_jira(store: Chroma, jira: JiraSource, project_key: str) -> Summary:
    """Cheap listing (key + updated) → fetch full issues only for new/changed keys."""
    listing = await jira.list_updates()
    indexed = indexed_documents(store, SourceType.JIRA)
    changed = [
        key
        for key, updated in listing.items()
        if (old := indexed.get(f"{SourceType.JIRA}:{key}")) is None
        or int(updated.timestamp()) > old.updated_ts
    ]
    issues = await jira.get_issues(changed) if changed else []
    docs = [issue_document(issue, project_key=project_key) for issue in issues]
    listed = {f"{SourceType.JIRA}:{key}" for key in listing}
    summary = sync_documents(store, SourceType.JIRA, docs, listed_ids=listed)
    summary.skipped += len(listing) - len(changed)  # not even fetched
    return summary


async def sync_confluence(
    store: Chroma, confluence: ConfluenceSource, settings: Settings
) -> Summary:
    base = str(settings.atlassian_site or "https://adarshashetty.atlassian.net").rstrip("/")
    docs = [
        doc
        for page in await confluence.list_pages()
        if (
            doc := page_document(
                page,
                seed_label=settings.seed_label,
                project_key=settings.jira_project_key,
                base_url=f"{base}/wiki",
            )
        )
    ]
    return sync_documents(store, SourceType.CONFLUENCE, docs)


def sync_files(store: Chroma, settings: Settings, source_type: SourceType) -> Summary:
    loaders = {
        SourceType.REQUIREMENT: lambda: requirement_documents(settings.requirements_dir),
        SourceType.TEST_CASE: lambda: manual_case_documents(settings.test_cases_csv),
        SourceType.OPENAPI: lambda: openapi_documents(settings.knowledge_dir / "api"),
    }
    return sync_documents(store, source_type, loaders[source_type]())


def sync_code(store: Chroma, repo_root: Path, source: RepoSource) -> Summary:
    return sync_documents(store, SourceType.CODE, code_documents(repo_root, source))
