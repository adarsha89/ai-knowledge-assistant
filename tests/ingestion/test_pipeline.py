import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langchain_chroma import Chroma

from app.clients.atlassian import Json, RecordedJira
from app.config import Settings
from app.domain.corpus import Access
from app.ingestion.errors import EmptySourceError
from app.ingestion.metadata import Chunk, ChunkMetadata, SourceDocument, SourceType
from app.ingestion.pipeline import sync_documents, sync_files, sync_jira

T = SourceType.TEST_CASE


def doc(n: int, text: str = "text", access: Access = Access.INTERNAL) -> SourceDocument:
    meta = ChunkMetadata(
        source_type=T,
        source_id=f"TC-X-{n:03d}",
        doc_id=f"test_case:{n}",
        title="t",
        location="l",
        updated_at=datetime(2026, 1, 1, tzinfo=UTC),
        access=access,
    )
    return SourceDocument(meta.doc_id, T, (Chunk.build(text, meta),))


def counts(store: Chroma, docs: list[SourceDocument]) -> tuple[int, int, int, int]:
    s = sync_documents(store, T, docs)
    return s.added, s.updated, s.removed, s.skipped


def test_add_skip_update_remove(store: Chroma) -> None:
    assert counts(store, [doc(1), doc(2)]) == (2, 0, 0, 0)
    assert counts(store, [doc(1), doc(2)]) == (0, 0, 0, 2)  # second run is a no-op
    assert counts(store, [doc(1, "edited"), doc(2)]) == (0, 1, 0, 1)
    assert counts(store, [doc(1, "edited")]) == (0, 0, 1, 1)
    assert store.get(where={"doc_id": "test_case:2"})["ids"] == []


def test_access_change_reindexes_even_with_same_text(store: Chroma) -> None:
    counts(store, [doc(1)])
    assert counts(store, [doc(1, access=Access.RESTRICTED)]) == (0, 1, 0, 0)
    assert store.get(where={"doc_id": "test_case:1"})["metadatas"][0]["access"] == "restricted"


def test_secrets_are_redacted_before_storage(store: Chroma) -> None:
    summary = sync_documents(store, T, [doc(1, "key: 'pf_test_FAKE_0123456789abcdef'")])
    assert summary.redactions == 1
    assert "pf_test" not in store.get(where={"doc_id": "test_case:1"})["documents"][0]


def test_real_corpus_second_run_is_a_noop(store: Chroma, settings: Settings) -> None:
    first = sync_files(store, settings, SourceType.REQUIREMENT)
    second = sync_files(store, settings, SourceType.REQUIREMENT)
    assert (first.added, second.added, second.updated, second.skipped) == (7, 0, 0, 7)


class CountingJira(RecordedJira):
    def __init__(self, directory: Path) -> None:
        super().__init__(directory)
        self.fetched: list[str] = []

    async def get_issues(self, keys: Sequence[str]) -> list[Json]:
        self.fetched += keys
        return await super().get_issues(keys)


def test_jira_fetches_only_new_or_updated_issues(store: Chroma, settings: Settings) -> None:
    jira = CountingJira(settings.knowledge_dir / "jira")
    first = asyncio.run(sync_jira(store, jira, "KAN"))
    assert first.added == 34 and first.redactions == 1  # PF-7
    jira.fetched.clear()
    second = asyncio.run(sync_jira(store, jira, "KAN"))
    assert jira.fetched == [] and second.skipped == 34


def test_an_empty_source_never_wipes_the_index(store: Chroma) -> None:
    sync_documents(store, T, [doc(1), doc(2)])
    with pytest.raises(EmptySourceError, match="holds 2 documents"):
        sync_documents(store, T, [])
    with pytest.raises(EmptySourceError):
        sync_documents(store, T, [], listed_ids=set())  # Jira: an empty listing
    assert len(store.get(where={"source_type": str(T)})["ids"]) == 2  # nothing deleted


def test_an_empty_source_with_an_empty_index_is_fine(store: Chroma) -> None:
    assert counts(store, []) == (0, 0, 0, 0)
