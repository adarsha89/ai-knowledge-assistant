"""KB-change regression: after a source changes and is re-ingested, answers must come from the
new text, and nothing from the old version (or a deleted file) may come back."""

import shutil
from collections.abc import Sequence
from pathlib import Path

import chromadb
import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import PROJECT_ROOT, Settings, get_settings
from app.domain.permissions import Role
from app.ingestion.metadata import SourceType
from app.ingestion.pipeline import sync_files
from app.retrieval.hybrid import HybridRetriever, Strategy
from app.retrieval.keyword import KeywordIndex

REQ = SourceType.REQUIREMENT


class NoRerank:
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [0.0] * len(texts)


@pytest.fixture
def store(tmp_path: Path) -> Chroma:
    """A throwaway index with fixed fake embeddings: no model, no network."""
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    return Chroma("kb-change", DeterministicFakeEmbedding(size=32), client=client)


@pytest.fixture
def kb(tmp_path: Path) -> Settings:
    shutil.copytree(PROJECT_ROOT / "knowledge" / "requirements", tmp_path / "kb" / "requirements")
    return get_settings().model_copy(update={"knowledge_dir": tmp_path / "kb"})


def search(store: Chroma, query: str) -> list[tuple[str, str]]:
    retriever = HybridRetriever(store, KeywordIndex.from_store(store), NoRerank(), fetch_k=10)
    result = retriever.search(query, role=Role.QA, k=5, strategy=Strategy.KEYWORD)
    return [(c.source_id, c.text) for c in result.chunks]


def stored(store: Chroma, source_id: str) -> list[str]:
    return [d for d in store.get(where={"source_id": source_id})["documents"] if d]


def test_an_edited_requirement_replaces_the_old_text(store: Chroma, kb: Settings) -> None:
    first = sync_files(store, kb, REQ)
    assert first.added > 0
    hits = search(store, "refund requested up to day 30 after the delivery date")
    assert any(s == "REQ-REF-001" and "day 30" in t for s, t in hits)

    path = kb.requirements_dir / "refunds.md"
    path.write_text(path.read_text().replace("including day 30", "including day 45"))
    second = sync_files(store, kb, REQ)

    assert (second.added, second.removed) == (0, 0) and second.updated >= 1
    assert second.skipped == first.added - second.updated  # nothing else re-embedded
    hits = search(store, "refund requested up to day 45 after the delivery date")
    assert any(s == "REQ-REF-001" and "day 45" in t for s, t in hits)
    assert not any("including day 30" in t for t in stored(store, "REQ-REF-001"))


def test_a_deleted_source_never_comes_back(store: Chroma, kb: Settings) -> None:
    sync_files(store, kb, REQ)
    assert stored(store, "REQ-CART-002")
    (kb.requirements_dir / "cart.md").unlink()

    summary = sync_files(store, kb, REQ)

    assert summary.removed >= 1
    assert stored(store, "REQ-CART-002") == []
    assert not any(s.startswith("REQ-CART") for s, _ in search(store, "remove a product cart"))
