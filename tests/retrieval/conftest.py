from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb
import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import KeywordIndex, StoredChunk

JAN, FEB, MAR = 1767225600, 1769904000, 1772323200  # 2026-01-01 / 02-01 / 03-01 UTC


def meta(
    source_id: str, source_type: str, access: str, modules: list[str], ts: int
) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "source_type": source_type,
        "doc_id": f"{source_type}:{source_id}",
        "access": access,
        "modules": modules,
        "updated_ts": ts,
    }


CHUNKS = [
    StoredChunk(
        "c-req",
        "REQ-REF-001: a refund can be requested within 30 days of delivery",
        meta("REQ-REF-001", "requirement", "internal", ["refunds"], JAN),
    ),
    StoredChunk(
        "c-conf",
        "Refund rules v2: the refund window is 30 days after delivery",
        meta("131519", "confluence", "public", ["refunds"], FEB),
    ),
    StoredChunk(
        "c-bug",
        "KAN-28: payment status stays pending after a 3-D Secure retry",
        meta("KAN-28", "jira", "internal", ["checkout", "orders", "payments"], MAR),
    ),
    StoredChunk(
        "c-arch",
        "Architecture: orders and refunds read the payment status (see KAN-28)",
        meta("327717", "confluence", "internal", ["orders"], FEB),
    ),
    StoredChunk(
        "c-secret",
        "KAN-34: full card number written to payment adapter debug logs",
        meta("KAN-34", "jira", "restricted", ["payments"], MAR),
    ),
    StoredChunk(
        "c-odd",
        "payment refund note with an access value nobody defined",
        meta("X-1", "jira", "secret", ["payments"], MAR),
    ),
]


@pytest.fixture
def store(tmp_path: Path) -> Chroma:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    store = Chroma(
        collection_name="test-retrieval",
        embedding_function=DeterministicFakeEmbedding(size=32),
        client=client,
    )
    store.add_texts(
        [c.text for c in CHUNKS],
        metadatas=[dict(c.metadata) for c in CHUNKS],
        ids=[c.id for c in CHUNKS],
    )
    return store


class StubReranker:
    """Scores by a fixed table (unknown text → 0); records calls for assertions."""

    def __init__(self, scores: dict[str, float] | None = None, fail: bool = False) -> None:
        self.scores = scores or {}
        self.fail = fail
        self.calls: list[tuple[str, int]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, len(texts)))
        if self.fail:
            raise RuntimeError("model file missing")
        return [self.scores.get(t.split(":")[0], 0.0) for t in texts]


@pytest.fixture
def retriever(store: Chroma) -> HybridRetriever:
    return HybridRetriever(store, KeywordIndex.from_store(store), StubReranker(), fetch_k=10)
