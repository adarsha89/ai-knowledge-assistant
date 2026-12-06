"""The vector index: one Chroma collection for every source type (D3)."""

from dataclasses import dataclass

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.ingestion.errors import CorpusError
from app.ingestion.metadata import SourceType

EMBEDDING_KEY = "embedding"  # collection metadata: "<provider>:<model>" that built the vectors


def open_store(settings: Settings, embeddings: Embeddings) -> Chroma:
    """Open the collection, refusing one built with a different embedding model.

    Vectors from two models live in different spaces (often different sizes): mixing them
    makes search silently wrong, or fails on the first query.
    """
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    collection = client.get_or_create_collection(
        settings.collection_name, metadata={EMBEDDING_KEY: settings.embedding_id}
    )  # an existing collection keeps its metadata
    built_with = (collection.metadata or {}).get(EMBEDDING_KEY)
    if built_with is None:  # created before this check existed (Step 3): adopt it
        metadata = {**(collection.metadata or {}), EMBEDDING_KEY: settings.embedding_id}
        collection.modify(metadata=metadata)
    elif built_with != settings.embedding_id:
        raise CorpusError(
            f"collection {settings.collection_name!r} was built with {built_with}, but the "
            f"settings use {settings.embedding_id}. Set APP_COLLECTION_NAME to a new name "
            f"(or delete {settings.chroma_dir}) and run `uv run python -m app.ingestion`."
        )
    return Chroma(
        client=client, collection_name=settings.collection_name, embedding_function=embeddings
    )


@dataclass(frozen=True)
class IndexedDoc:
    doc_hash: str
    updated_ts: int
    chunk_ids: tuple[str, ...]


def indexed_documents(store: Chroma, source_type: SourceType) -> dict[str, IndexedDoc]:
    """The index is its own manifest: doc_id -> hash, update time and chunk ids."""
    found = store.get(where={"source_type": source_type.value}, include=["metadatas"])
    grouped: dict[str, list[tuple[str, dict[str, object]]]] = {}
    for chunk_id, meta in zip(found["ids"], found["metadatas"], strict=True):
        grouped.setdefault(str(meta["doc_id"]), []).append((chunk_id, dict(meta)))
    return {
        doc_id: IndexedDoc(
            doc_hash=str(items[0][1]["doc_hash"]),
            updated_ts=int(str(items[0][1]["updated_ts"])),
            chunk_ids=tuple(sorted(chunk_id for chunk_id, _ in items)),
        )
        for doc_id, items in grouped.items()
    }
