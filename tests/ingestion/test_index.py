from pathlib import Path

import chromadb
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import Settings
from app.ingestion.errors import CorpusError
from app.ingestion.index import EMBEDDING_KEY, open_store


def settings(tmp_path: Path, model: str = "nomic-embed-text") -> Settings:
    return Settings(chroma_dir=tmp_path / "chroma", embedding_model=model)


def test_new_collection_records_its_embedding_model(tmp_path: Path) -> None:
    open_store(settings(tmp_path), DeterministicFakeEmbedding(size=8))
    collection = chromadb.PersistentClient(str(tmp_path / "chroma")).get_collection("shopflow")
    assert (collection.metadata or {})[EMBEDDING_KEY] == "ollama:nomic-embed-text"


def test_same_model_reopens_the_index(tmp_path: Path) -> None:
    store = open_store(settings(tmp_path), DeterministicFakeEmbedding(size=8))
    store.add_texts(["refund window"], ids=["c1"])
    again = open_store(settings(tmp_path), DeterministicFakeEmbedding(size=8))
    assert again.get()["ids"] == ["c1"]


def test_other_embedding_model_is_refused(tmp_path: Path) -> None:
    open_store(settings(tmp_path), DeterministicFakeEmbedding(size=8))
    with pytest.raises(CorpusError, match="built with ollama:nomic-embed-text.*COLLECTION_NAME"):
        open_store(settings(tmp_path, "mxbai-embed-large"), DeterministicFakeEmbedding(size=8))


def test_collection_from_before_the_check_is_adopted(tmp_path: Path) -> None:
    client = chromadb.PersistentClient(str(tmp_path / "chroma"))
    client.create_collection("shopflow")  # no metadata, like the Step 3 index
    open_store(settings(tmp_path), DeterministicFakeEmbedding(size=8))
    collection = client.get_collection("shopflow")
    assert (collection.metadata or {})[EMBEDDING_KEY] == "ollama:nomic-embed-text"
