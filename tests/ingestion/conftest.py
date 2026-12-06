from pathlib import Path

import chromadb
import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import Settings, get_settings


@pytest.fixture
def settings() -> Settings:
    return get_settings()


@pytest.fixture
def store(tmp_path: Path) -> Chroma:
    """A fresh on-disk Chroma per test with fixed fake embeddings (no model, no network)."""
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    return Chroma(
        collection_name="test-shopflow",
        embedding_function=DeterministicFakeEmbedding(size=32),
        client=client,
    )
