"""Wire the retriever from Settings: the one place that picks concrete implementations."""

from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.ingestion.index import open_store
from app.llm import get_embeddings
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import KeywordIndex
from app.retrieval.rerank import CrossEncoderReranker


def build_retriever(settings: Settings, embeddings: Embeddings | None = None) -> HybridRetriever:
    store = open_store(settings, embeddings or get_embeddings(settings))
    return HybridRetriever(
        store,
        KeywordIndex.from_store(store),  # snapshot: build a new retriever after ingestion
        CrossEncoderReranker(settings.reranker_model, settings.models_dir),
        fetch_k=settings.retrieval_fetch_k,
    )
