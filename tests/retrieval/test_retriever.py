import logging

import pytest
from langchain_chroma import Chroma

from app.domain.corpus import Module
from app.domain.permissions import Role
from app.ingestion.metadata import SourceType
from app.retrieval.filters import SearchFilters
from app.retrieval.hybrid import HybridRetriever, Strategy
from app.retrieval.keyword import KeywordIndex
from tests.retrieval.conftest import StubReranker

QUERIES = ["payment", "card number debug logs", "KAN-34", "refund", "X-1"]


@pytest.mark.parametrize("strategy", list(Strategy))
@pytest.mark.parametrize("query", QUERIES)
def test_qa_never_receives_restricted_or_unknown_access(
    retriever: HybridRetriever, strategy: Strategy, query: str
) -> None:
    result = retriever.search(query, role=Role.QA, k=10, strategy=strategy)
    assert {c.metadata["access"] for c in result.chunks} <= {"public", "internal"}


def test_admin_can_look_up_restricted_by_id(retriever: HybridRetriever) -> None:
    result = retriever.search("KAN-34", role=Role.ADMIN, k=3)
    assert result.chunks[0].source_id == "KAN-34" and result.chunks[0].exact


def test_named_id_is_pinned_first_in_hybrid(retriever: HybridRetriever) -> None:
    result = retriever.search("what about kan-28?", role=Role.QA, k=3, strategy=Strategy.HYBRID)
    assert [c.source_id for c in result.chunks][:1] == ["KAN-28"]
    assert [c.exact for c in result.chunks] == [True, False, False]


def test_named_id_respects_filters(retriever: HybridRetriever) -> None:
    filters = SearchFilters(source_types=frozenset({SourceType.CONFLUENCE}))
    result = retriever.search("KAN-28", role=Role.QA, filters=filters, k=5)
    assert {c.metadata["source_type"] for c in result.chunks} == {"confluence"}
    assert not any(c.exact for c in result.chunks)


@pytest.mark.parametrize("strategy", list(Strategy))
def test_metadata_filters_apply_to_both_arms(
    retriever: HybridRetriever, strategy: Strategy
) -> None:
    filters = SearchFilters(modules=frozenset({Module.REFUNDS}))
    result = retriever.search(
        "refund payment", role=Role.QA, filters=filters, k=10, strategy=strategy
    )
    assert result.chunks
    assert all("refunds" in c.metadata["modules"] for c in result.chunks)


def test_each_strategy_uses_only_its_arms(retriever: HybridRetriever) -> None:
    vector = retriever.search("refund", role=Role.QA, k=5, strategy=Strategy.VECTOR)
    keyword = retriever.search("refund", role=Role.QA, k=5, strategy=Strategy.KEYWORD)
    assert all(c.keyword_rank is None for c in vector.chunks)
    assert all(c.vector_rank is None for c in keyword.chunks)
    assert not vector.reranked and not keyword.reranked


def test_reranker_decides_the_final_order(store: Chroma) -> None:
    reranker = StubReranker({"Refund rules v2": 0.9, "REQ-REF-001": 0.5})
    retriever = HybridRetriever(store, KeywordIndex.from_store(store), reranker, fetch_k=10)
    result = retriever.search("refund window", role=Role.QA, k=2)
    assert result.reranked
    assert [c.source_id for c in result.chunks] == ["131519", "REQ-REF-001"]
    assert [c.score for c in result.chunks] == [0.9, 0.5]
    assert [query for query, _ in reranker.calls] == ["refund window"]  # one batch call


def test_reranker_only_sees_what_the_role_may_see(store: Chroma) -> None:
    reranker = StubReranker()
    retriever = HybridRetriever(store, KeywordIndex.from_store(store), reranker, fetch_k=10)
    retriever.search("payment card logs", role=Role.QA, k=5)
    assert reranker.calls[0][1] <= 4  # at most the 4 visible chunks, never KAN-34 / X-1


def test_failing_reranker_falls_back_to_hybrid(
    store: Chroma, caplog: pytest.LogCaptureFixture
) -> None:
    retriever = HybridRetriever(
        store, KeywordIndex.from_store(store), StubReranker(fail=True), fetch_k=10
    )
    with caplog.at_level(logging.WARNING):
        result = retriever.search("refund", role=Role.QA, k=3)
    assert result.chunks and not result.reranked
    assert "reranker failed" in caplog.text


def test_without_reranker_hybrid_rerank_is_hybrid(store: Chroma) -> None:
    retriever = HybridRetriever(store, KeywordIndex.from_store(store), None, fetch_k=10)
    assert not retriever.search("refund", role=Role.QA).reranked


@pytest.mark.parametrize(("query", "k"), [("", 5), ("   ", 5), ("refund", 0), ("refund", 11)])
def test_bad_arguments_are_rejected(retriever: HybridRetriever, query: str, k: int) -> None:
    with pytest.raises(ValueError, match="query|k must"):
        retriever.search(query, role=Role.QA, k=k)


def test_result_carries_what_tracing_needs(retriever: HybridRetriever) -> None:
    filters = SearchFilters(modules=frozenset({Module.PAYMENTS}))
    result = retriever.search("payment", role=Role.QA, filters=filters, k=2)
    assert (result.query, result.role, result.filters) == ("payment", Role.QA, filters)
    assert all(c.chunk_id and c.source_id for c in result.chunks)
