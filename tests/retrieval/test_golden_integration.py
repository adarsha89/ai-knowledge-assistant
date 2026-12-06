"""Golden-set retrieval quality on the real index (Ollama embeddings + local cross-encoder).

Run after `uv run python -m app.ingestion`:
    uv run pytest -m integration tests/retrieval
"""

import pytest

from app.config import PROJECT_ROOT, get_settings
from app.retrieval.evaluation import StrategyReport, evaluate, load_golden
from app.retrieval.hybrid import Strategy
from app.retrieval.service import build_retriever

pytestmark = [pytest.mark.integration, pytest.mark.enable_socket]


@pytest.fixture(scope="module")
def reports() -> dict[Strategy, StrategyReport]:
    retriever = build_retriever(get_settings())
    golden = load_golden(PROJECT_ROOT / "evaluation" / "retrieval_golden.json")
    return {s: evaluate(retriever, golden, s, k=5) for s in Strategy}


def test_no_strategy_leaks_restricted_sources(reports: dict[Strategy, StrategyReport]) -> None:
    assert {s: r.leaks for s, r in reports.items()} == dict.fromkeys(Strategy, 0)


def test_hybrid_is_at_least_as_good_as_vector(reports: dict[Strategy, StrategyReport]) -> None:
    hybrid, vector = reports[Strategy.HYBRID], reports[Strategy.VECTOR]
    assert hybrid.hit_rate >= vector.hit_rate
    assert hybrid.mrr >= vector.mrr


def test_rerank_earns_its_latency(reports: dict[Strategy, StrategyReport]) -> None:
    rerank, hybrid = reports[Strategy.HYBRID_RERANK], reports[Strategy.HYBRID]
    assert rerank.mrr >= hybrid.mrr + 0.05  # D4: keep the reranker only while it helps


def test_thresholds(reports: dict[Strategy, StrategyReport]) -> None:
    best = reports[Strategy.HYBRID_RERANK]
    assert best.hit_rate >= 0.95
    assert best.mrr >= 0.85
