import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import PROJECT_ROOT
from app.domain.permissions import Role
from app.retrieval.evaluation import GoldenQuery, evaluate, load_golden
from app.retrieval.filters import SearchFilters
from app.retrieval.hybrid import RetrievalResult, RetrievedChunk, Strategy

GOLDEN = PROJECT_ROOT / "evaluation" / "retrieval_golden.json"


def chunk(source_id: str) -> RetrievedChunk:
    return RetrievedChunk(source_id, "t", {"source_id": source_id}, 1.0, None, None)


class FixedSearcher:
    """Returns scripted source ids per query, whatever the strategy."""

    def __init__(self, answers: dict[str, list[str]]) -> None:
        self.answers = answers

    def search(
        self,
        query: str,
        *,
        role: Role,
        filters: SearchFilters | None = None,
        k: int = 5,
        strategy: Strategy = Strategy.HYBRID_RERANK,
    ) -> RetrievalResult:
        chunks = tuple(chunk(s) for s in self.answers[query][:k])
        return RetrievalResult(query, role, filters or SearchFilters(), strategy, False, chunks)


def test_scores_hits_recall_mrr_and_leaks() -> None:
    golden = [
        GoldenQuery(id="RQ-001", query="q1", relevant=frozenset({"A", "B"})),
        GoldenQuery(id="RQ-002", query="q2", relevant=frozenset({"C"})),
        GoldenQuery(id="RQ-003", query="q3", forbidden=frozenset({"S"})),
    ]
    searcher = FixedSearcher({"q1": ["X", "A", "A", "B"], "q2": ["Y"], "q3": ["S", "Z"]})
    report = evaluate(searcher, golden, Strategy.HYBRID, k=5)
    assert (report.hit_rate, report.recall, report.mrr) == (0.5, 0.5, 0.25)
    assert report.leaks == 1  # forbidden-only queries count for leaks, not for the averages
    assert report.queries[0].ranked == ("X", "A", "B")


def test_project_golden_set_is_valid() -> None:
    golden = load_golden(GOLDEN)
    assert len(golden) >= 25
    assert any(q.forbidden and q.role is Role.QA for q in golden)  # PF-5 is covered
    assert any(q.role is Role.ADMIN for q in golden)


def test_golden_rejects_duplicates_and_empty_expectations(tmp_path: Path) -> None:
    path = tmp_path / "g.json"
    path.write_text(json.dumps([{"id": "RQ-001", "query": "refund", "relevant": ["A"]}] * 2))
    with pytest.raises(ValueError, match="duplicate"):
        load_golden(path)
    with pytest.raises(ValidationError, match="needs relevant or forbidden"):
        GoldenQuery(id="RQ-001", query="refund")
