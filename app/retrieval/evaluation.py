"""Score a retriever against the golden set: one report per strategy."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from app.domain.permissions import Role
from app.retrieval.filters import SearchFilters
from app.retrieval.hybrid import RetrievalResult, Strategy
from app.retrieval.metrics import hit, recall, reciprocal_rank, unique_in_order


class GoldenQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^RQ-\d{3}$")
    query: str = Field(min_length=2)
    role: Role = Role.QA
    filters: SearchFilters = SearchFilters()
    relevant: frozenset[str] = frozenset()  # source_ids: any of them is a hit
    forbidden: frozenset[str] = frozenset()  # source_ids that must never come back

    @model_validator(mode="after")
    def _has_expectation(self) -> Self:
        if not (self.relevant or self.forbidden):
            raise ValueError(f"{self.id}: needs relevant or forbidden source ids")
        return self


def load_golden(path: Path) -> list[GoldenQuery]:
    queries = TypeAdapter(list[GoldenQuery]).validate_python(json.loads(path.read_text()))
    if len({q.id for q in queries}) != len(queries):
        raise ValueError(f"{path}: duplicate query ids")
    return queries


class Searcher(Protocol):
    def search(
        self,
        query: str,
        *,
        role: Role,
        filters: SearchFilters | None = None,
        k: int = 5,
        strategy: Strategy = Strategy.HYBRID_RERANK,
    ) -> RetrievalResult: ...


@dataclass(frozen=True)
class QueryScore:
    id: str
    ranked: tuple[str, ...]  # unique source ids, best first
    hit: float
    recall: float
    rr: float
    leaked: tuple[str, ...]


@dataclass(frozen=True)
class StrategyReport:
    strategy: Strategy
    k: int
    hit_rate: float  # over queries with relevant ids
    recall: float
    mrr: float
    leaks: int  # forbidden ids returned, over all queries: must be 0
    seconds: float
    queries: tuple[QueryScore, ...]


def evaluate(
    searcher: Searcher, golden: list[GoldenQuery], strategy: Strategy, k: int
) -> StrategyReport:
    scores = []
    start = time.perf_counter()
    for q in golden:
        result = searcher.search(q.query, role=q.role, filters=q.filters, k=k, strategy=strategy)
        ranked = unique_in_order(c.source_id for c in result.chunks)
        scores.append(
            QueryScore(
                id=q.id,
                ranked=tuple(ranked),
                hit=hit(ranked, q.relevant),
                recall=recall(ranked, q.relevant),
                rr=reciprocal_rank(ranked, q.relevant),
                leaked=tuple(s for s in ranked if s in q.forbidden),
            )
        )
    seconds = time.perf_counter() - start
    scored = [s for s, q in zip(scores, golden, strict=True) if q.relevant]
    n = len(scored) or 1
    return StrategyReport(
        strategy=strategy,
        k=k,
        hit_rate=sum(s.hit for s in scored) / n,
        recall=sum(s.recall for s in scored) / n,
        mrr=sum(s.rr for s in scored) / n,
        leaks=sum(len(s.leaked) for s in scores),
        seconds=seconds,
        queries=tuple(scores),
    )
