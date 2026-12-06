"""FR3 retrieval: access + metadata filters → vector and BM25 → RRF fusion → rerank → top-k."""

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from langchain_chroma import Chroma

from app.domain.permissions import Role, can_see
from app.retrieval.filters import SearchFilters, Where, matches, to_where
from app.retrieval.keyword import KeywordIndex, StoredChunk
from app.retrieval.rerank import Reranker

log = logging.getLogger(__name__)

# KAN-28, REQ-REF-002, TC-CHK-004: an ID the user typed is looked up, not searched for.
_NAMED_ID = re.compile(r"\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+\b", re.IGNORECASE)


def named_ids(query: str) -> list[str]:
    return list(dict.fromkeys(m.upper() for m in _NAMED_ID.findall(query)))


class Strategy(StrEnum):
    VECTOR = "vector"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: Mapping[str, Any]
    score: float  # the score of the final ordering: RRF, or the cross-encoder's
    vector_rank: int | None  # 1-based rank in each arm (None: that arm didn't find it)
    keyword_rank: int | None
    exact: bool = False  # its source_id was named in the query: pinned first

    @property
    def source_id(self) -> str:
        return str(self.metadata["source_id"])


@dataclass(frozen=True)
class RetrievalResult:
    """Everything a trace or an evaluation needs to explain why these chunks came back."""

    query: str
    role: Role
    filters: SearchFilters
    strategy: Strategy
    reranked: bool  # False when not requested, or when the reranker failed (fallback)
    chunks: tuple[RetrievedChunk, ...]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Each ranking lists ids best-first. Score = Σ 1 / (k + rank). Ties keep first-seen order."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)  # sorted() is stable


class HybridRetriever:
    def __init__(
        self,
        store: Chroma,
        keyword: KeywordIndex,
        reranker: Reranker | None = None,
        *,
        fetch_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self._store = store
        self._keyword = keyword
        self._reranker = reranker
        self._fetch_k = fetch_k
        self._rrf_k = rrf_k

    def search(
        self,
        query: str,
        *,
        role: Role,
        filters: SearchFilters | None = None,
        k: int = 5,
        strategy: Strategy = Strategy.HYBRID_RERANK,
    ) -> RetrievalResult:
        if not query.strip():
            raise ValueError("query must not be empty")
        if not 1 <= k <= self._fetch_k:
            raise ValueError(f"k must be between 1 and {self._fetch_k}")
        filters = filters or SearchFilters()

        found: dict[str, StoredChunk] = {}
        rankings: list[list[str]] = []
        vector_ids: list[str] = []
        keyword_ids: list[str] = []
        if strategy is not Strategy.KEYWORD:
            hits = self._store.similarity_search_with_score(
                query, k=self._fetch_k, filter=to_where(filters, role)
            )
            for doc, _distance in hits:
                if doc.id is not None:
                    found[doc.id] = StoredChunk(doc.id, doc.page_content, doc.metadata)
                    vector_ids.append(doc.id)
            rankings.append(vector_ids)
        if strategy is not Strategy.VECTOR:
            for chunk, _score in self._keyword.search(
                query, allowed=lambda meta: matches(meta, filters, role), k=self._fetch_k
            ):
                found[chunk.id] = chunk
                keyword_ids.append(chunk.id)
            rankings.append(keyword_ids)

        pinned: list[str] = []
        if strategy in (Strategy.HYBRID, Strategy.HYBRID_RERANK) and (ids := named_ids(query)):
            where: Where = {"$and": [{"source_id": {"$in": ids}}, to_where(filters, role)]}
            exact = self._store.get(where=where, include=["documents", "metadatas"])
            for chunk_id, text, meta in zip(
                exact["ids"], exact["documents"], exact["metadatas"], strict=True
            ):
                found[chunk_id] = StoredChunk(chunk_id, text, meta)
                pinned.append(chunk_id)

        # Defence in depth: every lookup already filters, and nothing hidden leaves this method.
        ranked = [
            (chunk_id, score)
            for chunk_id, score in reciprocal_rank_fusion(rankings, self._rrf_k)
            if chunk_id not in pinned and can_see(role, found[chunk_id].metadata.get("access"))
        ]
        reranked = False
        if strategy is Strategy.HYBRID_RERANK and self._reranker is not None and ranked:
            pool = ranked[: self._fetch_k]
            try:
                scores = self._reranker.score(query, [found[cid].text for cid, _ in pool])
            except Exception:  # a broken reranker degrades to hybrid, it doesn't fail the answer
                log.warning("reranker failed; returning the fused order", exc_info=True)
            else:
                ranked = sorted(
                    zip((cid for cid, _ in pool), scores, strict=True),
                    key=lambda pair: pair[1],
                    reverse=True,
                )
                reranked = True

        vector_rank = {cid: n for n, cid in enumerate(vector_ids, start=1)}
        keyword_rank = {cid: n for n, cid in enumerate(keyword_ids, start=1)}
        ordered = [
            (cid, 1.0) for cid in pinned if can_see(role, found[cid].metadata.get("access"))
        ] + ranked
        chunks = tuple(
            RetrievedChunk(
                chunk_id=cid,
                text=found[cid].text,
                metadata=found[cid].metadata,
                score=score,
                vector_rank=vector_rank.get(cid),
                keyword_rank=keyword_rank.get(cid),
                exact=cid in pinned,
            )
            for cid, score in ordered[:k]
        )
        return RetrievalResult(query, role, filters, strategy, reranked, chunks)
