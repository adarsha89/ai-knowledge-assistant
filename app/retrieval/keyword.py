"""BM25 keyword search over the indexed chunks (bm25s): exact IDs, paths, error codes."""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import bm25s
import numpy as np
from langchain_chroma import Chroma

_WORD = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_SPLIT = re.compile(r"[-_.]")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "them",
        "there",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lower-case words; an ID like REQ-PAY-001 is kept whole *and* split into its parts.

    The whole token makes `KAN-28` match only KAN-28 (not KAN-2); the parts let
    "payment 001" still find it.
    """
    tokens: list[str] = []
    for word in _WORD.findall(text.lower()):
        parts = [p for p in _SPLIT.split(word) if p]
        if len(parts) > 1:
            tokens.append(word)
        tokens.extend(p for p in parts if p not in STOPWORDS)
    return tokens


@dataclass(frozen=True)
class StoredChunk:
    id: str
    text: str
    metadata: Mapping[str, Any]


class KeywordIndex:
    """Built from a snapshot of the vector store: rebuild it after an ingestion run."""

    def __init__(self, chunks: Sequence[StoredChunk]) -> None:
        self._chunks = list(chunks)
        self._bm25 = bm25s.BM25()
        if self._chunks:
            self._bm25.index([tokenize(c.text) for c in self._chunks], show_progress=False)

    @classmethod
    def from_store(cls, store: Chroma) -> Self:
        data = store.get(include=["documents", "metadatas"])
        return cls(
            [
                StoredChunk(chunk_id, text, dict(meta))
                for chunk_id, text, meta in zip(
                    data["ids"], data["documents"], data["metadatas"], strict=True
                )
            ]
        )

    def __len__(self) -> int:
        return len(self._chunks)

    def search(
        self, query: str, *, allowed: Callable[[Mapping[str, Any]], bool], k: int
    ) -> list[tuple[StoredChunk, float]]:
        """Top-k allowed chunks by BM25 score; chunks the caller may not see score 0."""
        tokens = tokenize(query)
        if not tokens or not self._chunks:
            return []
        mask = np.array([allowed(c.metadata) for c in self._chunks], dtype=np.float32)
        scores = self._bm25.get_scores(tokens, weight_mask=mask)
        order = np.argsort(-scores, kind="stable")[:k]  # stable: ties keep index order
        return [(self._chunks[i], float(scores[i])) for i in order if scores[i] > 0]
