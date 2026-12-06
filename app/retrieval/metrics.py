"""Deterministic retrieval metrics over source IDs (no LLM judge): hit rate, recall, MRR."""

from collections.abc import Collection, Iterable, Sequence


def unique_in_order(source_ids: Iterable[str]) -> list[str]:
    """Several chunks of one source count once, at the rank of its best chunk."""
    return list(dict.fromkeys(source_ids))


def hit(ranked: Sequence[str], relevant: Collection[str]) -> float:
    return 1.0 if any(s in relevant for s in ranked) else 0.0


def recall(ranked: Sequence[str], relevant: Collection[str]) -> float:
    return len(set(ranked) & set(relevant)) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str]) -> float:
    for rank, source_id in enumerate(ranked, start=1):
        if source_id in relevant:
            return 1.0 / rank
    return 0.0
