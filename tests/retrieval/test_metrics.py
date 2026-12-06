import pytest

from app.retrieval.metrics import hit, recall, reciprocal_rank, unique_in_order


def test_unique_in_order_keeps_the_best_rank() -> None:
    assert unique_in_order(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("ranked", "relevant", "expected"),
    [
        (["x", "a"], {"a", "b"}, (1.0, 0.5, 0.5)),
        (["x", "y"], {"a"}, (0.0, 0.0, 0.0)),
        (["a", "b"], {"a", "b"}, (1.0, 1.0, 1.0)),
        ([], {"a"}, (0.0, 0.0, 0.0)),
    ],
)
def test_hit_recall_rr(ranked: list[str], relevant: set[str], expected: tuple[float, ...]) -> None:
    assert (
        hit(ranked, relevant),
        recall(ranked, relevant),
        reciprocal_rank(ranked, relevant),
    ) == expected


def test_recall_with_nothing_relevant_is_zero() -> None:
    assert recall(["a"], set()) == 0.0
