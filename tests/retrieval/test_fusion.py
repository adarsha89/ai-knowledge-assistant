import pytest

from app.retrieval.hybrid import named_ids, reciprocal_rank_fusion


def test_rrf_scores_are_summed_reciprocal_ranks() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_found_by_both_arms_ranks_first() -> None:
    assert [i for i, _ in reciprocal_rank_fusion([["a", "b"], ["b", "c"]])] == ["b", "a", "c"]


def test_ties_keep_first_seen_order() -> None:
    assert [i for i, _ in reciprocal_rank_fusion([["x"], ["y"]])] == ["x", "y"]


def test_one_list_keeps_its_order_and_empty_input_is_empty() -> None:
    assert [i for i, _ in reciprocal_rank_fusion([["c", "a", "b"]])] == ["c", "a", "b"]
    assert reciprocal_rank_fusion([[], []]) == []


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("what is KAN-28?", ["KAN-28"]),
        ("kan-28 vs REQ-PAY-001, again kan-28", ["KAN-28", "REQ-PAY-001"]),
        ("TC-CHK-004", ["TC-CHK-004"]),
        ("refund window of 30 days", []),
        ("3-D Secure", []),  # no letters-then-digits ID
    ],
)
def test_named_ids(query: str, expected: list[str]) -> None:
    assert named_ids(query) == expected
