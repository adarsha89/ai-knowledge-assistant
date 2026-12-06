from app.domain.permissions import Role
from app.retrieval.filters import SearchFilters, matches
from app.retrieval.keyword import KeywordIndex, tokenize
from tests.retrieval.conftest import CHUNKS


def everyone(_: object) -> bool:
    return True


def test_ids_are_kept_whole_and_split() -> None:
    assert tokenize("See REQ-PAY-001 and KAN-28.") == [
        "see",
        "req-pay-001",
        "req",
        "pay",
        "001",
        "kan-28",
        "kan",
        "28",
    ]


def test_stopwords_and_punctuation_are_dropped() -> None:
    assert tokenize("What is the refund window?") == ["refund", "window"]


def test_whole_id_token_outranks_a_shared_prefix() -> None:
    """Both chunks that contain "KAN-28" beat KAN-34, which only shares the "kan" part."""
    hits = KeywordIndex(CHUNKS).search("KAN-28", allowed=everyone, k=3)
    assert {c.id for c, _ in hits[:2]} == {"c-bug", "c-arch"}
    assert hits[2][0].id == "c-secret" and hits[2][1] < hits[1][1]


def test_hidden_chunks_never_come_back() -> None:
    index = KeywordIndex(CHUNKS)
    hits = index.search(
        "card number debug logs payment",
        allowed=lambda m: matches(m, SearchFilters(), Role.QA),
        k=10,
    )
    assert {c.id for c, _ in hits}.isdisjoint({"c-secret", "c-odd"})


def test_no_usable_tokens_or_empty_index_returns_nothing() -> None:
    assert KeywordIndex(CHUNKS).search("the of and", allowed=everyone, k=5) == []
    assert KeywordIndex([]).search("refund", allowed=everyone, k=5) == []


def test_only_positive_scores_are_returned() -> None:
    hits = KeywordIndex(CHUNKS).search("refund", allowed=everyone, k=10)
    assert hits and all(score > 0 for _, score in hits)
    assert "c-bug" not in {c.id for c, _ in hits}
