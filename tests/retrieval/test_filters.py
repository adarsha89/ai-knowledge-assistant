from datetime import UTC, datetime

import pytest
from langchain_chroma import Chroma
from pydantic import ValidationError

from app.domain.corpus import Module
from app.domain.permissions import Role
from app.ingestion.metadata import SourceType
from app.retrieval.filters import SearchFilters, matches, to_where
from tests.retrieval.conftest import CHUNKS, FEB

FILTERS = [
    SearchFilters(),
    SearchFilters(source_types=frozenset({SourceType.JIRA})),
    SearchFilters(modules=frozenset({Module.ORDERS})),
    SearchFilters(modules=frozenset({Module.ORDERS, Module.REFUNDS})),
    SearchFilters(updated_after=datetime.fromtimestamp(FEB, UTC)),
    SearchFilters(
        source_types=frozenset({SourceType.CONFLUENCE, SourceType.JIRA}),
        modules=frozenset({Module.PAYMENTS}),
        updated_before=datetime.fromtimestamp(FEB, UTC),
    ),
]


def test_no_filters_still_filters_access() -> None:
    assert to_where(SearchFilters(), Role.QA) == {"access": {"$in": ["internal", "public"]}}


def test_every_clause_is_anded_with_access_first() -> None:
    where = to_where(FILTERS[5], Role.QA)
    assert where["$and"][0] == {"access": {"$in": ["internal", "public"]}}
    assert len(where["$and"]) == 4


@pytest.mark.parametrize("filters", FILTERS)
@pytest.mark.parametrize("role", list(Role))
def test_chroma_where_and_python_predicate_agree(
    store: Chroma, filters: SearchFilters, role: Role
) -> None:
    """The vector arm and the keyword arm must see exactly the same chunks."""
    from_chroma = set(store.get(where=to_where(filters, role))["ids"])
    from_python = {c.id for c in CHUNKS if matches(c.metadata, filters, role)}
    assert from_chroma == from_python


def test_qa_never_matches_restricted_or_unknown_access() -> None:
    visible = {c.id for c in CHUNKS if matches(c.metadata, SearchFilters(), Role.QA)}
    assert "c-secret" not in visible and "c-odd" not in visible


def test_date_range_must_be_in_order() -> None:
    with pytest.raises(ValidationError, match="updated_after"):
        SearchFilters(
            updated_after=datetime(2026, 3, 1, tzinfo=UTC),
            updated_before=datetime(2026, 1, 1, tzinfo=UTC),
        )


def test_naive_datetimes_and_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        SearchFilters(updated_after=datetime(2026, 1, 1))  # naive: no tzinfo
    with pytest.raises(ValidationError):
        SearchFilters.model_validate({"access": ["restricted"]})  # access is not a user filter
