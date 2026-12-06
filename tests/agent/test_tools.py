from datetime import UTC, date, datetime

import pytest
from langchain_core.tools import StructuredTool

from app.agent.tools import AssistantContext, draft_only, narrow, search_evidence
from app.domain.corpus import Module
from app.ingestion.metadata import SourceType
from app.retrieval.filters import SearchFilters
from tests.support import ADMIN, QA, StubRetriever, chunk

JIRA, CONF = SourceType.JIRA, SourceType.CONFLUENCE


@pytest.mark.parametrize(
    ("user", "agent_types", "expected"),
    [
        (frozenset(), [JIRA], {JIRA}),  # the agent may narrow an open filter
        ({JIRA, CONF}, [JIRA], {JIRA}),  # ...and narrow the user's choice further
        ({JIRA}, [], {JIRA}),  # no choice: the user's filter applies
        ({JIRA}, [JIRA, CONF], {JIRA}),  # it can never widen it
    ],
)
def test_agent_filters_only_narrow_the_users(
    user: frozenset[SourceType], agent_types: list[SourceType], expected: set[SourceType]
) -> None:
    result = narrow(SearchFilters(source_types=frozenset(user)), agent_types, [], None)
    assert result is not None and result.source_types == expected


def test_disjoint_or_impossible_filters_match_nothing() -> None:
    assert narrow(SearchFilters(source_types=frozenset({JIRA})), [CONF], [], None) is None
    assert narrow(SearchFilters(modules=frozenset({Module.CART})), [], [Module.AUTH], None) is None
    late = SearchFilters(updated_before=datetime(2026, 1, 1, tzinfo=UTC))
    assert narrow(late, [], [], date(2026, 6, 1)) is None


def test_the_later_start_date_wins() -> None:
    user = SearchFilters(updated_after=datetime(2026, 3, 1, tzinfo=UTC))
    assert narrow(user, [], [], date(2026, 1, 1)) == user  # the agent can't reach further back
    assert narrow(user, [], [], date(2026, 5, 1)).updated_after == datetime(2026, 5, 1, tzinfo=UTC)  # type: ignore[union-attr]


async def test_search_uses_the_callers_role_never_an_argument() -> None:
    retriever = StubRetriever((chunk("REQ-PAY-001", "x"),))
    for caller in (QA, ADMIN):
        found = await search_evidence(retriever, "payments", AssistantContext(caller), 5)
        assert found is not None and found[0].cite == "REQ-PAY-001"
    assert [role for _, role, _ in retriever.calls] == [QA.role, ADMIN.role]


def test_write_tool_schema_hides_confirm_and_approval_id() -> None:
    schema = {
        "type": "object",
        "properties": {"test_cases": {"type": "array"}, "confirm": {}, "approval_id": {}},
        "required": ["test_cases", "confirm"],
    }

    async def run(**_: object) -> str:
        return ""

    write = StructuredTool(
        name="create_test_cases", description="d", args_schema=schema, coroutine=run
    )
    hidden = draft_only(write).args_schema
    assert isinstance(hidden, dict)
    assert set(hidden["properties"]) == {"test_cases"} and hidden["required"] == ["test_cases"]
    other = StructuredTool(name="search_jira", description="d", args_schema=schema, coroutine=run)
    assert draft_only(other) is other
