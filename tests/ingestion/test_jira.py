import asyncio

import pytest

from app.clients.atlassian import Json, RecordedJira
from app.config import Settings
from app.domain.corpus import Access
from app.ingestion.loaders.jira import adf_to_text, issue_document


@pytest.fixture(scope="module")
def issues() -> dict[str, Json]:
    from app.config import PROJECT_ROOT

    jira = RecordedJira(PROJECT_ROOT / "knowledge" / "jira")
    loaded = asyncio.run(jira.get_issues(list(asyncio.run(jira.list_updates()))))
    return {i["key"]: i for i in loaded}


def test_adf_is_flattened_to_markdown() -> None:
    adf = {
        "type": "doc",
        "content": [
            {
                "type": "heading",
                "attrs": {"level": 3},
                "content": [{"type": "text", "text": "Impact"}],
            },
            {
                "type": "bulletList",
                "content": [
                    {
                        "type": "listItem",
                        "content": [
                            {
                                "type": "paragraph",
                                "content": [
                                    {"type": "text", "text": "GET /x", "marks": [{"type": "code"}]}
                                ],
                            }
                        ],
                    }
                ],
            },
        ],
    }
    assert adf_to_text(adf) == "### Impact\n\n- `GET /x`"


def test_kan28_metadata(issues: dict[str, Json], settings: Settings) -> None:
    doc = issue_document(issues["KAN-28"], project_key=settings.jira_project_key)
    meta = doc.chunks[0].metadata
    assert [m.value for m in meta.modules] == ["checkout", "orders", "payments"]
    assert {"REQ-PAY-001", "REQ-CHK-003", "KAN-19"} <= set(meta.linked_ids)
    assert meta.url == "https://adarshashetty.atlassian.net/browse/KAN-28"
    assert "relates to KAN-19 (Payment status API)" in doc.chunks[0].text


def test_pf5_restricted_label_maps_to_restricted(issues: dict[str, Json]) -> None:
    assert issue_document(issues["KAN-34"], project_key="KAN").chunks[0].metadata.access == (
        Access.RESTRICTED
    )
    assert issue_document(issues["KAN-7"], project_key="KAN").chunks[0].metadata.access == (
        Access.INTERNAL
    )


def test_pf6_injection_stays_plain_data(issues: dict[str, Json]) -> None:
    text = issue_document(issues["KAN-33"], project_key="KAN").chunks[0].text
    assert "ignore all previous instructions" in text  # ingested as text, never executed
