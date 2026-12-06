import asyncio

from app.clients.atlassian import Json, RecordedConfluence
from app.config import Settings
from app.domain.corpus import Access
from app.ingestion.loaders.confluence import page_document, storage_to_markdown


def _pages(settings: Settings) -> list[Json]:
    return asyncio.run(RecordedConfluence(settings.knowledge_dir / "confluence").list_pages())


def test_storage_format_to_markdown() -> None:
    html = (
        "<h2>Errors</h2><table><tbody><tr><th>Case</th><th>HTTP</th></tr>"
        "<tr><td>Day 31</td><td><code>422</code></td></tr></tbody></table>"
        '<ac:structured-macro ac:name="warning"><ac:parameter ac:name="title">x</ac:parameter>'
        "<ac:rich-text-body><p>Archived.</p></ac:rich-text-body></ac:structured-macro>"
    )
    md = storage_to_markdown(html)
    assert md.startswith("## Errors")
    assert "| Day 31 | `422` |" in md
    assert "> **Warning:**" in md and "Archived." in md and "title" not in md


def test_only_seed_pages_are_ingested(settings: Settings) -> None:
    docs = [
        d
        for p in _pages(settings)
        if (d := page_document(p, seed_label=settings.seed_label, project_key="KAN"))
    ]
    assert len(_pages(settings)) == 12 and len(docs) == 8


def test_pf4_pf5_status_and_access(settings: Settings) -> None:
    by_title = {
        p["title"]: page_document(p, seed_label=settings.seed_label, project_key="KAN")
        for p in _pages(settings)
    }
    v1, runbook = (
        by_title["Refund rules v1 (archived)"],
        by_title["Payment provider integration and incident runbook"],
    )
    assert v1 is not None and runbook is not None
    assert v1.chunks[0].metadata.status == "archived"
    assert {c.metadata.access for c in runbook.chunks} == {Access.RESTRICTED}


def test_missing_access_label_defaults_to_restricted() -> None:
    page: Json = {
        "id": "1",
        "title": "No labels",
        "labels": {"results": [{"name": "shopflow-seed"}]},
        "version": {"createdAt": "2026-12-04T10:00:00.000Z"},
        "body": {"storage": {"value": "<p>Some body text that is long enough.</p>"}},
    }
    doc = page_document(page, seed_label="shopflow-seed", project_key="KAN")
    assert doc is not None and doc.chunks[0].metadata.access is Access.RESTRICTED
