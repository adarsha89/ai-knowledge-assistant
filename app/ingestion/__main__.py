"""Re-ingest one source or all: `uv run python -m app.ingestion [--source jira ...]`."""

import argparse
import asyncio

from langchain_chroma import Chroma

from app.clients.atlassian import (
    AtlassianError,
    AtlassianHttp,
    ConfluenceSource,
    JiraSource,
    LiveConfluence,
    LiveJira,
    RecordedConfluence,
    RecordedJira,
    make_http_client,
    verify_credentials,
)
from app.config import Settings, get_settings
from app.ingestion.errors import CorpusError
from app.ingestion.index import open_store
from app.ingestion.loaders.code import RepoSource, ensure_checkout
from app.ingestion.metadata import SourceType
from app.ingestion.pipeline import Summary, sync_code, sync_confluence, sync_files, sync_jira
from app.llm import get_embeddings


async def run(sources: list[SourceType], settings: Settings | None = None) -> list[Summary]:
    settings = settings or get_settings()
    store = open_store(settings, get_embeddings(settings))
    summaries: list[Summary] = []
    for source_type in (s for s in sources if s not in (SourceType.JIRA, SourceType.CONFLUENCE)):
        if source_type is SourceType.CODE:
            manifest = settings.knowledge_dir / "repo" / "source.json"
            repo = RepoSource.model_validate_json(manifest.read_text(encoding="utf-8"))
            root = ensure_checkout(repo, settings.repos_dir / repo.name)
            summaries.append(sync_code(store, root, repo))
        else:
            summaries.append(sync_files(store, settings, source_type))
    if SourceType.JIRA in sources or SourceType.CONFLUENCE in sources:
        if settings.source_mode == "live":
            async with make_http_client(settings) as client:
                http = AtlassianHttp(client)
                await verify_credentials(http)  # before anything can be deleted
                jira = LiveJira(http, settings.jira_project_key, settings.atlassian_max_pages)
                wiki = LiveConfluence(
                    http, settings.confluence_space_key, settings.atlassian_max_pages
                )
                summaries += await _atlassian(sources, store, jira, wiki, settings)
        else:
            jira_rec = RecordedJira(settings.knowledge_dir / "jira")
            wiki_rec = RecordedConfluence(settings.knowledge_dir / "confluence")
            summaries += await _atlassian(sources, store, jira_rec, wiki_rec, settings)
    return summaries


async def _atlassian(
    sources: list[SourceType],
    store: Chroma,
    jira: JiraSource,
    wiki: ConfluenceSource,
    settings: Settings,
) -> list[Summary]:
    out: list[Summary] = []
    if SourceType.JIRA in sources:
        out.append(await sync_jira(store, jira, settings.jira_project_key))
    if SourceType.CONFLUENCE in sources:
        out.append(await sync_confluence(store, wiki, settings))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=[s.value for s in SourceType],
        action="append",
        help="repeatable; default: all sources",
    )
    args = parser.parse_args()
    sources = [SourceType(s) for s in args.source] if args.source else list(SourceType)
    try:
        summaries = asyncio.run(run(sources))
    except (CorpusError, AtlassianError) as error:  # say what to fix, no traceback
        raise SystemExit(f"ingestion stopped: {error}") from None
    row = "{:<12} {:>6} {:>8} {:>8} {:>8} {:>9}"
    print(row.format("source", "added", "updated", "removed", "skipped", "redacted"))
    for s in summaries:
        print(row.format(s.source_type, s.added, s.updated, s.removed, s.skipped, s.redactions))


if __name__ == "__main__":
    main()
