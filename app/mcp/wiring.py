"""Build the services from Settings: live or recorded Jira, the pinned Git checkout, files."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta

from app.clients.atlassian import AtlassianHttp, LiveJira, RecordedJira, make_http_client
from app.config import Settings
from app.domain.approvals import ApprovalStore
from app.ingestion.loaders.code import RepoSource, ensure_checkout
from app.ingestion.loaders.requirements import read_requirements
from app.ingestion.loaders.test_cases import read_test_cases
from app.mcp.server import Services
from app.services.api_spec import ApiSpecService, load_operations
from app.services.code import CodeService
from app.services.jira import JiraReader, JiraService, LiveJiraReader, RecordedJiraReader
from app.services.test_case_writer import (
    CreateTestCasesService,
    JiraTestCaseWriter,
    OutboxTestCaseWriter,
    TestCaseWriter,
)
from app.services.test_cases import TestCaseService


def local_services(
    settings: Settings, reader: JiraReader, writer: TestCaseWriter, approvals: ApprovalStore
) -> Services:
    repo = RepoSource.model_validate_json(
        (settings.knowledge_dir / "repo" / "source.json").read_text(encoding="utf-8")
    )
    jira = JiraService(reader, settings.jira_project_key)
    requirement_ids = {
        r.id for doc in read_requirements(settings.requirements_dir) for r in doc.requirements
    }
    return Services(
        jira=jira,
        code=CodeService(ensure_checkout(repo, settings.repos_dir / repo.name), repo),
        api=ApiSpecService(load_operations(settings.knowledge_dir / "api")),
        test_cases=TestCaseService(read_test_cases(settings.test_cases_csv)),
        create=CreateTestCasesService(approvals, writer, jira, requirement_ids),
    )


def approval_store(settings: Settings) -> ApprovalStore:
    return ApprovalStore(settings.approvals_db, ttl=timedelta(seconds=settings.approval_ttl_s))


@asynccontextmanager
async def open_services(settings: Settings) -> AsyncIterator[Services]:
    approvals = approval_store(settings)
    if settings.source_mode == "live":
        async with make_http_client(settings) as client:
            http = AtlassianHttp(client)
            live = LiveJira(http, settings.jira_project_key, settings.atlassian_max_pages)
            yield local_services(
                settings,
                LiveJiraReader(live, settings.jira_project_key),
                JiraTestCaseWriter(http, settings.jira_project_key),
                approvals,
            )
    else:
        recorded = RecordedJiraReader(RecordedJira(settings.knowledge_dir / "jira"))
        yield local_services(
            settings, recorded, OutboxTestCaseWriter(settings.jira_outbox), approvals
        )
