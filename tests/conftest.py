from collections.abc import Iterator
from pathlib import Path

import pytest
from ai_qe_core.testing import isolate_env

from app.clients.atlassian import RecordedJira
from app.config import PROJECT_ROOT, Settings, get_settings
from app.domain.approvals import ApprovalStore
from app.domain.corpus import Access
from app.ingestion.loaders.code import RepoSource
from app.ingestion.loaders.test_cases import read_test_cases
from app.mcp.server import Services
from app.services.api_spec import ApiSpecService, load_operations
from app.services.code import CodeService
from app.services.jira import JiraService, RecordedJiraReader
from app.services.test_case_writer import (
    CreateTestCasesService,
    OutboxTestCaseWriter,
    TestCaseDraft,
)
from app.services.test_cases import TestCaseService
from tests.support import DraftFactory, FakeClock, git

_PROJECT_PREFIXES = ("ATLASSIAN_", "JIRA_", "CONFLUENCE_", "GITHUB_", "GH_")


@pytest.fixture(autouse=True)
def _isolated_env(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[None]:
    """Every deterministic test runs with no credentials, no `.env` and no network."""
    if request.node.get_closest_marker("integration") or request.node.get_closest_marker("live"):
        yield
        return
    isolate_env(monkeypatch, _PROJECT_PREFIXES)
    monkeypatch.setitem(Settings.model_config, "env_file", None)  # never read the real .env
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def approvals(tmp_path: Path, clock: FakeClock) -> ApprovalStore:
    """A fresh SQLite store per test, with a fixed clock and predictable ids."""
    ids = iter(f"appr-{n}" for n in range(1, 100))
    return ApprovalStore(tmp_path / "approvals.db", clock=clock, new_id=lambda: next(ids))


@pytest.fixture
def jira() -> JiraService:
    """The recorded KAN responses (fixture data, no network)."""
    return JiraService(RecordedJiraReader(RecordedJira(PROJECT_ROOT / "knowledge" / "jira")), "KAN")


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, RepoSource]:
    """Local repo: commit 1 (pinned) → commit 2 changes a spec, .env and a helper."""
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    git("init", "-q", "-b", "main", cwd=root)
    git("config", "user.email", "t@example.com", cwd=root)
    git("config", "user.name", "t", cwd=root)
    (root / "tests" / "cart.spec.ts").write_text("test('adds a product', async () => {});\n")
    (root / "tests" / "keys.ts").write_text("export const k = 'pf_test_FAKE_0123456789abcdef';\n")
    (root / ".env").write_text("API_TOKEN=one\n")
    git("add", "-A", cwd=root)
    git("commit", "-q", "-m", "first", cwd=root)
    pinned = git("rev-parse", "HEAD", cwd=root)
    git("tag", "v1", cwd=root)
    (root / "tests" / "cart.spec.ts").write_text("test('removes a product', async () => {});\n")
    (root / ".env").write_text("API_TOKEN=two\n")
    git("commit", "-q", "-am", "second", cwd=root)
    source = RepoSource(
        name="fixture",
        url="https://github.com/adarsha89/fixture.git",
        pinned_commit=pinned,
        include=["tests/**/*.ts", ".env"],
        exclude=[],
        access=Access.INTERNAL,
    )
    return root, source


@pytest.fixture
def draft() -> DraftFactory:
    def make(**changes: object) -> TestCaseDraft:
        base: dict[str, object] = {
            "title": "Refund status API returns 404 for an unknown refund",
            "story_key": "KAN-21",
            "requirement_ids": ["REQ-REF-002"],
            "type": "negative",
            "priority": "high",
            "steps": ["Call GET /refunds/unknown"],
            "expected_result": "404 with error code REFUND_NOT_FOUND",
        }
        return TestCaseDraft.model_validate({**base, **changes})

    return make


@pytest.fixture
def services(
    jira: JiraService, repo: tuple[Path, RepoSource], approvals: ApprovalStore, tmp_path: Path
) -> Services:
    """Real services over fixture data: recorded Jira, a local repo, the real specs and CSV."""
    knowledge = PROJECT_ROOT / "knowledge"
    return Services(
        jira=jira,
        code=CodeService(*repo),
        api=ApiSpecService(load_operations(knowledge / "api")),
        test_cases=TestCaseService(read_test_cases(knowledge / "tests" / "test_cases.csv")),
        create=CreateTestCasesService(
            approvals,
            OutboxTestCaseWriter(tmp_path / "outbox.jsonl"),
            jira,
            {"REQ-REF-001", "REQ-REF-002", "REQ-PAY-001"},
        ),
    )
