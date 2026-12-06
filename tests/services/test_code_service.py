from pathlib import Path

import pytest

from app.domain.corpus import Access
from app.domain.errors import InvalidArgument, NotFound, PermissionDenied
from app.ingestion.loaders.code import RepoSource
from app.services.code import CodeService
from tests.support import ADMIN, QA, git

Repo = tuple[Path, RepoSource]


def test_diff_resolves_refs_and_hides_secret_files(repo: Repo) -> None:
    root, source = repo
    diff = CodeService(root, source).diff("v1", "main", QA)
    assert diff.base == source.pinned_commit and diff.head == git("rev-parse", "main", cwd=root)
    assert [f.path for f in diff.files] == ["tests/cart.spec.ts"]
    assert diff.hidden_files == 1  # .env changed too, and is never shown
    assert "+test('removes a product'" in diff.patch and "API_TOKEN" not in diff.patch
    assert not diff.truncated


def test_diff_can_be_limited_to_a_path(repo: Repo) -> None:
    root, source = repo
    assert CodeService(root, source).diff("HEAD~1", "HEAD", QA, path="tests/keys.ts").files == []


@pytest.mark.parametrize(
    "ref", ["--output=/tmp/x", "-p", "v1..main", "main@{1}", "HEAD; rm -rf /", "a b", ""]
)
def test_dangerous_refs_are_rejected_before_git_runs(repo: Repo, ref: str) -> None:
    with pytest.raises(InvalidArgument, match="invalid ref"):
        CodeService(*repo).diff(ref, "HEAD", QA)


@pytest.mark.parametrize("path", ["../outside", "/etc/passwd", ".env", "tests/../../x", "-x"])
def test_bad_paths_are_rejected(repo: Repo, path: str) -> None:
    with pytest.raises(InvalidArgument, match="invalid path"):
        CodeService(*repo).diff("HEAD~1", "HEAD", QA, path=path)


def test_unknown_ref_is_not_found(repo: Repo) -> None:
    with pytest.raises(NotFound, match="no-such-branch"):
        CodeService(*repo).diff("no-such-branch", "HEAD", QA)


def test_search_reads_the_pinned_commit_only(repo: Repo) -> None:
    service = CodeService(*repo)
    assert [(m.path, m.line) for m in service.search("adds a product", QA)] == [
        ("tests/cart.spec.ts", 1)
    ]
    assert service.search("removes a product", QA) == []  # only in the newer commit


def test_search_skips_secret_files_and_redacts(repo: Repo) -> None:
    service = CodeService(*repo)
    assert service.search("API_TOKEN", QA) == []
    [match] = service.search("export const k", QA)
    assert "pf_test_" not in match.text and "[REDACTED]" in match.text


@pytest.mark.parametrize("query", ["x", "a\nb", "q" * 201])
def test_search_query_limits(repo: Repo, query: str) -> None:
    with pytest.raises(InvalidArgument):
        CodeService(*repo).search(query, QA)


def test_restricted_repository_needs_admin(repo: Repo) -> None:
    root, source = repo
    secret = CodeService(root, source.model_copy(update={"access": Access.RESTRICTED}))
    with pytest.raises(PermissionDenied):
        secret.search("adds", QA)
    assert secret.search("adds", ADMIN)
