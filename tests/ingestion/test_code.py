import shutil
import subprocess
from pathlib import Path

import pytest

from app.domain.corpus import Access
from app.ingestion.errors import CorpusError
from app.ingestion.loaders.code import (
    RepoSource,
    code_documents,
    ensure_checkout,
    list_files,
    typescript_units,
)

SPEC = b"""import { test } from '../fixtures';

test.describe('Cart', () => {
  test('adds a product', { tag: ['@p1', '@cart-add-product'] }, async ({ page }) => {
    await page.goto('/');
  });
});
"""


GIT = shutil.which("git") or "git"


def git(*args: str, cwd: Path) -> str:
    result = subprocess.run(  # noqa: S603
        [GIT, *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


@pytest.fixture
def origin(tmp_path: Path) -> tuple[Path, str]:
    """A local repo with two commits: no network, no GitHub."""
    repo = tmp_path / "origin"
    (repo / "tests").mkdir(parents=True)
    git("init", "-q", "-b", "main", cwd=repo)
    git("config", "user.email", "t@example.com", cwd=repo)
    git("config", "user.name", "t", cwd=repo)
    (repo / "tests" / "cart.spec.ts").write_bytes(SPEC)
    (repo / ".env").write_text("API_TOKEN=should-never-be-read\n")
    (repo / "notes.txt").write_text("not included\n")
    git("add", "-A", cwd=repo)
    git("commit", "-q", "-m", "first", cwd=repo)
    pinned = git("rev-parse", "HEAD", cwd=repo)
    (repo / "tests" / "cart.spec.ts").write_bytes(SPEC.replace(b"adds", b"CHANGED"))
    git("commit", "-q", "-am", "second", cwd=repo)
    return repo, pinned


def source(url: str, commit: str) -> RepoSource:
    return RepoSource(
        name="fixture",
        url=url,
        pinned_commit=commit,
        include=["tests/**/*.ts", ".env"],
        exclude=[],
        access=Access.INTERNAL,
    )


def test_checkout_pins_the_commit_and_skips_secret_files(
    origin: tuple[Path, str], tmp_path: Path
) -> None:
    repo, pinned = origin
    src = source(repo.as_uri(), pinned)
    root = ensure_checkout(src, tmp_path / "clone", allowed_prefixes=(repo.as_uri(),))
    assert git("rev-parse", "HEAD", cwd=root) == pinned
    assert list_files(root, src) == ["tests/cart.spec.ts"]  # .env included by glob, still skipped
    [doc] = code_documents(root, src)
    [chunk] = doc.chunks
    assert chunk.metadata.location == "tests/cart.spec.ts:L4-L6"
    assert "adds a product" in chunk.text  # the pinned commit, not the newer one
    assert chunk.metadata.test_tags == ["cart-add-product", "p1"]


def test_repo_outside_allow_list_is_refused(origin: tuple[Path, str], tmp_path: Path) -> None:
    repo, pinned = origin
    with pytest.raises(CorpusError, match="allow-listed"):
        ensure_checkout(source(repo.as_uri(), pinned), tmp_path / "clone")


def test_branch_name_is_not_a_valid_pin() -> None:
    with pytest.raises(ValueError, match="pinned_commit"):
        source("https://github.com/adarsha89/x.git", "main")


def test_one_unit_per_test_with_describe_in_title() -> None:
    [unit] = typescript_units("tests/cart.spec.ts", SPEC)
    assert unit.title == "Cart > adds a product" and (unit.start, unit.end) == (4, 6)
