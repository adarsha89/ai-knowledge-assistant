"""Git read service (FR6 `get_git_diff`, `search_code`) over the pinned local checkout."""

import re
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel

from app.domain.errors import InvalidArgument, NotFound, PermissionDenied
from app.domain.permissions import Caller, can_see
from app.ingestion.loaders.code import RepoSource, list_files
from app.ingestion.redaction import is_secret_file, redact

# A ref: SHA, branch, tag, HEAD~2. No leading "-" (option injection), no ".." (ranges),
# no "@{" (reflog), no spaces: the value is still passed as one argv item, never via a shell.
_REF = re.compile(r"^(?!-)(?!.*\.\.)(?!.*@\{)[A-Za-z0-9][A-Za-z0-9._/~^-]{0,99}$")
_PATH = re.compile(r"^(?![/-])(?!.*(?:^|/)\.\.(?:/|$))[A-Za-z0-9._/@*-]{1,200}$")
MAX_PATCH_CHARS = 20_000
MAX_MATCHES = 50


class FileChange(BaseModel):
    status: str  # A, M, D, R100…
    path: str


class GitDiff(BaseModel):
    base: str  # resolved full SHAs: the answer can cite exactly what was compared
    head: str
    files: list[FileChange]
    patch: str
    truncated: bool
    hidden_files: int  # secret files left out of the result


class CodeMatch(BaseModel):
    path: str
    line: int
    text: str


class CodeService:
    def __init__(self, root: Path, source: RepoSource, *, timeout_s: float = 30) -> None:
        self._root, self._source, self._timeout = root, source, timeout_s
        git = shutil.which("git")
        if git is None:
            raise RuntimeError("git is not installed")
        self._git_bin = git

    def _git(self, *args: str, ok: tuple[int, ...] = (0,)) -> str:
        result = subprocess.run(  # noqa: S603 - argv list, validated values, no shell
            [self._git_bin, *args],
            cwd=self._root,
            capture_output=True,
            text=True,
            timeout=self._timeout,
            check=False,
        )
        if result.returncode not in ok:
            raise NotFound(
                result.stderr.strip().splitlines()[-1] if result.stderr else "git failed"
            )
        return result.stdout

    def _check_access(self, caller: Caller) -> None:
        if not can_see(caller.role, self._source.access):
            raise PermissionDenied("this repository is not available to your role")

    def _resolve(self, ref: str) -> str:
        if not _REF.match(ref):
            raise InvalidArgument(f"invalid ref {ref!r}")
        try:
            return self._git(
                "rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}"
            ).strip()
        except NotFound:
            raise NotFound(f"ref {ref!r} not found") from None

    @staticmethod
    def _check_path(path: str | None) -> list[str]:
        if path is None:
            return []
        if not _PATH.match(path) or is_secret_file(path):
            raise InvalidArgument(f"invalid path {path!r}")
        return [path]

    def diff(self, base: str, head: str, caller: Caller, path: str | None = None) -> GitDiff:
        self._check_access(caller)
        base_sha, head_sha = self._resolve(base), self._resolve(head)
        pathspec = self._check_path(path)
        changes = []
        for line in self._git(
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--name-status",
            base_sha,
            head_sha,
            "--",
            *pathspec,
        ).splitlines():
            status, *paths = line.split("\t")
            changes.append(FileChange(status=status, path=paths[-1]))
        shown = [c for c in changes if not is_secret_file(c.path)]
        patch = ""
        if shown:
            patch = self._git(
                "diff",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                base_sha,
                head_sha,
                "--",
                *[c.path for c in shown],
            )
        patch = redact(patch)[0]
        return GitDiff(
            base=base_sha,
            head=head_sha,
            files=shown,
            patch=patch[:MAX_PATCH_CHARS],
            truncated=len(patch) > MAX_PATCH_CHARS,
            hidden_files=len(changes) - len(shown),
        )

    def search(self, query: str, caller: Caller, path: str | None = None) -> list[CodeMatch]:
        """Fixed-string search at the pinned commit, in the same files ingestion reads."""
        self._check_access(caller)
        if not 2 <= len(query) <= 200 or "\n" in query:
            raise InvalidArgument("query must be 2-200 characters on one line")
        pathspec = self._check_path(path)
        allowed = set(list_files(self._root, self._source))
        out = self._git(
            "grep",
            "-n",
            "-I",
            "-F",
            "-i",
            "--no-color",
            "-e",
            query,
            self._source.pinned_commit,
            "--",
            *pathspec,
            ok=(0, 1),  # 1 = no match
        )
        matches = []
        for row in out.splitlines():
            _commit, file, line, text = row.split(":", 3)
            if file in allowed:
                matches.append(CodeMatch(path=file, line=int(line), text=redact(text.strip())[0]))
            if len(matches) == MAX_MATCHES:
                break
        return matches
