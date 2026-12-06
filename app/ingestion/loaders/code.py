"""Git source: checkout at a pinned commit, chunk TypeScript by test / declaration."""

import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

import tree_sitter_typescript as ts_typescript
from langchain_text_splitters import MarkdownHeaderTextSplitter
from pydantic import BaseModel, ConfigDict, Field
from tree_sitter import Language, Node, Parser

from app.domain.corpus import Access, Module
from app.ingestion.errors import CorpusError
from app.ingestion.metadata import Chunk, ChunkMetadata, SourceDocument, SourceType
from app.ingestion.redaction import is_secret_file

ALLOWED_REPO_PREFIXES = ("https://github.com/adarsha89/",)  # allow-list (FR / Step 5 tools)
WHOLE_FILE_MAX_LINES = 40  # smaller files stay one chunk
_TEST_CALLS = frozenset({"test", "it", "test.only", "test.skip", "test.fixme"})
_DESCRIBE_CALLS = frozenset({"test.describe", "describe", "test.describe.serial"})
_TAG = re.compile(r"""['"`]@([a-z0-9][a-z0-9-]*)['"`]""")  # '@cart-add-product'
_TAG_VALUE = re.compile(
    r"""\btag:\s*['"]([a-z0-9][a-z0-9-]*)['"]"""
)  # tag: 'login-locked-out-user'
_TS = Parser(Language(ts_typescript.language_typescript()))


class RepoSource(BaseModel):
    """knowledge/repo/source.json"""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    url: str
    pinned_commit: str = Field(pattern=r"^[0-9a-f]{40}$")  # full SHA: a branch name could move
    include: list[str]
    exclude: list[str]
    access: Access


def _git(*args: str, cwd: Path | None = None) -> str:
    git = shutil.which("git")
    if git is None:
        raise CorpusError("git is not installed")
    # argv list (no shell); url and commit are validated before any call
    result = subprocess.run(  # noqa: S603
        [git, *args], cwd=cwd, check=True, capture_output=True, text=True, timeout=300
    )
    return result.stdout


def ensure_checkout(
    source: RepoSource, dest: Path, *, allowed_prefixes: tuple[str, ...] = ALLOWED_REPO_PREFIXES
) -> Path:
    """Clone once, then check out the pinned commit (detached). Idempotent."""
    if not source.url.startswith(allowed_prefixes):
        raise CorpusError(f"repository not allow-listed: {source.url}")
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "--quiet", "--no-checkout", "--", source.url, str(dest))
    try:
        _git("cat-file", "-e", f"{source.pinned_commit}^{{commit}}", cwd=dest)
    except subprocess.CalledProcessError:
        _git("fetch", "--quiet", "origin", source.pinned_commit, cwd=dest)
    _git("checkout", "--quiet", "--detach", source.pinned_commit, cwd=dest)
    return dest


def list_files(root: Path, source: RepoSource) -> list[str]:
    """Tracked files only (`git ls-files`): never node_modules or untracked local files."""
    files = []
    for path in _git("ls-files", cwd=root).splitlines():
        pure = PurePosixPath(path)
        if not any(pure.full_match(p) for p in source.include):
            continue
        if any(pure.full_match(p) for p in source.exclude) or is_secret_file(path):
            continue
        files.append(path)
    return files


@dataclass(frozen=True)
class CodeUnit:
    title: str
    start: int  # 1-based, inclusive
    end: int
    text: str
    tags: tuple[str, ...]


def _tags(text: str) -> tuple[str, ...]:
    return tuple(sorted(set(_TAG.findall(text)) | set(_TAG_VALUE.findall(text))))


def _call_name(node: Node, src: bytes) -> str:
    fn = node.child_by_field_name("function")
    return src[fn.start_byte : fn.end_byte].decode() if fn else ""


def _first_arg(node: Node, src: bytes) -> str:
    args = node.child_by_field_name("arguments")
    if args is None or not args.named_children:
        return ""
    first = args.named_children[0]
    return src[first.start_byte : first.end_byte].decode().strip("'\"`")


def _unit(node: Node, src: bytes, title: str) -> CodeUnit:
    text = src[node.start_byte : node.end_byte].decode()
    return CodeUnit(title, node.start_point.row + 1, node.end_point.row + 1, text, _tags(text))


def typescript_units(path: str, src: bytes) -> list[CodeUnit]:
    """Spec files: one unit per test(...) call. Other files: one per top-level declaration."""
    tree = _TS.parse(src)
    tests: list[CodeUnit] = []

    def walk(node: Node, describe: str) -> None:
        if node.type == "call_expression":
            name = _call_name(node, src)
            if name in _DESCRIBE_CALLS:
                describe = _first_arg(node, src)
            elif name in _TEST_CALLS:
                title = _first_arg(node, src)
                tests.append(_unit(node, src, f"{describe} > {title}" if describe else title))
                return
        for child in node.children:
            walk(child, describe)

    walk(tree.root_node, "")
    if tests:
        return tests
    lines = src.count(b"\n") + 1
    if lines <= WHOLE_FILE_MAX_LINES:
        return [CodeUnit(path, 1, lines, src.decode(), _tags(src.decode()))]
    return [
        _unit(node, src, f"{path} L{node.start_point.row + 1}")
        for node in tree.root_node.children
        if node.type not in ("import_statement", "comment")
    ]


def _markdown_units(path: str, text: str) -> list[CodeUnit]:
    splitter = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2")], strip_headers=False)
    sections = splitter.split_text(text)
    return [
        CodeUnit(" > ".join(s.metadata.values()) or path, 1, 1, s.page_content, ())
        for s in sections
    ]


def code_documents(root: Path, source: RepoSource) -> list[SourceDocument]:
    commit_date = datetime.fromisoformat(
        _git("show", "-s", "--format=%cI", source.pinned_commit, cwd=root).strip()
    )
    web = source.url.removesuffix(".git")
    documents = []
    for path in list_files(root, source):
        raw = (root / path).read_bytes()
        if path.endswith(".ts"):
            units = typescript_units(path, raw)
        elif path.endswith(".md"):
            units = _markdown_units(path, raw.decode("utf-8", "replace"))
        else:
            text = raw.decode("utf-8", "replace")
            units = [CodeUnit(path, 1, text.count("\n") + 1, text, ())]
        doc_id = f"{SourceType.CODE}:{path}"
        chunks = []
        for unit in units:
            location = f"{path}:L{unit.start}-L{unit.end}"
            header = f"// {source.name}/{location}\n// {unit.title}\n"
            metadata = ChunkMetadata(
                source_type=SourceType.CODE,
                source_id=path,
                doc_id=doc_id,
                title=unit.title,
                modules=[Module.TEST_AUTOMATION],
                location=location,
                updated_at=commit_date,
                access=source.access,
                test_tags=list(unit.tags),
                url=f"{web}/blob/{source.pinned_commit}/{path}#L{unit.start}-L{unit.end}",
            )
            chunks.append(Chunk.build(header + unit.text, metadata))
        if chunks:
            documents.append(SourceDocument(doc_id, SourceType.CODE, tuple(chunks)))
    return documents
