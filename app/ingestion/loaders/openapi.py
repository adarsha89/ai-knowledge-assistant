"""OpenAPI 3.1 specs: one chunk per operation, local $refs resolved."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from app.domain.corpus import Access, Module
from app.ingestion.errors import CorpusError
from app.ingestion.metadata import Chunk, ChunkMetadata, SourceDocument, SourceType

HTTP_METHODS = ("get", "put", "post", "delete", "patch", "head", "options", "trace")
_MAX_REF_DEPTH = 20


def resolve_refs(node: Any, root: dict[str, Any], depth: int = 0) -> Any:
    """Inline local `$ref`s (`#/components/...`). External refs are refused."""
    if depth > _MAX_REF_DEPTH:
        raise CorpusError("$ref nesting too deep (cycle?)")
    if isinstance(node, list):
        return [resolve_refs(item, root, depth + 1) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise CorpusError(f"only local $refs are allowed, got {ref!r}")
        target: Any = root
        for part in ref[2:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")  # JSON pointer escaping
            if not isinstance(target, dict) or key not in target:
                raise CorpusError(f"unresolvable $ref {ref!r}")
            target = target[key]
        return resolve_refs(target, root, depth + 1)
    return {key: resolve_refs(value, root, depth + 1) for key, value in node.items()}


def _pointer(path: str, method: str) -> str:
    return f"#/paths/{path.replace('~', '~0').replace('/', '~1')}/{method}"


def openapi_documents(directory: Path) -> list[SourceDocument]:
    documents = []
    for spec_path in sorted(directory.glob("*.yaml")):
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        updated = datetime.fromtimestamp(spec_path.stat().st_mtime, tz=UTC)
        for path, path_item in spec.get("paths", {}).items():
            for method in HTTP_METHODS:
                if method not in path_item:
                    continue
                op = resolve_refs(path_item[method], spec)
                op_id = op.get("operationId") or f"{method}_{path}"
                source_id = f"{spec_path.name}#{op_id}"
                title = f"{method.upper()} {path} ({op_id})"
                text = f"{title}\nAPI: {spec['info']['title']}\n\n" + yaml.safe_dump(
                    op, sort_keys=False, allow_unicode=True, width=100
                )
                linked = [*op.get("x-requirement-ids", []), *op.get("x-jira", [])]
                modules = [Module(t) for t in op.get("tags", []) if t in Module]
                doc_id = f"{SourceType.OPENAPI}:{source_id}"
                metadata = ChunkMetadata(
                    source_type=SourceType.OPENAPI,
                    source_id=source_id,
                    doc_id=doc_id,
                    title=title,
                    modules=modules,
                    location=_pointer(path, method),
                    linked_ids=linked,
                    updated_at=updated,
                    access=Access.INTERNAL,
                    url=f"knowledge/api/{spec_path.name}",
                )
                chunk = Chunk.build(text, metadata)
                documents.append(SourceDocument(doc_id, SourceType.OPENAPI, (chunk,)))
    return documents
