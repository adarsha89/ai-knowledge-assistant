"""OpenAPI read service (FR6 `search_api_spec`): operations with parameters and schemas."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from app.domain.errors import InvalidArgument
from app.domain.permissions import Caller
from app.ingestion.loaders.openapi import HTTP_METHODS, resolve_refs
from app.retrieval.keyword import tokenize

Method = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]


class Operation(BaseModel):
    spec: str
    method: str
    path: str
    operation_id: str
    summary: str
    description: str
    parameters: list[dict[str, Any]]
    request_body: dict[str, Any] | None
    responses: dict[str, Any]
    requirement_ids: list[str]
    jira_keys: list[str]
    depends_on: list[str]
    consumers: list[str]


def load_operations(directory: Path) -> list[Operation]:
    operations = []
    for spec_path in sorted(directory.glob("*.yaml")):
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        for path, item in spec.get("paths", {}).items():
            for method in HTTP_METHODS:
                if method not in item:
                    continue
                op = resolve_refs(item[method], spec)
                operations.append(
                    Operation(
                        spec=spec_path.name,
                        method=method.upper(),
                        path=path,
                        operation_id=op.get("operationId", f"{method}_{path}"),
                        summary=op.get("summary", ""),
                        description=op.get("description", ""),
                        parameters=op.get("parameters", []),
                        request_body=op.get("requestBody"),
                        responses=op.get("responses", {}),
                        requirement_ids=op.get("x-requirement-ids", []),
                        jira_keys=op.get("x-jira", []),
                        depends_on=op.get("x-depends-on", []),
                        consumers=op.get("x-consumers", []),
                    )
                )
    return operations


class ApiSpecService:
    """All specs are `internal`: both roles may read them (FR7 still applies via Caller)."""

    def __init__(self, operations: list[Operation]) -> None:
        self._operations = operations
        self._specs = sorted({o.spec for o in operations})

    def search(
        self,
        query: str,
        caller: Caller,
        *,
        spec: str | None = None,
        method: Method | None = None,
        limit: int = 10,
    ) -> list[Operation]:
        if spec is not None and spec not in self._specs:
            raise InvalidArgument(f"unknown spec {spec!r}; one of {self._specs}")
        terms = set(tokenize(query))
        if not terms:
            raise InvalidArgument("query needs at least one word")
        scored = []
        for op in self._operations:
            if (spec and op.spec != spec) or (method and op.method != method):
                continue
            head = set(tokenize(f"{op.method} {op.path} {op.operation_id} {op.summary}"))
            head |= {t.lower() for t in [*op.requirement_ids, *op.jira_keys]}
            body = set(tokenize(op.description)) - head
            score = 2 * len(terms & head) + len(terms & body)  # name/path beat description
            if score:
                scored.append((score, op))
        scored.sort(key=lambda pair: pair[0], reverse=True)  # stable: file order on ties
        return [op for _, op in scored[:limit]]
