"""Search filters (FR3) and the role's access rule (FR7), as a Chroma `where` and a predicate.

Both forms come from the same `SearchFilters`, so the vector arm (Chroma filters) and the
keyword arm (BM25 mask) can never disagree about what a role may see.
"""

from collections.abc import Mapping
from typing import Any, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, model_validator

from app.domain.corpus import Module
from app.domain.permissions import Role, can_see, visible_access
from app.ingestion.metadata import SourceType

Where = dict[str, Any]


class SearchFilters(BaseModel):
    """Optional narrowing chosen by the user or the agent. Access is never optional."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_types: frozenset[SourceType] = frozenset()
    modules: frozenset[Module] = frozenset()
    updated_after: AwareDatetime | None = None
    updated_before: AwareDatetime | None = None

    @model_validator(mode="after")
    def _range_in_order(self) -> Self:
        if self.updated_after and self.updated_before and self.updated_after > self.updated_before:
            raise ValueError("updated_after must not be later than updated_before")
        return self


def to_where(filters: SearchFilters, role: Role) -> Where:
    """Chroma `where`: the access clause first, then each optional filter (all ANDed)."""
    clauses: list[Where] = [{"access": {"$in": sorted(visible_access(role))}}]
    if filters.source_types:
        clauses.append({"source_type": {"$in": sorted(filters.source_types)}})
    if filters.modules:  # `modules` is a list in metadata: $contains matches one element
        any_module = [{"modules": {"$contains": m.value}} for m in sorted(filters.modules)]
        clauses.append(any_module[0] if len(any_module) == 1 else {"$or": any_module})
    if filters.updated_after:
        clauses.append({"updated_ts": {"$gte": int(filters.updated_after.timestamp())}})
    if filters.updated_before:
        clauses.append({"updated_ts": {"$lte": int(filters.updated_before.timestamp())}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}  # $and needs 2+ clauses


def matches(metadata: Mapping[str, Any], filters: SearchFilters, role: Role) -> bool:
    """The same rule as `to_where`, in Python, for chunks that don't come through Chroma."""
    if not can_see(role, metadata.get("access")):
        return False
    if filters.source_types and metadata.get("source_type") not in filters.source_types:
        return False
    if filters.modules and not filters.modules.intersection(metadata.get("modules") or []):
        return False
    ts = metadata.get("updated_ts")
    if filters.updated_after and not (
        isinstance(ts, int) and ts >= int(filters.updated_after.timestamp())
    ):
        return False
    return not (
        filters.updated_before
        and not (isinstance(ts, int) and ts <= int(filters.updated_before.timestamp()))
    )
