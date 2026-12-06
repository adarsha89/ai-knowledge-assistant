"""FR2 metadata schema, chunks and source documents (the unit of incremental update)."""

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.domain.corpus import Access, Module

ChromaValue = str | int | float | bool | list[str]


class SourceType(StrEnum):
    REQUIREMENT = "requirement"
    JIRA = "jira"
    CONFLUENCE = "confluence"
    OPENAPI = "openapi"
    CODE = "code"
    TEST_CASE = "test_case"


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_type: SourceType
    source_id: str = Field(
        min_length=1
    )  # REQ-PAY-001, KAN-28, payments-refunds.yaml#getPaymentStatus
    doc_id: str = Field(min_length=3)  # "<source_type>:<document id>": replaced/removed as a unit
    title: str
    modules: list[Module] = []  # several allowed: KAN-17 is checkout + orders + payments
    location: str  # heading path, "L11-L26", JSON pointer
    linked_ids: list[str] = []  # REQ-… and KAN-… referenced by the chunk
    updated_at: AwareDatetime  # timezone required: no naive datetimes in the index
    access: Access
    status: str | None = None  # Jira status, Confluence current/archived, test case status
    url: str | None = None
    test_tags: list[str] = []  # Playwright tags (code, Jira, test cases)
    content_hash: str = ""

    def to_chroma(self) -> dict[str, ChromaValue]:
        """Chroma metadata: scalars or non-empty same-type lists; no None, no datetime."""
        out: dict[str, ChromaValue] = {}
        for key, value in self.model_dump(mode="json").items():
            if value is None or value == []:
                continue  # Chroma rejects None and empty lists
            out[key] = value
        out["updated_ts"] = int(self.updated_at.timestamp())  # numeric: range filters in Step 4
        return out


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)
    metadata: ChunkMetadata

    @classmethod
    def build(cls, text: str, metadata: ChunkMetadata) -> Self:
        digest = hashlib.sha256(text.encode()).hexdigest()
        return cls(text=text, metadata=metadata.model_copy(update={"content_hash": digest}))


@dataclass(frozen=True)
class SourceDocument:
    doc_id: str
    source_type: SourceType
    chunks: tuple[Chunk, ...]

    @property
    def doc_hash(self) -> str:
        """Changes when any chunk's text or filterable metadata changes.

        `updated_at` is left out: touching a file or re-saving a page without changes
        must not re-embed it. `access` and `status` are in: a label change must re-index.
        """
        payload = [
            [c.text, c.metadata.model_dump(mode="json", exclude={"updated_at"})]
            for c in self.chunks
        ]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
