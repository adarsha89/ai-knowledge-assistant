from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.domain.corpus import Access
from app.ingestion.metadata import Chunk, ChunkMetadata, SourceDocument, SourceType

NOW = datetime(2026, 12, 5, tzinfo=UTC)


def meta(**overrides: object) -> ChunkMetadata:
    fields: dict[str, object] = {
        "source_type": SourceType.JIRA,
        "source_id": "KAN-1",
        "doc_id": "jira:KAN-1",
        "title": "t",
        "location": "KAN-1",
        "updated_at": NOW,
        "access": Access.INTERNAL,
    }
    return ChunkMetadata.model_validate(fields | overrides)


def test_to_chroma_drops_none_and_empty_lists_and_adds_timestamp() -> None:
    out = meta().to_chroma()
    assert "url" not in out and "linked_ids" not in out
    assert out["updated_ts"] == int(NOW.timestamp())
    assert out["access"] == "internal"


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(ValidationError):
        meta(updated_at=datetime(2026, 12, 5))  # noqa: DTZ001


def test_doc_hash_ignores_updated_at_but_not_access() -> None:
    def doc(m: ChunkMetadata) -> SourceDocument:
        return SourceDocument("jira:KAN-1", SourceType.JIRA, (Chunk.build("text", m),))

    base = doc(meta()).doc_hash
    assert doc(meta(updated_at=datetime(2027, 1, 1, tzinfo=UTC))).doc_hash == base
    assert doc(meta(access=Access.RESTRICTED)).doc_hash != base
