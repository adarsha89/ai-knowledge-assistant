from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion.errors import CorpusError
from app.ingestion.loaders.openapi import openapi_documents, resolve_refs
from app.ingestion.loaders.requirements import requirement_documents
from app.ingestion.loaders.test_cases import manual_case_documents
from app.ingestion.metadata import SourceType


def test_one_chunk_per_requirement_with_heading_path(settings: Settings) -> None:
    docs = requirement_documents(settings.requirements_dir)
    by_id = {c.metadata.source_id: c for d in docs for c in d.chunks}
    assert len(docs) == 7
    assert {k for k in by_id if k.startswith("REQ-")} >= {"REQ-REF-001", "REQ-CHK-002"}
    chunk = by_id["REQ-CHK-002"]
    assert chunk.metadata.location.startswith("Checkout > REQ-CHK-002")
    assert "8%" in chunk.text and "REQ-REF-001" not in chunk.text  # one section only
    assert chunk.metadata.linked_ids == ["REQ-CHK-002", "KAN-16"]


def test_one_document_per_test_case(settings: Settings) -> None:
    docs = manual_case_documents(settings.test_cases_csv)
    assert len(docs) == 36 and all(len(d.chunks) == 1 for d in docs)
    tagged = [d for d in docs if d.chunks[0].metadata.test_tags]
    assert len(tagged) == 6


def test_openapi_one_chunk_per_operation_refs_resolved(settings: Settings) -> None:
    docs = openapi_documents(settings.knowledge_dir / "api")
    assert len(docs) == 14 and all(d.source_type is SourceType.OPENAPI for d in docs)
    status = next(d for d in docs if d.doc_id.endswith("#getPaymentStatus")).chunks[0]
    assert "$ref" not in status.text and "provider_reference" in status.text
    assert "checkout-orders.yaml#placeOrder" in status.text  # x-consumers: impact analysis
    assert status.metadata.location == "#/paths/~1payments~1{paymentId}~1status/get"


def test_external_and_cyclic_refs_are_refused(tmp_path: Path) -> None:
    with pytest.raises(CorpusError, match="local"):
        resolve_refs({"$ref": "https://evil.example.com/x.yaml"}, {})
    cyclic = {"components": {"a": {"$ref": "#/components/a"}}}
    with pytest.raises(CorpusError, match="deep"):
        resolve_refs({"$ref": "#/components/a"}, cyclic)
