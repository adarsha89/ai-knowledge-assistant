"""Read `knowledge/tests/test_cases.csv` into validated `ManualTestCase`s."""

import csv
from collections import Counter
from datetime import UTC, datetime, time
from pathlib import Path

from pydantic import ValidationError

from app.domain.corpus import Access, ManualTestCase
from app.ingestion.errors import CorpusError
from app.ingestion.metadata import Chunk, ChunkMetadata, SourceDocument, SourceType

COLUMNS = list(ManualTestCase.model_fields)  # the header must match the model, in order


def read_test_cases(path: Path) -> list[ManualTestCase]:
    cases: list[ManualTestCase] = []
    with path.open(encoding="utf-8", newline="") as handle:  # newline="": csv handles line ends
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise CorpusError(f"{path.name}: header {reader.fieldnames} != {COLUMNS}")
        for row in reader:
            if None in row:  # more cells than columns: DictReader puts the extras under None
                raise CorpusError(f"{path.name}:{reader.line_num}: too many cells")
            try:
                cases.append(ManualTestCase.model_validate(row))
            except ValidationError as exc:
                raise CorpusError(f"{path.name}:{reader.line_num}: {exc}") from exc

    duplicates = sorted(cid for cid, n in Counter(c.id for c in cases).items() if n > 1)
    if duplicates:
        raise CorpusError(f"{path.name}: duplicate test case IDs {duplicates}")
    return cases


def manual_case_documents(path: Path) -> list[SourceDocument]:
    """One document and one chunk per test case: editing one row re-indexes only that row."""
    documents = []
    for case in read_test_cases(path):
        steps = "\n".join(f"{n}. {step}" for n, step in enumerate(case.steps, start=1))
        text = (
            f"Test case {case.id}: {case.title}\n"
            f"Requirements: {', '.join(case.requirement_ids)}\n"
            f"Priority: {case.priority}. Status: {case.status}.\n"
            f"Preconditions: {case.preconditions or 'none'}\n"
            f"Steps:\n{steps}\n"
            f"Expected result: {case.expected_result}\n"
            f"Automated by: {case.automation_tag or 'not automated'}"
        )
        doc_id = f"{SourceType.TEST_CASE}:{case.id}"
        metadata = ChunkMetadata(
            source_type=SourceType.TEST_CASE,
            source_id=case.id,
            doc_id=doc_id,
            title=case.title,
            modules=[case.module],
            location=f"{path.name}#{case.id}",
            linked_ids=case.requirement_ids,
            updated_at=datetime.combine(case.updated_at, time(), tzinfo=UTC),
            access=Access.INTERNAL,
            status=case.status,
            test_tags=[case.automation_tag] if case.automation_tag else [],
            url=f"knowledge/tests/{path.name}",
        )
        documents.append(
            SourceDocument(doc_id, SourceType.TEST_CASE, (Chunk.build(text, metadata),))
        )
    return documents
