from pathlib import Path

import pytest

from app.ingestion.errors import CorpusError
from app.ingestion.loaders.requirements import read_requirement_doc
from app.ingestion.loaders.test_cases import COLUMNS, read_test_cases

HEADER = ",".join(COLUMNS)
ROW = "TC-REF-001,Refund ok,REQ-REF-001,refunds,high,,Open;Click,Accepted,,ready,2026-11-20"


def test_steps_and_ids_are_split(tmp_path: Path) -> None:
    csv_file = tmp_path / "t.csv"
    csv_file.write_text(f"{HEADER}\n{ROW}\n", encoding="utf-8")
    [case] = read_test_cases(csv_file)
    assert case.steps == ["Open", "Click"] and case.automation_tag is None


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (f"{HEADER}\n{ROW.replace('REQ-REF-001', 'REF-1')}\n", r"t\.csv:2"),
        (f"{HEADER}\n{ROW},extra\n", "too many cells"),
        (f"{HEADER}\n{ROW}\n{ROW}\n", "duplicate"),
        (f"id,title\n{ROW}\n", "header"),
    ],
)
def test_malformed_csv_names_file_and_row(tmp_path: Path, content: str, message: str) -> None:
    csv_file = tmp_path / "t.csv"
    csv_file.write_text(content, encoding="utf-8")
    with pytest.raises(CorpusError, match=message):
        read_test_cases(csv_file)


def test_heading_without_front_matter_entry_fails(tmp_path: Path) -> None:
    doc = tmp_path / "x.md"
    doc.write_text(
        "---\ntitle: X\nmodule: auth\nversion: '1.0'\nupdated_at: 2026-11-20\n"
        "access: internal\nowner: QA\nrequirements: []\n---\n## REQ-AUTH-009: Orphan\n",
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="REQ-AUTH-009"):
        read_requirement_doc(doc)


def test_yaml_tags_are_not_executed(tmp_path: Path) -> None:
    doc = tmp_path / "x.md"
    doc.write_text("---\n!!python/object/apply:os.system ['echo hi']\n---\n", encoding="utf-8")
    with pytest.raises(CorpusError, match="python/object"):
        read_requirement_doc(doc)
