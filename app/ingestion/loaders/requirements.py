"""Read `knowledge/requirements/*.md` into validated `RequirementDoc`s (Documents: Step 3)."""

import re
from collections import Counter
from datetime import UTC, datetime, time
from pathlib import Path

import yaml
from pydantic import ValidationError

from app.domain.corpus import RequirementDoc
from app.ingestion.errors import CorpusError
from app.ingestion.metadata import Chunk, ChunkMetadata, SourceDocument, SourceType

_FRONT_MATTER = re.compile(r"\A---\n(?P<meta>.*?)\n---\n(?P<body>.*)\Z", re.DOTALL)
_REQ_HEADING = re.compile(r"^## (?P<id>REQ-[A-Z]{3,4}-\d{3}): (?P<title>.+)$", re.MULTILINE)


def read_requirement_doc(path: Path) -> RequirementDoc:
    text = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(text)
    if match is None:
        raise CorpusError(f"{path.name}: missing '---' YAML front matter")
    try:
        meta = yaml.safe_load(match["meta"])  # safe_load: plain data only, never Python objects
    except yaml.YAMLError as exc:
        raise CorpusError(f"{path.name}: invalid YAML front matter: {exc}") from exc
    if not isinstance(meta, dict):
        raise CorpusError(f"{path.name}: front matter must be a mapping")

    body = match["body"]
    found = list(_REQ_HEADING.finditer(body))
    headings = [(m["id"], m["title"]) for m in found]
    # Section = from its heading to the next "## REQ-…" heading (or the end of the file).
    ends = [m.start() for m in found[1:]] + [len(body)]
    sections = {m["id"]: body[m.start() : end].strip() for m, end in zip(found, ends, strict=True)}
    intro = body[: found[0].start()].strip() if found else body.strip()
    duplicates = [rid for rid, n in Counter(rid for rid, _ in headings).items() if n > 1]
    if duplicates:
        raise CorpusError(f"{path.name}: duplicate headings {duplicates}")
    titles = dict(headings)

    declared = meta.get("requirements") or []
    declared_ids = {r.get("id") for r in declared if isinstance(r, dict)}
    if declared_ids != titles.keys():
        raise CorpusError(
            f"{path.name}: front matter IDs {sorted(map(str, declared_ids))} "
            f"!= '## REQ-…' headings {sorted(titles)}"
        )
    meta["requirements"] = [
        {**r, "title": titles[r["id"]], "body": sections[r["id"]]} for r in declared
    ]
    meta["intro"] = intro

    try:
        return RequirementDoc.model_validate({**meta, "doc_id": path.stem})
    except ValidationError as exc:
        raise CorpusError(f"{path.name}: {exc}") from exc


def requirement_documents(directory: Path) -> list[SourceDocument]:
    """One SourceDocument per file; one chunk per requirement (+ the intro, if any)."""
    documents = []
    for path in sorted(directory.glob("*.md")):
        doc = read_requirement_doc(path)
        base = ChunkMetadata(
            source_type=SourceType.REQUIREMENT,
            source_id=path.name,
            doc_id=f"{SourceType.REQUIREMENT}:{path.name}",
            title=doc.title,
            modules=[doc.module],
            location=doc.title,
            updated_at=datetime.combine(doc.updated_at, time(), tzinfo=UTC),
            access=doc.access,
            status=f"v{doc.version}",
            url=f"knowledge/requirements/{path.name}",
        )
        chunks = [Chunk.build(doc.intro, base)] if len(doc.intro) > 40 else []
        for req in doc.requirements:
            meta = base.model_copy(
                update={
                    "source_id": req.id,
                    "title": req.title,
                    "location": f"{doc.title} > {req.id}: {req.title}",
                    "linked_ids": [req.id, *req.jira],
                }
            )
            # Keep the document title in the embedded text: "Refunds" helps retrieval.
            chunks.append(Chunk.build(f"# {doc.title}\n\n{req.body}", meta))
        documents.append(SourceDocument(base.doc_id, SourceType.REQUIREMENT, tuple(chunks)))
    return documents


def read_requirements(directory: Path) -> list[RequirementDoc]:
    docs = [read_requirement_doc(p) for p in sorted(directory.glob("*.md"))]
    ids = Counter(r.id for doc in docs for r in doc.requirements)
    duplicates = sorted(rid for rid, n in ids.items() if n > 1)
    if duplicates:
        raise CorpusError(f"requirement IDs defined in more than one document: {duplicates}")
    return docs
