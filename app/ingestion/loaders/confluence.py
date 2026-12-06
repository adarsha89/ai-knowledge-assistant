"""Confluence storage-format pages → Markdown → one chunk per heading section."""

import re
from datetime import datetime
from html.parser import HTMLParser

from langchain_text_splitters import MarkdownHeaderTextSplitter

from app.clients.atlassian import Json
from app.domain.corpus import Access, Module
from app.ingestion.loaders.jira import reference_pattern
from app.ingestion.metadata import Chunk, ChunkMetadata, SourceDocument, SourceType

_HEADINGS = [("#", "h1"), ("##", "h2"), ("###", "h3")]
_SKIP_TEXT_IN = frozenset({"ac:parameter", "ac:task-id"})  # macro config, not content


class _StorageToMarkdown(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TEXT_IN:
            self._skip += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in ("p", "div", "table", "ul", "ol"):
            self.out.append("\n\n")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "tr":
            self.out.append("\n|")
        elif tag in ("td", "th"):
            self.out.append(" ")
        elif tag == "br":
            self.out.append("\n")
        elif tag == "code":
            self.out.append("`")
        elif tag == "ac:structured-macro":
            name = dict(attrs).get("ac:name") or "macro"
            self.out.append(f"\n\n> **{name.capitalize()}:** ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TEXT_IN:
            self._skip -= 1
        elif re.fullmatch(r"h[1-6]", tag) or tag in ("p", "table", "ul", "ol"):
            self.out.append("\n\n")
        elif tag in ("td", "th"):
            self.out.append(" |")
        elif tag == "code":
            self.out.append("`")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.out.append(data)

    def unknown_decl(self, data: str) -> None:  # <![CDATA[...]]> in code macros
        if data.startswith("CDATA[") and not self._skip:
            self.out.append(data[len("CDATA[") :])


def storage_to_markdown(html: str) -> str:
    parser = _StorageToMarkdown()
    parser.feed(html)
    parser.close()
    text = re.sub(r"[ \t]+\n", "\n", "".join(parser.out))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _access(labels: list[str]) -> Access:
    for access in (Access.RESTRICTED, Access.INTERNAL, Access.PUBLIC):  # strictest label wins
        if f"access-{access}" in labels:
            return access
    return Access.RESTRICTED  # no access label: deny by default


def page_document(
    page: Json, *, seed_label: str, project_key: str, base_url: str = ""
) -> SourceDocument | None:
    labels = [label["name"] for label in page.get("labels", {}).get("results", [])]
    if seed_label not in labels:
        return None  # space home page, empty parent pages, anything not in the corpus
    title = page["title"]
    doc_id = f"{SourceType.CONFLUENCE}:{page['id']}"
    markdown = f"# {title}\n\n" + storage_to_markdown(page["body"]["storage"]["value"])
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADINGS, strip_headers=False)
    base = ChunkMetadata(
        source_type=SourceType.CONFLUENCE,
        source_id=page["id"],
        doc_id=doc_id,
        title=title,
        modules=[Module(label) for label in labels if label in Module],
        location=title,
        updated_at=datetime.fromisoformat(page["version"]["createdAt"]),
        access=_access(labels),
        status="archived" if "status-archived" in labels else "current",
        url=f"{base_url}{page.get('_links', {}).get('webui', '')}" or None,
    )
    refs = reference_pattern(project_key)
    chunks = []
    for section in splitter.split_text(markdown):
        path = " > ".join(section.metadata[k] for _, k in _HEADINGS if k in section.metadata)
        text = section.page_content.strip()
        if not text.startswith(f"# {title}"):  # every chunk names its page
            text = f"# {title}\n\n{text}"
        if text.count("\n") < 1 and len(text) < 40:
            continue  # a heading with no body
        meta = base.model_copy(
            update={
                "location": path or title,
                "linked_ids": sorted(set(refs.findall(text))),
            }
        )
        chunks.append(Chunk.build(text, meta))
    return SourceDocument(doc_id, SourceType.CONFLUENCE, tuple(chunks))
