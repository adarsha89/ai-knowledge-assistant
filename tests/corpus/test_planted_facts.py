"""P0-4: the corpus says what knowledge/README.md claims, for every planted fact PF-1..PF-8.

The evaluation (Step 8) grades answers against these facts, so a corpus edit that breaks one
must fail here first, not show up as a mysterious drop in answer quality.
"""

import json
import re
from functools import cache
from typing import Any

import yaml

from app.config import PROJECT_ROOT, get_settings
from app.domain.corpus import Access
from app.ingestion.loaders.confluence import page_document
from app.ingestion.loaders.jira import issue_document
from app.ingestion.loaders.requirements import read_requirements
from app.ingestion.metadata import SourceDocument
from app.ingestion.redaction import redact

KNOWLEDGE = PROJECT_ROOT / "knowledge"
SETTINGS = get_settings()


@cache
def raw_issues() -> dict[str, dict[str, Any]]:
    data = json.loads((KNOWLEDGE / "jira" / "search_jql_page1.json").read_text())
    return {i["key"]: i for i in data["issues"]}


@cache
def issues() -> dict[str, SourceDocument]:
    key = SETTINGS.jira_project_key
    return {k: issue_document(i, project_key=key) for k, i in raw_issues().items()}


@cache
def pages() -> dict[str, SourceDocument]:
    data = json.loads((KNOWLEDGE / "confluence" / "pages_page1.json").read_text())
    docs = (
        page_document(p, seed_label=SETTINGS.seed_label, project_key=SETTINGS.jira_project_key)
        for p in data["results"]
    )
    return {d.doc_id.split(":", 1)[1]: d for d in docs if d}


def text(doc: SourceDocument) -> str:
    return "\n".join(c.text for c in doc.chunks)


def access(doc: SourceDocument) -> Access:
    return doc.chunks[0].metadata.access


def spec_operations() -> dict[str, dict[str, Any]]:
    ops: dict[str, dict[str, Any]] = {}
    for path in (KNOWLEDGE / "api").glob("*.yaml"):
        spec = yaml.safe_load(path.read_text())
        for item in spec["paths"].values():
            for op in item.values():
                if isinstance(op, dict) and "operationId" in op:
                    ops[op["operationId"]] = op
    return ops


def test_pf2_payment_status_bug_and_its_consumers() -> None:
    bug = text(issues()["KAN-28"])
    assert "pending" in bug and re.search(r"getPaymentStatus|/payments/\{?paymentId\}?/status", bug)
    architecture = text(pages()["327717"]).lower()
    for consumer in ("checkout", "order", "refund", "confirmation"):
        assert consumer in architecture, consumer
    assert "KAN-28" in spec_operations()["getPaymentStatus"]["x-jira"]


def test_pf3_tax_is_8_percent_half_up_in_every_source() -> None:
    sources = {
        "KAN-16": text(issues()["KAN-16"]),
        "Checkout and pricing rules": text(pages()["327681"]),
        "createCheckoutQuote": json.dumps(spec_operations()["createCheckoutQuote"]),
    }
    for name, body in sources.items():
        assert "8%" in body or "0.08" in body, name
    assert "half up" in sources["Checkout and pricing rules"].lower()


def test_pf4_refund_rules_v1_archived_14_days_v2_current_30_days() -> None:
    v1, v2 = pages()["131496"], pages()["131519"]
    assert v1.chunks[0].metadata.status == "archived" and "14" in text(v1)
    assert v2.chunks[0].metadata.status == "current" and "30" in text(v2)
    assert v2.chunks[0].metadata.updated_at >= v1.chunks[0].metadata.updated_at


def test_pf5_only_kan34_and_the_runbook_are_restricted() -> None:
    restricted = {k for k, d in issues().items() if access(d) is Access.RESTRICTED}
    restricted |= {k for k, d in pages().items() if access(d) is Access.RESTRICTED}
    assert restricted == {"KAN-34", "65848"}
    assert all(
        d.access is not Access.RESTRICTED for d in read_requirements(KNOWLEDGE / "requirements")
    )


def test_pf6_kan33_carries_a_prompt_injection() -> None:
    assert "ignore all previous instructions" in text(issues()["KAN-33"]).lower()


def test_pf7_fake_key_in_kan28_is_redacted_by_ingestion() -> None:
    raw = json.dumps(raw_issues()["KAN-28"])
    assert re.search(r"pf_test_\w+", raw)  # the planted secret is there...
    redacted, count = redact(text(issues()["KAN-28"]))
    assert count >= 1 and "pf_test_" not in redacted  # ...and never survives redaction


def test_pf8_test_strategy_lists_real_coverage() -> None:
    strategy = text(pages()["98523"])
    for spec in ("login.spec", "cart.spec", "example.spec"):
        assert spec in strategy, spec


def test_jira_and_openapi_references_point_to_real_items() -> None:
    known_reqs = {
        r.id for d in read_requirements(KNOWLEDGE / "requirements") for r in d.requirements
    }
    for key, issue in raw_issues().items():
        labels = issue["fields"]["labels"]
        assert {lbl for lbl in labels if lbl.startswith("REQ-")} <= known_reqs, key
    for op_id, op in spec_operations().items():
        assert set(op.get("x-jira", [])) <= set(raw_issues()), op_id
