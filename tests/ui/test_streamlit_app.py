"""The real Streamlit script in AppTest (no browser), with the API mocked by respx."""

from collections.abc import Iterator

import pytest
import respx
from streamlit.testing.v1 import AppTest

from app.config import PROJECT_ROOT
from tests.ui.test_api_client import REPLY

SCRIPT = str(PROJECT_ROOT / "ui" / "streamlit_app.py")
API = "http://127.0.0.1:8000"
DRAFT = {
    "title": "Refund status 404",
    "story_key": "KAN-21",
    "requirement_ids": ["REQ-REF-002"],
    "type": "negative",
    "priority": "high",
    "steps": ["Call GET /refunds/x"],
    "expected_result": "404",
}


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=API, assert_all_called=False) as router:
        yield router


def started() -> AppTest:
    app = AppTest.from_file(SCRIPT, default_timeout=30).run()
    app.sidebar.text_input[0].input("qa-token").run()
    return app


def test_asks_for_a_token_first() -> None:
    app = AppTest.from_file(SCRIPT, default_timeout=30).run()
    assert "Enter your demo token" in app.info[0].value and not app.chat_input


def test_answer_with_sources(api: respx.MockRouter) -> None:
    api.post("/chat").respond(json=REPLY)
    app = started()
    app.chat_input[0].set_value("How do refunds work?").run()
    assert app.markdown[-2].value == "Refunds [REQ-REF-002]."
    assert "`REQ-REF-002` Refund status (requirement)" in app.markdown[-1].value


def test_approval_card_approves_once(api: respx.MockRouter) -> None:
    pending = {"approval_id": "appr-1", "expires_at": "2026-12-06T10:00:00Z", "test_cases": [DRAFT]}
    api.post("/chat").respond(json={**REPLY, "pending_approval": pending})
    decide = api.post("/approvals/appr-1").respond(
        json={"approval_id": "appr-1", "status": "used", "issue_keys": ["OFFLINE-1"]}
    )
    app = started()
    app.chat_input[0].set_value("Draft a test for KAN-21").run()
    assert app.subheader[0].value == "Approve test case drafts"
    app.button(key="ok-appr-1").click().run()
    assert decide.call_count == 1
    assert any("Created OFFLINE-1" in m.value for m in app.markdown)
    assert not [b for b in app.button if b.key == "ok-appr-1"]  # no second click possible


def test_api_errors_are_shown(api: respx.MockRouter) -> None:
    api.post("/chat").respond(401)
    app = started()
    app.chat_input[0].set_value("q").run()
    assert "check the token" in app.error[0].value
