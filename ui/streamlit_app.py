"""Streamlit chat: citations, a filter panel and an approval card (FR8).

`uv run streamlit run ui/streamlit_app.py` with the API running. The token is the demo token
of APP_DEMO_USERS; the role it carries decides what the answers may contain.
"""

import os
import uuid

import streamlit as st

from ui.api_client import ApiClient, ApiError, ChatReply, citation_markdown

API_URL = os.environ.get("APP_API_URL", "http://127.0.0.1:8000")
SOURCE_TYPES = ["requirement", "jira", "confluence", "openapi", "code", "test_case"]
MODULES = [
    "auth",
    "catalog",
    "cart",
    "checkout",
    "orders",
    "payments",
    "refunds",
    "test-automation",
]

st.set_page_config(page_title="ShopFlow Knowledge Assistant", page_icon="📚")
state = st.session_state
state.setdefault("session_id", uuid.uuid4().hex[:16])
state.setdefault("turns", [])  # [(question, ChatReply)]
state.setdefault("decisions", {})  # approval_id -> text shown instead of the buttons

with st.sidebar:
    st.header("Settings")
    token = st.text_input("Demo token", type="password", help="From APP_DEMO_USERS")
    st.header("Filters")
    source_types = st.multiselect("Source types", SOURCE_TYPES)
    modules = st.multiselect("Modules", MODULES)
    if st.button("New conversation"):
        state.session_id, state.turns, state.decisions = uuid.uuid4().hex[:16], [], {}

st.title("ShopFlow Knowledge Assistant")
if not token:
    st.info("Enter your demo token in the sidebar to start.")
    st.stop()
client = ApiClient(API_URL, token)


def decide(approval_id: str, decision: str) -> None:
    try:
        result = client.decide(approval_id, "approve" if decision == "approve" else "reject")
    except ApiError as error:
        state.decisions[approval_id] = f"⚠️ {error.message}"
        return
    if result.issue_keys:
        state.decisions[approval_id] = f"✅ Created {', '.join(result.issue_keys)}"
    else:
        state.decisions[approval_id] = f"Closed: {result.status}"


def show_reply(reply: ChatReply) -> None:
    st.markdown(reply.answer)
    if reply.citations:
        with st.expander(f"Sources ({len(reply.citations)})", expanded=True):
            for c in reply.citations:
                st.markdown(f"- {citation_markdown(c)}")
    if reply.unsupported_citations:
        st.warning(f"Cited without evidence: {', '.join(reply.unsupported_citations)}")
    pending = reply.pending_approval
    if pending is None:
        return
    with st.container(border=True):
        st.subheader("Approve test case drafts")
        st.caption(f"Nothing is written until you approve. Expires {pending.expires_at:%H:%M} UTC.")
        st.dataframe(
            [
                {
                    "title": d.title,
                    "story": d.story_key,
                    "requirements": ", ".join(d.requirement_ids),
                    "type": d.type,
                    "priority": d.priority,
                    "steps": " → ".join(d.steps),
                    "expected": d.expected_result,
                }
                for d in pending.test_cases
            ],
            hide_index=True,
        )
        done = state.decisions.get(pending.approval_id)
        if done:
            st.write(done)
            return
        approve, reject = st.columns(2)
        approve.button(
            "Approve and create",
            key=f"ok-{pending.approval_id}",
            type="primary",
            on_click=decide,
            args=(pending.approval_id, "approve"),
        )
        reject.button(
            "Reject",
            key=f"no-{pending.approval_id}",
            on_click=decide,
            args=(pending.approval_id, "reject"),
        )


for question, reply in state.turns:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        show_reply(reply)

if question := st.chat_input("Ask about ShopFlow requirements, APIs, tickets or tests"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching the knowledge base…"):
        try:
            reply = client.chat(state.session_id, question, source_types, modules)
        except ApiError as error:
            st.error(error.message)
        else:
            state.turns.append((question, reply))
            show_reply(reply)
