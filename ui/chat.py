from contextlib import nullcontext
import os
import uuid
from pathlib import Path

import logfire
import requests
import streamlit as st
from dotenv import load_dotenv

from ui.brand import header
from ui.evidence import command_sources

PROMPTS = [
    ("compare_arrows", "How do HPA and VPA differ?"),
    ("account_tree", "What does parallelism control in a Job?"),
    ("terminal", "How do I check Job status with kubectl?"),
]


@st.cache_resource
def tracing(token, cloud):
    if token:
        try:
            logfire.configure(token=token)
            if cloud:
                logfire.instrument_requests()
        except Exception:
            return False
        return True
    return False


def select(thread=None):
    state = st.session_state
    state.session_id = thread or str(uuid.uuid4())
    state.messages = state.chats.setdefault(state.session_id, [])


def clear():
    state = st.session_state
    del state.chats[state.session_id]
    select()


def message(item):
    user = item["role"] == "user"
    with st.chat_message(item["role"], avatar=":material/person:" if user else ":material/hub:"):
        if item.get("error"):
            st.error(item["content"])
            return
        if user:
            st.text(item["content"])
        else:
            st.markdown(item["content"])
        sources = item.get("sources")
        if sources:
            matches = command_sources(item["content"], sources)
            if matches:
                with st.expander("Exact command matches", icon=":material/link:"):
                    for command, refs in matches.items():
                        st.code(command, language="bash")
                        st.caption("Retrieved passage numbers: " + ", ".join(map(str, refs)))
            with st.expander(f"Retrieved passages ({len(sources)})", icon=":material/menu_book:"):
                for i, passage in enumerate(sources, 1):
                    st.caption(f"PASSAGE {i:02}")
                    st.text(str(passage))
        steps = item.get("steps")
        if steps:
            with st.expander("Agent activity", icon=":material/route:"):
                for step in steps if isinstance(steps, list) else [steps]:
                    st.text(str(step))


def ask(url, prompt, traced, key):
    try:
        with (logfire.span("KubeRAG query") if traced else nullcontext()):
            response = requests.post(url.rstrip("/") + "/query",
                                     json={"q": prompt, "thread_id": st.session_state.session_id},
                                     headers={"Authorization": f"Bearer {key}"} if key else {},
                                     allow_redirects=False, timeout=(5, 180))
        if response.status_code in (401, 403):
            return dict(role="assistant", content="Backend access denied. Check server configuration.", error=True)
        if response.status_code == 429:
            wait = response.headers.get("Retry-After")
            hint = f"Retry in {wait} seconds." if wait else "Please retry later."
            return dict(role="assistant", content="Request limit reached. " + hint, error=True)
        if response.status_code == 422:
            return dict(role="assistant", content="Enter a question of up to 2,000 characters.", error=True)
        data = response.json()
        if not response.ok or data.get("status") == "error" or not data.get("answer"):
            error = data.get("answer") or "No answer returned. Check the backend and try again."
        else:
            return dict(role="assistant", content=data["answer"], sources=data.get("sources"),
                        steps=data.get("thought_process"))
    except requests.Timeout:
        error = "The request timed out. Wait before retrying as it may still be running."
    except (requests.RequestException, ValueError, AttributeError):
        error = "Could not read a response. Check the backend URL and connection."
    return dict(role="assistant", content=error, error=True)


def render(cloud=False, local_api=None):
    st.set_page_config(page_title="KubeRAG | Kubernetes Assistant", page_icon=":material/hub:", layout="centered")
    if not cloud:
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    try:
        config = dict(st.secrets) if cloud else {}
    except FileNotFoundError:
        config = {}
    url = config.get("BACKEND_URL") or os.getenv("BACKEND_URL", "http://localhost:8000")
    key = config.get("KUBERAG_API_KEY") or os.getenv("KUBERAG_API_KEY", "")
    if local_api:
        url, key = local_api
    traced = tracing(config.get("LOGFIRE_TOKEN") or os.getenv("LOGFIRE_TOKEN"), cloud)
    state = st.session_state
    if "chats" not in state:
        state.chats = {}
        select()

    with st.sidebar:
        st.subheader("Conversations")
        st.button("New chat", icon=":material/add:", type="primary", width="stretch",
                  on_click=select, disabled=not state.messages)
        st.caption("THIS SESSION")
        for thread, history in reversed(state.chats.items()):
            if history:
                title = next((m["content"] for m in history
                              if m["role"] == "user" and
                              m["content"].lower().strip(" !?.") not in {"hi", "hey", "hello"}),
                             history[0]["content"])
                st.button(title[:40] + ("..." if len(title) > 40 else ""), key=thread,
                          icon=":material/chat_bubble_outline:", width="stretch",
                          type="secondary" if thread == state.session_id else "tertiary",
                          on_click=select, args=(thread,))
        st.divider()
        st.button("Clear current chat", icon=":material/delete_outline:", on_click=clear,
                  disabled=not state.messages)
        st.caption("History is local to this session. Backend memory may reset after 12 requests, inactivity or a restart.")

    header("Kubernetes assistant", centered=True)
    prompt = None
    if not state.messages:
        st.space("medium")
        st.title("What are you working on?")
        st.write("Ask about Kubernetes, then inspect the documentation behind each answer.")
        with st.container(key="prompts"):
            for col, (icon, question) in zip(st.columns(3), PROMPTS):
                if col.button(question, icon=f":material/{icon}:", width="stretch"):
                    prompt = question
        st.caption("Try a follow-up in the same chat to keep the context.")
    for item in state.messages:
        message(item)
    if state.messages:
        st.space("large")
    prompt = st.chat_input("Ask about Kubernetes...", max_chars=2000) or prompt
    if prompt and prompt.strip():
        state.messages.append(dict(role="user", content=prompt.strip()))
        message(state.messages[-1])
        with st.spinner("Waiting for KubeRAG...", show_time=True):
            state.messages.append(ask(url, prompt.strip(), traced, key))
        st.rerun()
