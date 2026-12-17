import os
import sys
from pathlib import Path

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _sync_streamlit_secrets() -> None:
    """Populate environment variables from Streamlit Secrets when deployed."""
    secret_keys = (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "LANGSMITH_TRACING",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGSMITH_ENDPOINT",
    )
    try:
        for key in secret_keys:
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


_sync_streamlit_secrets()

from langchain_docs_rag.agent import ask_question, create_rag_agent  
from langchain_docs_rag.config import COLLECTION_NAME, load_environment  
from langchain_docs_rag.indexer import get_vector_store  

load_environment()

SAMPLE_QUESTIONS = [
    "How do I stream intermediate tool results from a subagent?",
    "How do Deep Agents use filesystem backends?",
    "How do I add custom tools to a LangChain agent?",
]

st.set_page_config(
    page_title="LangChain Docs RAG Assistant",
    page_icon="📚",
    layout="centered",
)


@st.cache_resource
def load_resources():
    """Initialize and cache the Chroma vector store and LangChain agent."""
    store = get_vector_store()
    chunk_count = len(store.get(include=[])["ids"])
    rag_agent = create_rag_agent()
    return rag_agent, chunk_count


def _render_retrieval_details(details: dict) -> None:
    """Render tool queries and retrieved documentation sources under an answer."""
    queries = details.get("search_queries") or []
    sources = details.get("sources") or []
    contexts = details.get("retrieved_contexts") or []

    if not (queries or sources or contexts):
        return

    with st.expander("Retrieval details & sources"):
        if queries:
            st.markdown("**Search queries used:**")
            for query in queries:
                st.code(query, language=None)
        if sources:
            st.markdown("**Cited documentation pages:**")
            for url in sources:
                st.markdown(f"- [{url}]({url})")
        if contexts:
            st.markdown("**Retrieved chunks passed to the model:**")
            for idx, ctx in enumerate(contexts, start=1):
                st.text_area(
                    f"Tool output {idx}",
                    value=ctx,
                    height=180,
                    disabled=True,
                    key=f"ctx_{id(details)}_{idx}",
                )


st.title("LangChain Docs RAG Assistant")
st.caption(
    "Ask questions grounded in indexed LangChain, LangGraph, and Deep Agents documentation. "
    "Built with LangChain `create_agent`, ChromaDB, Gemini, and LangSmith."
)

try:
    rag_agent, chunk_count = load_resources()
except Exception as exc:
    st.error(f"Startup error: {exc}")
    st.info(
        "Locally: add GOOGLE_API_KEY to `.env`. "
        "On Streamlit Cloud: add GOOGLE_API_KEY in App Settings -> Secrets."
    )
    st.stop()

with st.sidebar:
    st.header("System Status")
    st.metric(f"Indexed chunks ({COLLECTION_NAME})", chunk_count)

    tracing_on = (
        os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        and bool(os.getenv("LANGSMITH_API_KEY"))
    )
    st.write(f"**LangSmith tracing:** {'Enabled' if tracing_on else 'Off'}")
    if os.getenv("LANGSMITH_PROJECT"):
        st.write(f"**Project:** `{os.getenv('LANGSMITH_PROJECT')}`")

    st.divider()
    st.subheader("Try a sample question")
    selected_sample = None
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample, key=f"sample_{idx}", use_container_width=True):
            selected_sample = sample

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if chunk_count == 0:
    st.warning(
        "No chunks found in ChromaDB (`chroma_db/`). "
        "Run `uv run python -m langchain_docs_rag.indexer` locally first."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("details"):
            _render_retrieval_details(msg["details"])

prompt = st.chat_input("Ask a question about LangChain, LangGraph, or Deep Agents...")
active_prompt = selected_sample or prompt

if active_prompt:
    history_snapshot = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documentation and generating answer..."):
            try:
                response = ask_question(
                    rag_agent,
                    active_prompt,
                    chat_history=history_snapshot,
                )
            except Exception as exc:
                st.error(
                    "Could not generate an answer right now (API quota or temporary server error). "
                    f"Details: {exc}"
                )
                st.stop()

        answer = response["answer"] or "No answer returned."
        st.markdown(answer)
        _render_retrieval_details(response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "details": response,
        }
    )
