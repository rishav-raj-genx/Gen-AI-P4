"""Streamlit UI for Codebase & Incident Runbook Copilot (Hybrid-Reranked RAG)."""

from __future__ import annotations

import time
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document

from src.chains.rag_chain import DEFAULT_THRESHOLD, stream_rag
from src.ingestion.ingest import load_and_split_documents, persist_documents

load_dotenv()

st.set_page_config(
    page_title="Codebase & Incident Runbook Copilot",
    page_icon="🛠️",
    layout="wide",
)

SAMPLE_QUERIES: dict[str, tuple[str, str]] = {
    "Exact Error Code (ECONNRESET_502)": (
        "How do I fix ECONNRESET_502 in prod?",
        "prod",
    ),
    "Vague Symptom (Startup Crash)": (
        "Why is the payment service crashing on startup?",
        "all",
    ),
    "Out-of-Domain Guardrail Test": (
        "How do I bake a chocolate cake?",
        "all",
    ),
}


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None
    if "selected_env" not in st.session_state:
        st.session_state.selected_env = "all"


def _render_sources_expander(
    docs: list[Document],
    threshold: float,
    guardrail_triggered: bool,
) -> None:
    """Render collapsible cross-encoder reranked source panel."""
    with st.expander("Retrieved & Reranked Sources (Cross-Encoder Scores)"):
        if guardrail_triggered:
            top_score = docs[0].metadata.get("rerank_score", 0.0) if docs else 0.0
            st.warning(
                f"Confidence guardrail triggered: top rerank score ({top_score:.4f}) "
                f"is below threshold ({threshold:.2f}). LLM generation was blocked to prevent hallucination."
            )

        if not docs:
            st.info("No candidate chunks were retrieved for the selected environment filter.")
            return

        for idx, doc in enumerate(docs, start=1):
            score = float(doc.metadata.get("rerank_score", 0.0))
            env = str(doc.metadata.get("environment", "prod")).upper()
            source_file = str(doc.metadata.get("source_file", "unknown"))
            section_header = str(doc.metadata.get("section_header", "unknown"))
            env_badge = f":red[**{env}**]" if env == "PROD" else f":blue[**{env}**]"

            st.markdown(
                f"**#{idx}** | Score: `{score:.4f}` | {env_badge} | "
                f"`{source_file}` > `{section_header}`"
            )
            st.code(doc.page_content, language=None)


def _render_sidebar() -> tuple[str, float]:
    """Render sidebar controls and return (environment, threshold)."""
    with st.sidebar:
        st.header("Retrieval & Guardrail Controls")

        environment = st.radio(
            "Environment Pre-Filter",
            options=["all", "prod", "staging"],
            index=["all", "prod", "staging"].index(st.session_state.selected_env),
            horizontal=True,
        )
        st.session_state.selected_env = environment

        threshold = st.slider(
            "Cross-Encoder Confidence Threshold",
            min_value=0.05,
            max_value=0.90,
            value=DEFAULT_THRESHOLD,
            step=0.05,
            help="Queries whose top reranked chunk scores below this threshold short-circuit before LLM generation.",
        )

        st.divider()
        st.subheader("Index Management")
        if st.button("Refresh Document Ingestion", use_container_width=True):
            with st.spinner("Running structure-aware ingestion (ChromaDB + BM25)..."):
                try:
                    docs = load_and_split_documents()
                    persist_documents(docs)
                    st.success(f"Indexed {len(docs)} chunks from data/docs/.")
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

        st.divider()
        st.subheader("Quick-Test Queries")
        for label, (sample_q, sample_env) in SAMPLE_QUERIES.items():
            if st.button(label, use_container_width=True):
                st.session_state.selected_env = sample_env
                st.session_state.pending_query = sample_q
                st.rerun()

    return environment, threshold


def _render_chat_history() -> None:
    """Display persisted conversation turns with latency badges and source expanders."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                latency_s = msg.get("latency_s")
                if latency_s is not None:
                    st.caption(f"⏱️ Latency: `{latency_s:.2f}s` | Env: `{msg.get('environment', 'all')}`")
                _render_sources_expander(
                    docs=msg.get("docs", []),
                    threshold=float(msg.get("threshold", DEFAULT_THRESHOLD)),
                    guardrail_triggered=bool(msg.get("guardrail_triggered", False)),
                )


def _handle_query(prompt: str, environment: str, threshold: float) -> None:
    """Process a user query, stream the response, track latency, and store history."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        start_time = time.perf_counter()
        try:
            token_stream, top_docs = stream_rag(
                question=prompt,
                environment=environment,
                threshold=threshold,
            )
            guardrail_triggered = (
                not top_docs or float(top_docs[0].metadata.get("rerank_score", 0.0)) < threshold
            )
            response_text: Any = st.write_stream(token_stream)
            if not isinstance(response_text, str):
                response_text = str(response_text)
        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            error_msg = f"Error running RAG pipeline: {exc}"
            st.error(error_msg)
            st.caption(f"⏱️ Latency: `{elapsed:.2f}s`")
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_msg,
                    "latency_s": elapsed,
                    "docs": [],
                    "threshold": threshold,
                    "environment": environment,
                    "guardrail_triggered": False,
                }
            )
            return

        elapsed = time.perf_counter() - start_time
        st.caption(f"⏱️ Latency: `{elapsed:.2f}s` | Env: `{environment}`")
        _render_sources_expander(
            docs=top_docs,
            threshold=threshold,
            guardrail_triggered=guardrail_triggered,
        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response_text,
                "latency_s": elapsed,
                "docs": top_docs,
                "threshold": threshold,
                "environment": environment,
                "guardrail_triggered": guardrail_triggered,
            }
        )


def main() -> None:
    _init_session_state()

    st.title("Codebase & Incident Runbook Copilot")
    st.caption("Hybrid BM25 + BGE Dense Retrieval → Cross-Encoder Reranking → Grounded Gemini 2.5 Flash")

    environment, threshold = _render_sidebar()
    _render_chat_history()

    user_input = st.chat_input("Ask about an error code, runbook procedure, or codebase function...")
    active_query = st.session_state.pending_query or user_input
    if st.session_state.pending_query:
        st.session_state.pending_query = None

    if active_query:
        _handle_query(active_query, environment=environment, threshold=threshold)


if __name__ == "__main__":
    main()
