"""Stage 2 (High Precision) cross-encoder reranking, confidence guardrail, and grounded LCEL generation."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from functools import lru_cache
from operator import itemgetter
from typing import Any

import torch
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from sentence_transformers import CrossEncoder

from src.retrieval.hybrid_retriever import retrieve_hybrid_candidates

load_dotenv()

logger = logging.getLogger(__name__)

RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_THRESHOLD = 0.35
FALLBACK_RESPONSE = "No verified runbook found for this issue"


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load and cache the CrossEncoder reranker with Sigmoid activation (scores in [0.0, 1.0])."""
    return CrossEncoder(
        RERANKER_MODEL,
        default_activation_function=torch.nn.Sigmoid(),
    )


def _rerank_documents_fn(inputs: dict[str, Any]) -> list[Document]:
    """Score (question, doc.page_content) pairs, attach rerank_score, sort desc, and return top 3."""
    question: str = inputs["question"]
    docs: list[Document] = inputs.get("docs", [])
    if not docs:
        return []

    reranker = get_reranker()
    pairs = [(question, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)

    scored_docs: list[Document] = []
    for doc, score in zip(docs, scores, strict=True):
        doc_copy = Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, "rerank_score": round(float(score), 4)},
        )
        scored_docs.append(doc_copy)

    scored_docs.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)
    return scored_docs[:3]


rerank_documents: Runnable[dict[str, Any], list[Document]] = RunnableLambda(_rerank_documents_fn)


def _format_context(docs: list[Document]) -> str:
    """Format top reranked chunks with explicit [source_file > section_header] tags."""
    formatted_blocks: list[str] = []
    for doc in docs:
        source_file = doc.metadata.get("source_file", "unknown")
        section_header = doc.metadata.get("section_header", "unknown")
        environment = doc.metadata.get("environment", "prod")
        score = doc.metadata.get("rerank_score", 0.0)
        formatted_blocks.append(
            f"Source: [{source_file} > {section_header}] (environment={environment}, rerank_score={score})\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted_blocks)


def _build_generation_prompt() -> ChatPromptTemplate:
    """Create the strict zero-hallucination system + human prompt."""
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an Incident Runbook & Codebase Copilot. Answer ONLY using the provided context. "
                "You MUST cite `[source_file > section_header]` inline next to every CLI command, config flag, "
                "or troubleshooting step. Never mix staging and production commands. "
                'If the context does not contain enough information, respond ONLY with: "No verified runbook found for this issue".',
            ),
            (
                "human",
                "Question: {question}\n\n"
                "Verified Context:\n{context}",
            ),
        ]
    )


def _build_llm() -> ChatGoogleGenerativeAI:
    """Instantiate streaming Gemini 2.5 Flash model."""
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        streaming=True,
    )


def _passes_confidence_guardrail(docs: list[Document], threshold: float) -> bool:
    """Return True only when at least one doc meets or exceeds the rerank threshold."""
    if not docs:
        return False
    return float(docs[0].metadata.get("rerank_score", 0.0)) >= threshold


def build_generation_chain() -> Runnable[dict[str, Any], str]:
    """Assemble the grounded LCEL generation chain with confidence guardrail."""
    prompt = _build_generation_prompt()
    llm_chain = (
        RunnablePassthrough.assign(context=lambda x: _format_context(x["docs"]))
        | prompt
        | _build_llm()
        | StrOutputParser()
    )

    return RunnableBranch(
        (
            lambda x: not _passes_confidence_guardrail(x["docs"], x.get("threshold", DEFAULT_THRESHOLD)),
            RunnableLambda(lambda _: FALLBACK_RESPONSE),
        ),
        llm_chain,
    )


def _retrieve_and_rerank(
    question: str,
    environment: str = "all",
    threshold: float = DEFAULT_THRESHOLD,
) -> list[Document]:
    """Run Stage 1 hybrid retrieval followed by Stage 2 cross-encoder reranking."""
    stage1_pipeline = RunnableParallel(
        question=RunnablePassthrough(),
        docs=RunnableLambda(lambda q: retrieve_hybrid_candidates(q, environment=environment, k=15, max_candidates=20)),
        threshold=RunnableLambda(lambda _: threshold),
    )
    stage1_out = stage1_pipeline.invoke(question)
    return rerank_documents.invoke(stage1_out)


def invoke_rag(
    question: str,
    environment: str = "all",
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Run full 2-stage RAG pipeline and return answer + top 3 reranked docs."""
    top_docs = _retrieve_and_rerank(question=question, environment=environment, threshold=threshold)

    if not _passes_confidence_guardrail(top_docs, threshold):
        return {"answer": FALLBACK_RESPONSE, "docs": top_docs}

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set in the environment or .env file.")

    chain = build_generation_chain()
    answer = chain.invoke(
        {
            "question": question,
            "docs": top_docs,
            "threshold": threshold,
        }
    )
    return {"answer": answer, "docs": top_docs}


def stream_rag(
    question: str,
    environment: str = "all",
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[Iterator[str], list[Document]]:
    """Run retrieval+reranking, then return (token_stream, top_3_reranked_docs)."""
    top_docs = _retrieve_and_rerank(question=question, environment=environment, threshold=threshold)

    if not _passes_confidence_guardrail(top_docs, threshold):
        def _fallback_stream() -> Iterator[str]:
            yield FALLBACK_RESPONSE

        return _fallback_stream(), top_docs

    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set in the environment or .env file.")

    chain = build_generation_chain()
    token_stream = chain.stream(
        {
            "question": question,
            "docs": top_docs,
            "threshold": threshold,
        }
    )
    return token_stream, top_docs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Test 1: Valid prod incident query
    prod_query = "How do I fix ECONNRESET_502 in prod?"
    print(f"\n=== Test 1 (Valid Prod Query) | query={prod_query!r} ===")
    try:
        res1 = invoke_rag(prod_query, environment="prod", threshold=DEFAULT_THRESHOLD)
        print("Top reranked docs:")
        for i, d in enumerate(res1["docs"], start=1):
            print(
                f"  [{i}] score={d.metadata.get('rerank_score')} | "
                f"{d.metadata.get('source_file')} > {d.metadata.get('section_header')} "
                f"(env={d.metadata.get('environment')})"
            )
        print("\nAnswer:\n" + res1["answer"])
    except RuntimeError as exc:
        print(f"LLM skipped: {exc}")

    # Test 2: Unrelated / off-topic query (must short-circuit BEFORE LLM)
    off_topic_query = "How do I bake a chocolate cake?"
    print(f"\n=== Test 2 (Off-Topic Guardrail) | query={off_topic_query!r} ===")
    res2 = invoke_rag(off_topic_query, environment="all", threshold=DEFAULT_THRESHOLD)
    print("Top reranked docs:")
    for i, d in enumerate(res2["docs"], start=1):
        print(
            f"  [{i}] score={d.metadata.get('rerank_score')} | "
            f"{d.metadata.get('source_file')} > {d.metadata.get('section_header')}"
        )
    print("\nAnswer:\n" + res2["answer"])
