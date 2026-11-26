"""Stage 1 (High Recall) hybrid retriever with environment pre-filtering and LCEL multi-query expansion."""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
CHUNKS_PKL_PATH = PROJECT_ROOT / "data" / "processed_chunks.pkl"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
VALID_ENVIRONMENTS = {"all", "prod", "staging"}


def _load_chunks(chunks_path: Path = CHUNKS_PKL_PATH) -> list[Document]:
    """Load preprocessed Document chunks from pickle."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Processed chunks file not found at {chunks_path}")
    with chunks_path.open("rb") as f:
        return pickle.load(f)


def get_hybrid_retriever(environment: str = "all", k: int = 15) -> EnsembleRetriever:
    """Build a BM25 + ChromaDB EnsembleRetriever with optional environment pre-filtering."""
    if environment not in VALID_ENVIRONMENTS:
        raise ValueError(f"Invalid environment '{environment}'. Must be one of {VALID_ENVIRONMENTS}.")

    all_docs = _load_chunks()
    if environment in {"prod", "staging"}:
        filtered_docs = [doc for doc in all_docs if doc.metadata.get("environment") == environment]
        search_kwargs: dict[str, object] = {"k": k, "filter": {"environment": environment}}
    else:
        filtered_docs = all_docs
        search_kwargs = {"k": k}

    if not filtered_docs:
        raise ValueError(f"No chunks found for environment='{environment}'.")

    bm25_retriever = BM25Retriever.from_documents(filtered_docs, k=k)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    vector_retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.45, 0.55],
    )


def _parse_query_variations(raw_output: str) -> list[str]:
    """Parse 3 clean search query lines from LLM output."""
    variations: list[str] = []
    for line in raw_output.splitlines():
        cleaned = line.strip().lstrip("0123456789.-)* ").strip()
        if cleaned:
            variations.append(cleaned)
    return variations[:3]


def build_query_expansion_chain() -> Runnable[dict[str, str], list[str]]:
    """Create an LCEL chain that expands an engineer's query into 3 technical search variations."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a senior SRE/Platform search query expander. Given an engineering or incident query, "
                "generate exactly 3 distinct technical search query variations on separate lines. "
                "Expand vague symptoms into probable root causes (e.g. OOMKilled, connection leak, GC thrashing), "
                "exact error codes (e.g. ECONNRESET_502), and relevant CLI flags or Kubernetes commands. "
                "Output ONLY the 3 search queries, one per line, without numbering or commentary.",
            ),
            ("human", "Original query: {query}"),
        ]
    )
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    return prompt | llm | StrOutputParser() | RunnableLambda(_parse_query_variations)


def expand_query(query: str) -> list[str]:
    """Return [original_query, ...up to 3 LLM-generated variations], falling back gracefully if no API key."""
    if not os.getenv("GOOGLE_API_KEY"):
        logger.warning("GOOGLE_API_KEY not set; skipping LLM multi-query expansion and using original query only.")
        return [query]

    try:
        chain = build_query_expansion_chain()
        variations = chain.invoke({"query": query})
        queries = [query]
        for v in variations:
            if v not in queries:
                queries.append(v)
        return queries
    except Exception as exc:
        logger.warning("Multi-query expansion failed (%s); falling back to original query.", exc)
        return [query]


def retrieve_hybrid_candidates(
    query: str,
    environment: str = "all",
    k: int = 15,
    max_candidates: int = 20,
) -> list[Document]:
    """Run multi-query hybrid retrieval and return deduplicated top 15-20 candidate Documents."""
    retriever = get_hybrid_retriever(environment=environment, k=k)
    queries = expand_query(query)

    seen_keys: set[tuple[str, str, str]] = set()
    candidates: list[Document] = []

    for q in queries:
        docs = retriever.invoke(q)
        for doc in docs:
            dedup_key = (
                str(doc.metadata.get("source_file", "")),
                str(doc.metadata.get("section_header", "")),
                doc.page_content,
            )
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                candidates.append(doc)
                if len(candidates) >= max_candidates:
                    return candidates

    return candidates


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    test_queries = [
        ("Exact Error Code", "ECONNRESET_502"),
        ("Vague Symptom", "payment service crashing on startup"),
    ]

    for label, q in test_queries:
        print(f"\n=== Test ({label}) | env='prod' | query={q!r} ===")
        results = retrieve_hybrid_candidates(query=q, environment="prod", k=15, max_candidates=20)
        print(f"Returned {len(results)} deduplicated candidates:")
        for idx, doc in enumerate(results[:5], start=1):
            print(
                f"  [{idx}] source={doc.metadata.get('source_file')} | "
                f"section={doc.metadata.get('section_header')} | "
                f"env={doc.metadata.get('environment')}"
            )
