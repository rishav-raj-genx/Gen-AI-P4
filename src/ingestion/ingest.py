"""Structure-aware document ingestion pipeline for Codebase & Incident Runbook Copilot."""

from __future__ import annotations

import pickle
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
CHUNKS_PKL_PATH = PROJECT_ROOT / "data" / "processed_chunks.pkl"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CODE_SIGNATURE_PATTERN = re.compile(
    r"^\s*(?:async\s+)?(?:def|class|function)\s+[A-Za-z_][A-Za-z0-9_]*\s*\(?[^\n{]*",
    re.MULTILINE,
)


def _get_file_last_updated(file_path: Path) -> str:
    """Return ISO-8601 date string derived from file modification time."""
    mtime = file_path.stat().st_mtime
    return datetime.fromtimestamp(mtime, tz=timezone.utc).date().isoformat()


def _infer_environment(text_hint: str, filename: str) -> str:
    """Infer 'staging' or 'prod' from section header/filename, defaulting to 'prod'."""
    combined = f"{filename} {text_hint}".lower()
    if "staging" in combined:
        return "staging"
    return "prod"


def _extract_code_signature(chunk_text: str) -> str:
    """Extract the first Python/JS function or class signature, or fall back to 'Code Block'."""
    match = CODE_SIGNATURE_PATTERN.search(chunk_text)
    if match:
        return match.group(0).strip().rstrip(":").rstrip("{").strip()
    return "Code Block"


def _split_markdown(file_path: Path) -> list[Document]:
    """Split a Markdown file by headers (#, ##, ###) preserving CLI blocks."""
    content = file_path.read_text(encoding="utf-8")
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
        strip_headers=False,
    )
    raw_docs = splitter.split_text(content)
    last_updated = _get_file_last_updated(file_path)

    docs: list[Document] = []
    for doc in raw_docs:
        headers = [doc.metadata.get(k, "") for k in ("h1", "h2", "h3") if doc.metadata.get(k)]
        section_header = headers[-1] if headers else file_path.stem
        header_context = " / ".join(headers)
        environment = _infer_environment(header_context, file_path.name)

        docs.append(
            Document(
                page_content=doc.page_content,
                metadata={
                    "source_file": file_path.name,
                    "section_header": section_header,
                    "environment": environment,
                    "last_updated": last_updated,
                    "file_type": file_path.suffix.lower(),
                },
            )
        )
    return docs


def _split_code(file_path: Path, language: Language) -> list[Document]:
    """Split a Python or JS source file by syntax/functions."""
    content = file_path.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=language,
        chunk_size=800,
        chunk_overlap=100,
    )
    chunks = splitter.split_text(content)
    last_updated = _get_file_last_updated(file_path)

    docs: list[Document] = []
    for chunk in chunks:
        section_header = _extract_code_signature(chunk)
        environment = _infer_environment(section_header, file_path.name)
        docs.append(
            Document(
                page_content=chunk,
                metadata={
                    "source_file": file_path.name,
                    "section_header": section_header,
                    "environment": environment,
                    "last_updated": last_updated,
                    "file_type": file_path.suffix.lower(),
                },
            )
        )
    return docs


def _split_pdf(file_path: Path) -> list[Document]:
    """Load a PDF using PyMuPDFLoader and split with RecursiveCharacterTextSplitter."""
    loader = PyMuPDFLoader(str(file_path))
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    split_docs = splitter.split_documents(pages)
    last_updated = _get_file_last_updated(file_path)

    docs: list[Document] = []
    for doc in split_docs:
        page_num = int(doc.metadata.get("page", 0)) + 1
        section_header = f"Page {page_num}"
        environment = _infer_environment(section_header, file_path.name)
        docs.append(
            Document(
                page_content=doc.page_content,
                metadata={
                    "source_file": file_path.name,
                    "section_header": section_header,
                    "environment": environment,
                    "last_updated": last_updated,
                    "file_type": file_path.suffix.lower(),
                },
            )
        )
    return docs


def load_and_split_documents(docs_dir: Path = DOCS_DIR) -> list[Document]:
    """Parse and split all supported documents (.md, .py, .js, .pdf) in docs_dir."""
    all_docs: list[Document] = []
    for file_path in sorted(docs_dir.iterdir()):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        if suffix == ".md":
            all_docs.extend(_split_markdown(file_path))
        elif suffix == ".py":
            all_docs.extend(_split_code(file_path, Language.PYTHON))
        elif suffix == ".js":
            all_docs.extend(_split_code(file_path, Language.JS))
        elif suffix == ".pdf":
            all_docs.extend(_split_pdf(file_path))
    return all_docs


def persist_documents(
    docs: list[Document],
    chroma_dir: Path = CHROMA_DIR,
    chunks_pkl_path: Path = CHUNKS_PKL_PATH,
) -> None:
    """Persist chunks to ChromaDB (dense) and pickle (sparse BM25)."""
    if not docs:
        raise ValueError("No documents were parsed from data/docs/.")

    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=str(chroma_dir),
    )

    chunks_pkl_path.parent.mkdir(parents=True, exist_ok=True)
    with chunks_pkl_path.open("wb") as f:
        pickle.dump(docs, f)


def main() -> None:
    docs = load_and_split_documents()
    persist_documents(docs)

    by_type = Counter(doc.metadata["file_type"] for doc in docs)
    by_env = Counter(doc.metadata["environment"] for doc in docs)

    print(f"Total chunks indexed: {len(docs)}")
    print("Chunks per file type:")
    for file_type, count in sorted(by_type.items()):
        print(f"  {file_type}: {count}")
    print("Chunks per environment:")
    for env, count in sorted(by_env.items()):
        print(f"  {env}: {count}")


if __name__ == "__main__":
    main()
