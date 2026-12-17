"""Multi-source retriever: ChromaDB vector store + DuckDuckGo web search.

Searches both sources in parallel using ThreadPoolExecutor and returns
separate result sets so the agent can reason about source quality.
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from duckduckgo_search import DDGS

from utils.embeddings import DEFAULT_EMBEDDING_MODEL, get_embedding_model

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "agentrag_documents"
_USES_E5 = "e5-" in DEFAULT_EMBEDDING_MODEL.lower()


# ── Vector store helpers ──────────────────────────────────────────────

def get_vectorstore() -> Chroma:
    """Return the persistent ChromaDB vector store (cosine distance)."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=CHROMA_PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )


def add_documents_to_vectorstore(documents: List[Document]) -> Chroma:
    """Add chunked documents to ChromaDB and persist."""
    vectorstore = get_vectorstore()
    if _USES_E5:
        docs_to_add = [
            Document(
                page_content=(
                    d.page_content
                    if d.page_content.startswith("passage: ")
                    else f"passage: {d.page_content}"
                ),
                metadata=d.metadata,
            )
            for d in documents
        ]
    else:
        docs_to_add = documents
    vectorstore.add_documents(docs_to_add)
    return vectorstore


def get_document_count() -> int:
    """Return the number of documents currently in the vector store."""
    try:
        vs = get_vectorstore()
        return vs._collection.count()
    except Exception:
        return 0


def clear_vectorstore():
    """Delete all documents from the vector store."""
    try:
        vs = get_vectorstore()
        vs.delete_collection()
    except Exception:
        pass


# ── Search functions ──────────────────────────────────────────────────

def search_vectorstore(query: str, k: int = 5) -> List[Document]:
    """Search ChromaDB for the top-k most relevant documents."""
    try:
        vs = get_vectorstore()
        if vs._collection.count() == 0:
            return []

        search_q = f"query: {query}" if _USES_E5 else query
        results = vs.similarity_search_with_relevance_scores(search_q, k=k)
        docs = []
        for doc, score in results:
            if doc.page_content.startswith("passage: "):
                doc.page_content = doc.page_content[len("passage: ") :]
            doc.metadata["relevance_score"] = round(float(score), 4)
            doc.metadata["source_type"] = "vectorstore"
            docs.append(doc)
        return docs
    except Exception:
        return []


def search_web(query: str, max_results: int = 5) -> List[Document]:
    """Search DuckDuckGo and return sanitized results as LangChain Documents."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        docs = []
        for r in results:
            raw_body = r.get("body", "")
            # Strip HTML comments to defend against hidden indirect web prompt injections.
            clean_body = re.sub(r"<!--[\s\S]*?-->", "", raw_body).strip()
            content = f"{r.get('title', '')}\n\n{clean_body}"
            doc = Document(
                page_content=content,
                metadata={
                    "source": r.get("href", "unknown"),
                    "title": r.get("title", ""),
                    "source_type": "web_search",
                },
            )
            docs.append(doc)
        return docs
    except Exception:
        return []


# ── Parallel multi-source retrieval ──────────────────────────────────

def multi_source_retrieve(
    query: str, k: int = 5
) -> Tuple[List[Document], List[Document]]:
    """Search ChromaDB and DuckDuckGo **in parallel** and return both sets.

    Returns:
        (vectorstore_docs, web_docs)
    """
    vectorstore_docs: List[Document] = []
    web_docs: List[Document] = []

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_map = {
            executor.submit(search_vectorstore, query, k): "vectorstore",
            executor.submit(search_web, query, k): "web",
        }
        for future in as_completed(future_map):
            label = future_map[future]
            try:
                result = future.result(timeout=30)
                if label == "vectorstore":
                    vectorstore_docs = result
                else:
                    web_docs = result
            except Exception:
                pass

    return vectorstore_docs, web_docs
