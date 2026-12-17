"""Embedding utilities using sentence-transformers (intfloat/e5-small-v2).

Runs entirely on CPU — no GPU required. Free and open source.
Chosen over all-MiniLM-L6-v2 after Phase 3 evals showed MRR 0.9605 vs 0.9079.
"""

import os
from langchain_community.embeddings import HuggingFaceEmbeddings

_embedding_model = None
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/e5-small-v2")


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return a singleton embedding model instance.

    Uses intfloat/e5-small-v2 (384-dimensional normalized embeddings).
    """
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name=DEFAULT_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedding_model
