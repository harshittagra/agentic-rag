"""Embedding utilities using sentence-transformers (all-MiniLM-L6-v2).

Runs entirely on CPU — no GPU required. Free and open source.
"""

from langchain_community.embeddings import HuggingFaceEmbeddings

_embedding_model = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return a singleton embedding model instance.

    Uses all-MiniLM-L6-v2 which produces 384-dimensional embeddings.
    Normalised embeddings enable cosine similarity via dot product.
    """
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedding_model
