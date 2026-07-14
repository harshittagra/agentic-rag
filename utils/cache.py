"""Semantic cache for AgentRAG.

Caches question→answer pairs using embedding similarity. If a new question
is semantically similar (cosine similarity > threshold) to a cached question,
returns the cached answer instantly — zero LLM calls, zero latency.

Cache is invalidated when new documents are uploaded.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

from utils.embeddings import get_embedding_model


class SemanticCache:
    """In-memory semantic cache using embedding similarity."""

    def __init__(self, similarity_threshold: float = 0.92):
        """
        Args:
            similarity_threshold: Minimum cosine similarity to consider
                                  a cache hit. 0.92 = very similar questions.
        """
        self.threshold = similarity_threshold
        self._entries: List[Dict] = []
        # Each entry: {
        #   "question": str,
        #   "embedding": np.ndarray,
        #   "result": dict (the full agent result)
        # }

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    def lookup(self, question: str) -> Tuple[Optional[Dict], float]:
        """Check if a similar question was already answered.

        Returns:
            (cached_result, similarity_score) if found, else (None, 0.0)
        """
        if not self._entries:
            return None, 0.0

        embedding_model = get_embedding_model()
        query_embedding = np.array(
            embedding_model.embed_query(question), dtype=np.float32
        )

        best_score = 0.0
        best_result = None

        for entry in self._entries:
            score = self._cosine_similarity(query_embedding, entry["embedding"])
            if score > best_score:
                best_score = score
                best_result = entry

        if best_score >= self.threshold and best_result is not None:
            return best_result["result"], best_score

        return None, best_score

    def store(self, question: str, result: Dict):
        """Cache a question→result pair."""
        embedding_model = get_embedding_model()
        embedding = np.array(
            embedding_model.embed_query(question), dtype=np.float32
        )

        self._entries.append({
            "question": question,
            "embedding": embedding,
            "result": result,
        })

    def clear(self):
        """Invalidate the entire cache (e.g., when new docs are uploaded)."""
        self._entries.clear()

    @property
    def size(self) -> int:
        """Number of cached entries."""
        return len(self._entries)


# ── Singleton instance ────────────────────────────────────────────────
_cache_instance: Optional[SemanticCache] = None


def get_cache() -> SemanticCache:
    """Return the global semantic cache singleton."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = SemanticCache(similarity_threshold=0.92)
    return _cache_instance
