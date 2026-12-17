"""Phase 3: Pure Information Retrieval metrics + DeepEval Contextual wrappers.

Pure IR metrics (Recall@k, Precision@k, Hit Rate, MRR, nDCG@k) run locally
with zero LLM calls. DeepEval ContextualPrecision/Recall/Relevancy use
FreeJudgeLLM.
"""

import math
import re
from typing import Dict, List, Sequence, Set

from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase

from evals.judge import FreeJudgeLLM


def _tokenize(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def matched_gold_indices(
    retrieved_text: str,
    retrieved_source: str,
    gold_sources: List[str],
    gold_file: str,
    overlap_threshold: float = 0.35,
) -> Set[int]:
    """Return the set of gold passage indices covered by a retrieved chunk."""
    if gold_file and retrieved_source and retrieved_source != gold_file:
        return set()

    ret_tokens = _tokenize(retrieved_text)
    if not ret_tokens:
        return set()

    matched: Set[int] = set()
    for idx, gold in enumerate(gold_sources):
        gold_tokens = _tokenize(gold)
        if not gold_tokens:
            continue
        shared = len(ret_tokens & gold_tokens)
        containment = max(shared / len(ret_tokens), shared / len(gold_tokens))
        if containment >= overlap_threshold:
            matched.add(idx)
    return matched


def is_chunk_relevant(
    retrieved_text: str,
    retrieved_source: str,
    gold_sources: List[str],
    gold_file: str,
    overlap_threshold: float = 0.35,
) -> bool:
    """True if the retrieved chunk matches at least one gold source_text passage."""
    return bool(
        matched_gold_indices(
            retrieved_text, retrieved_source, gold_sources, gold_file, overlap_threshold
        )
    )


def compute_ir_metrics(
    matched_per_rank: Sequence[Set[int]],
    total_relevant: int,
    k: int,
) -> Dict[str, float]:
    """Compute Recall@k, Precision@k, Hit Rate@k, MRR@k, and nDCG@k in [0, 1]."""
    top = list(matched_per_rank[:k])
    rels = [bool(m) for m in top]
    hits = sum(1 for r in rels if r)
    covered_gold = set().union(*top) if top else set()

    recall = len(covered_gold) / total_relevant if total_relevant > 0 else 0.0
    precision = hits / len(rels) if rels else 0.0
    hit_rate = 1.0 if hits > 0 else 0.0

    mrr = 0.0
    for idx, is_rel in enumerate(rels, 1):
        if is_rel:
            mrr = 1.0 / idx
            break

    dcg = sum((1.0 / math.log2(idx + 1)) for idx, is_rel in enumerate(rels, 1) if is_rel)
    # Use max(total_relevant, hits) so nDCG stays <= 1.0 even when smaller chunks split one gold passage.
    ideal_hits = min(max(total_relevant, hits), len(rels))
    idcg = sum((1.0 / math.log2(idx + 1)) for idx in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "recall_at_k": recall,
        "precision_at_k": precision,
        "hit_rate": hit_rate,
        "mrr": mrr,
        "ndcg": ndcg,
    }


def evaluate_deepeval_contextual(
    judge: FreeJudgeLLM,
    question: str,
    actual_output: str,
    expected_output: str,
    retrieval_context: List[str],
) -> Dict[str, float]:
    """Run DeepEval ContextualPrecision, ContextualRecall, and ContextualRelevancy."""
    tc = LLMTestCase(
        input=question,
        actual_output=actual_output,
        expected_output=expected_output,
        retrieval_context=retrieval_context,
    )
    metrics = {
        "contextual_precision": ContextualPrecisionMetric(
            threshold=0.7, model=judge, include_reason=False
        ),
        "contextual_recall": ContextualRecallMetric(
            threshold=0.7, model=judge, include_reason=False
        ),
        "contextual_relevancy": ContextualRelevancyMetric(
            threshold=0.7, model=judge, include_reason=False
        ),
    }
    scores: Dict[str, float] = {}
    for name, metric in metrics.items():
        try:
            metric.measure(tc)
            if metric.score is not None:
                scores[name] = float(metric.score)
        except Exception as exc:
            print(f"[warn] {name} failed: {exc}")
    return scores

