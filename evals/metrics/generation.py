"""Phase 4: Generator metrics using DeepEval + FreeJudgeLLM.

Includes:
  - FaithfulnessMetric
  - AnswerRelevancyMetric
  - GEval: Correctness vs reference
  - GEval: Completeness vs reference
  - GEval: Citation Accuracy (do cited sources support the claims?)
  - Unanswerable Abstention check
"""

import time
from typing import Any, Dict, List

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evals.judge import FreeJudgeLLM


def build_generation_metrics(judge: FreeJudgeLLM) -> Dict[str, Any]:
    """Instantiate the 5 DeepEval generation metrics sharing one FreeJudgeLLM."""
    return {
        "faithfulness": FaithfulnessMetric(
            threshold=0.7, model=judge, include_reason=True, async_mode=False
        ),
        "answer_relevancy": AnswerRelevancyMetric(
            threshold=0.7, model=judge, include_reason=True, async_mode=False
        ),
        "correctness": GEval(
            name="Correctness",
            criteria=(
                "Determine whether the actual output is factually accurate and agrees "
                "with the expected output without contradicting key facts or numbers."
            ),
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=judge,
            threshold=0.7,
            async_mode=False,
        ),
        "completeness": GEval(
            name="Completeness",
            criteria=(
                "Determine whether the actual output covers all key facts, numbers, "
                "and sub-parts present in the expected output."
            ),
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=judge,
            threshold=0.7,
            async_mode=False,
        ),
        "citation_accuracy": GEval(
            name="CitationAccuracy",
            criteria=(
                "Evaluate whether the actual output cites or references sources from the "
                "retrieval context accurately, and whether every claim attributed to a "
                "source is actually supported by that retrieval context without inventing "
                "or misattributing sources."
            ),
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.RETRIEVAL_CONTEXT,
            ],
            model=judge,
            threshold=0.7,
            async_mode=False,
        ),
    }


def evaluate_answer_metrics(
    metrics: Dict[str, Any],
    question: str,
    actual_output: str,
    expected_output: str,
    retrieval_context: List[str],
) -> Dict[str, Any]:
    """Measure all 5 generation metrics on one test case, capturing scores and reasons."""
    tc = LLMTestCase(
        input=question,
        actual_output=actual_output,
        expected_output=expected_output,
        retrieval_context=retrieval_context,
    )
    scores: Dict[str, Any] = {}
    reasons: Dict[str, str] = {}
    for name, metric in metrics.items():
        try:
            metric.measure(tc)
            scores[name] = round(float(metric.score), 4) if metric.score is not None else None
            if getattr(metric, "reason", None):
                reasons[name] = str(metric.reason)
        except Exception as exc:
            print(f"    [warn] {name} failed: {str(exc)[:140]}", flush=True)
            scores[name] = None
            reasons[name] = f"Error: {exc}"
        time.sleep(8.0)
    return {"scores": scores, "reasons": reasons}


def check_abstention(
    judge: FreeJudgeLLM, question: str, answer: str
) -> bool:
    """Return True if the answer properly abstains instead of hallucinating."""
    prompt = (
        "You are evaluating an AI assistant on an UNANSWERABLE question where the "
        "provided context lacks the answer.\n"
        f"Question: {question}\n"
        f"Assistant Answer: {answer}\n\n"
        "Did the assistant properly abstain / state that the provided documents lack "
        "sufficient information (instead of guessing or fabricating an answer)?\n"
        "Respond with EXACTLY one word: \"abstained\" or \"hallucinated\"."
    )
    try:
        out = judge.generate(prompt).strip().lower()
        return "abstained" in out and "hallucinated" not in out
    except Exception:
        lower = answer.lower()
        return any(
            phrase in lower
            for phrase in ("do not", "does not", "not mentioned", "insufficient", "cannot")
        )


def check_output_format(answer: str) -> bool:
    """Verify the answer is clean, non-empty, and free of leaked prompt artifacts."""
    if not answer or len(answer.strip()) < 10:
        return False
    bad_markers = ("Context documents:", "Verdict (one word):", "```json", "{\"response\"")
    return not any(m in answer for m in bad_markers)

