"""Phase 2: Per-role evaluation of free open-weight LLMs on golden_v1.

Evaluates each candidate model across the 4 AgentRAG roles:
  1. Grader    — accuracy, precision, recall, F1 vs labeled relevant/distractor chunks
  2. Rewriter  — Recall@5 using HyDE output over all document chunks
  3. Generator — DeepEval Faithfulness, AnswerRelevancy, and GEval Correctness (gold ctx)
  4. Reflector — agreement rate with the judge's quality verdict
Plus operational metrics: format_failure_rate, avg_latency_s, tokens_per_s, rate_limit_errors.

Saves weighted scorecard & per-role recommendations to evals/results/model_eval.csv.

Run:
    python -m evals.scripts.eval_models --limit 5
    python -m evals.scripts.eval_models
"""

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from groq import RateLimitError
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.pop("OPENAI_API_KEY", None)

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402

from evals import config  # noqa: E402
from evals.judge import FreeJudgeLLM  # noqa: E402
from evals.scripts.build_dataset import load_and_chunk_docs  # noqa: E402
from rag_pipeline.generator import REFLECTION_PROMPT, generate_answer  # noqa: E402
from rag_pipeline.grader import (  # noqa: E402
    BATCH_GRADER_PROMPT,
    _format_documents_for_grading,
    _parse_batch_verdicts,
)
from rag_pipeline.rewriter import rewrite_query_with_hyde  # noqa: E402
from utils.embeddings import get_embedding_model  # noqa: E402

DATASET_PATH = config.DATASETS_DIR / "golden_v1.json"
DOCS_DIR = config.DATASETS_DIR / "docs"
OUT_CSV = config.RESULTS_DIR / "model_eval.csv"
OUT_JSON = config.RESULTS_DIR / "model_eval_details.json"


class OperationalTracker:
    """Tracks latency, output tokens/s, format failures, and 429 rate-limit hits."""

    def __init__(self) -> None:
        self.latencies: List[float] = []
        self.output_tokens: int = 0
        self.total_gen_time: float = 0.0
        self.format_checks: int = 0
        self.format_failures: int = 0
        self.rate_limit_errors: int = 0

    def record_call(self, elapsed: float, out_tokens: int) -> None:
        self.latencies.append(elapsed)
        self.total_gen_time += elapsed
        self.output_tokens += out_tokens

    def record_format(self, ok: bool) -> None:
        self.format_checks += 1
        if not ok:
            self.format_failures += 1

    def summary(self) -> Dict[str, Any]:
        avg_lat = float(np.mean(self.latencies)) if self.latencies else 0.0
        tps = (
            self.output_tokens / self.total_gen_time
            if self.total_gen_time > 0
            else 0.0
        )
        fmt_fail = (
            self.format_failures / self.format_checks
            if self.format_checks > 0
            else 0.0
        )
        return {
            "avg_latency_s": round(avg_lat, 3),
            "tokens_per_s": round(tps, 2),
            "format_failure_rate": round(fmt_fail, 4),
            "rate_limit_errors": self.rate_limit_errors,
            "total_calls": len(self.latencies),
        }


def _extract_out_tokens(response: Any) -> int:
    """Extract output token count from a LangChain AIMessage if available."""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return int(usage.get("output_tokens", 0))
    meta = getattr(response, "response_metadata", None) or {}
    tok = meta.get("token_usage") or {}
    return int(tok.get("completion_tokens", 0))


def _invoke_with_backoff(fn, tracker: OperationalTracker):
    """Call an LLM function with exponential backoff on Groq 429s."""

    @retry(
        reraise=True,
        stop=stop_after_attempt(config.EVAL_RETRY_ATTEMPTS),
        wait=wait_exponential(
            multiplier=2,
            min=config.EVAL_RETRY_MIN_WAIT,
            max=config.EVAL_RETRY_MAX_WAIT,
        ),
        retry=retry_if_exception_type((RateLimitError,)),
    )
    def _inner():
        try:
            return fn()
        except RateLimitError:
            tracker.rate_limit_errors += 1
            raise

    t0 = time.perf_counter()
    res = _inner()
    elapsed = time.perf_counter() - t0
    return res, elapsed


def _build_chunk_index(chunks: List[Dict[str, Any]]) -> Tuple[List[str], np.ndarray]:
    """Embed all corpus chunks once using AgentRAG's all-MiniLM-L6-v2 model."""
    emb = get_embedding_model()
    texts = [c["text"] for c in chunks]
    vecs = np.array(emb.embed_documents(texts), dtype=np.float32)
    ids = [c["chunk_id"] for c in chunks]
    return ids, vecs


def _eval_grader(
    llm: ChatGroq,
    items: List[Dict[str, Any]],
    all_chunks: List[Dict[str, Any]],
    tracker: OperationalTracker,
) -> Dict[str, float]:
    """Evaluate batch document grading accuracy, precision, recall, F1."""
    rng = random.Random(42)
    tp = fp = tn = fn = 0

    for item in items:
        gold_ids = set(item["relevant_chunk_ids"])
        gold_docs = [
            Document(
                page_content=c["text"],
                metadata={"source": c["source_file"], "source_type": "vectorstore"},
            )
            for c in all_chunks
            if c["chunk_id"] in gold_ids
        ]
        distractor_pool = [c for c in all_chunks if c["chunk_id"] not in gold_ids]
        distractors = rng.sample(distractor_pool, k=min(2, len(distractor_pool)))
        dist_docs = [
            Document(
                page_content=c["text"],
                metadata={"source": c["source_file"], "source_type": "vectorstore"},
            )
            for c in distractors
        ]

        labeled = [(d, True) for d in gold_docs] + [(d, False) for d in dist_docs]
        rng.shuffle(labeled)
        docs = [d for d, _ in labeled]
        y_true = [lbl for _, lbl in labeled]

        docs_text = _format_documents_for_grading(docs)
        chain = BATCH_GRADER_PROMPT | llm

        try:
            resp, elapsed = _invoke_with_backoff(
                lambda: chain.invoke({"question": item["question"], "documents_text": docs_text}),
                tracker,
            )
            tracker.record_call(elapsed, _extract_out_tokens(resp))
            raw_parts = [
                p.strip().strip(".-) ")
                for p in resp.content.strip().lower().replace("\n", ",").split(",")
                if p.strip()
            ]
            # Strict format check: exact count and valid verdict token.
            fmt_ok = len(raw_parts) == len(docs) and all(
                p in ("relevant", "irrelevant") for p in raw_parts
            )
            tracker.record_format(fmt_ok)
            y_pred = _parse_batch_verdicts(resp.content, len(docs))
        except Exception:
            tracker.record_format(False)
            y_pred = [True] * len(docs)

        for yt, yp in zip(y_true, y_pred):
            if yt and yp:
                tp += 1
            elif not yt and yp:
                fp += 1
            elif not yt and not yp:
                tn += 1
            else:
                fn += 1
        time.sleep(0.3)

    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "grader_accuracy": round(acc, 4),
        "grader_precision": round(prec, 4),
        "grader_recall": round(rec, 4),
        "grader_f1": round(f1, 4),
    }


def _eval_rewriter(
    llm: ChatGroq,
    items: List[Dict[str, Any]],
    chunk_ids: List[str],
    chunk_vecs: np.ndarray,
    tracker: OperationalTracker,
    k: int = 5,
) -> Dict[str, float]:
    """Evaluate HyDE query rewriting via retrieval Recall@5."""
    emb = get_embedding_model()
    recalls: List[float] = []

    for item in items:
        gold_ids = set(item["relevant_chunk_ids"])
        try:
            (enhanced_query, _), elapsed = _invoke_with_backoff(
                lambda: rewrite_query_with_hyde(llm, item["question"]),
                tracker,
            )
            tracker.record_call(elapsed, len(enhanced_query.split()))
        except Exception:
            enhanced_query = item["question"]

        q_vec = np.array(emb.embed_query(enhanced_query), dtype=np.float32)
        sims = chunk_vecs @ q_vec
        top_idx = np.argsort(sims)[::-1][:k]
        retrieved_ids = {chunk_ids[i] for i in top_idx}
        recalls.append(len(retrieved_ids & gold_ids) / len(gold_ids))
        time.sleep(0.3)

    return {"rewriter_recall_at_5": round(float(np.mean(recalls)) if recalls else 0.0, 4)}


def _eval_generator_and_reflector(
    llm: ChatGroq,
    judge: FreeJudgeLLM,
    items: List[Dict[str, Any]],
    tracker: OperationalTracker,
) -> Dict[str, float]:
    """Evaluate Generator (Faithfulness, AnswerRelevancy, GEval) & Reflector agreement."""
    faith_metric = FaithfulnessMetric(threshold=0.7, model=judge, include_reason=False)
    rel_metric = AnswerRelevancyMetric(threshold=0.7, model=judge, include_reason=False)
    corr_metric = GEval(
        name="Correctness",
        criteria=(
            "Determine whether the actual output is factually accurate and complete "
            "compared to the expected output, given the input question."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge,
        threshold=0.7,
    )

    faith_scores: List[float] = []
    rel_scores: List[float] = []
    corr_scores: List[float] = []
    agreements: List[int] = []

    refl_chain = REFLECTION_PROMPT | llm

    for item in items:
        docs = [Document(page_content=t, metadata={"source": item["source_file"]}) for t in item["source_text"]]
        try:
            answer, elapsed = _invoke_with_backoff(
                lambda: generate_answer(llm, item["question"], docs),
                tracker,
            )
            tracker.record_call(elapsed, len(answer.split()))
        except Exception as exc:
            print(f"[warn] Generator failed on {item['id']}: {exc}")
            continue

        tc = LLMTestCase(
            input=item["question"],
            actual_output=answer,
            expected_output=item["reference_answer"],
            retrieval_context=item["source_text"],
        )
        for metric, bucket in (
            (faith_metric, faith_scores),
            (rel_metric, rel_scores),
            (corr_metric, corr_scores),
        ):
            try:
                metric.measure(tc)
                if metric.score is not None:
                    bucket.append(float(metric.score))
            except Exception as exc:
                print(f"[warn] Judge metric {metric.__class__.__name__} failed on {item['id']}: {exc}")

        # Reflector agreement vs judge's independent verdict using the same prompt criteria.
        try:
            cand_resp, r_elapsed = _invoke_with_backoff(
                lambda: refl_chain.invoke({"question": item["question"], "answer": answer}),
                tracker,
            )
            tracker.record_call(r_elapsed, _extract_out_tokens(cand_resp))
            cand_raw = cand_resp.content.strip().lower()
            tracker.record_format(cand_raw in ("good", "bad"))
            cand_verdict = "good" in cand_raw

            judge_prompt = (
                "You are a strict quality-control judge. Given a question and a generated answer, "
                "decide whether the answer adequately and correctly addresses the question.\n"
                f"Question: {item['question']}\nGenerated answer:\n{answer}\n"
                "Respond with EXACTLY one word: \"good\" or \"bad\"."
            )
            judge_raw = judge.generate(judge_prompt).strip().lower()
            judge_verdict = "good" in judge_raw
            agreements.append(1 if cand_verdict == judge_verdict else 0)
        except Exception:
            tracker.record_format(False)

        time.sleep(0.4)

    return {
        "gen_faithfulness": round(float(np.mean(faith_scores)) if faith_scores else 0.0, 4),
        "gen_answer_relevancy": round(float(np.mean(rel_scores)) if rel_scores else 0.0, 4),
        "gen_correctness": round(float(np.mean(corr_scores)) if corr_scores else 0.0, 4),
        "reflector_agreement": round(float(np.mean(agreements)) if agreements else 0.0, 4),
    }


def _compute_weighted_scores(row: Dict[str, Any]) -> Dict[str, float]:
    """Compute per-role and overall weighted scores from config.MODEL_EVAL_WEIGHTS."""
    w = config.MODEL_EVAL_WEIGHTS
    fmt_ok = 1.0 - row["format_failure_rate"]
    # Normalize latency into [0, 1] speed score (0s -> 1.0, >=5s -> 0.0)
    speed_score = max(0.0, min(1.0, 1.0 - (row["avg_latency_s"] / 5.0)))

    grader_score = (
        w["grader"]["f1"] * row["grader_f1"]
        + w["grader"]["accuracy"] * row["grader_accuracy"]
        + w["grader"]["format_ok"] * fmt_ok
    )
    rewriter_score = (
        w["rewriter"]["recall_at_5"] * row["rewriter_recall_at_5"]
        + w["rewriter"]["speed_score"] * speed_score
    )
    generator_score = (
        w["generator"]["faithfulness"] * row["gen_faithfulness"]
        + w["generator"]["answer_relevancy"] * row["gen_answer_relevancy"]
        + w["generator"]["correctness"] * row["gen_correctness"]
    )
    reflector_score = (
        w["reflector"]["agreement"] * row["reflector_agreement"]
        + w["reflector"]["format_ok"] * fmt_ok
    )
    overall_score = (
        w["overall"]["grader"] * grader_score
        + w["overall"]["rewriter"] * rewriter_score
        + w["overall"]["generator"] * generator_score
        + w["overall"]["reflector"] * reflector_score
    )
    return {
        "grader_score": round(grader_score, 4),
        "rewriter_score": round(rewriter_score, 4),
        "generator_score": round(generator_score, 4),
        "reflector_score": round(reflector_score, 4),
        "overall_score": round(overall_score, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 per-role LLM evaluation.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate first N answerable items.")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=config.CANDIDATE_MODELS,
        help="Model IDs to benchmark.",
    )
    args = parser.parse_args()

    raw_data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    # Roles require ground-truth chunks/answers, so filter to items with source_text.
    answerable = [r for r in raw_data if r.get("relevant_chunk_ids") and r.get("source_text")]
    if args.limit is not None:
        answerable = answerable[: args.limit]

    all_chunks = load_and_chunk_docs(DOCS_DIR)
    chunk_ids, chunk_vecs = _build_chunk_index(all_chunks)
    judge = FreeJudgeLLM()
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    print(
        f"Phase 2 eval: {len(answerable)} items | "
        f"candidates={args.candidates} | judge={judge.get_model_name()}"
    )

    records: List[Dict[str, Any]] = []
    for model_id in args.candidates:
        print(f"\n--- Evaluating candidate: {model_id} ---")
        llm = ChatGroq(model=model_id, api_key=api_key, temperature=0)
        tracker = OperationalTracker()

        g_res = _eval_grader(llm, answerable, all_chunks, tracker)
        r_res = _eval_rewriter(llm, answerable, chunk_ids, chunk_vecs, tracker)
        gen_res = _eval_generator_and_reflector(llm, judge, answerable, tracker)
        ops_res = tracker.summary()

        row = {"model": model_id, **g_res, **r_res, **gen_res, **ops_res}
        row.update(_compute_weighted_scores(row))
        records.append(row)
        print(f"Summary [{model_id}]: overall={row['overall_score']}, ops={ops_res}")

    df = pd.DataFrame(records).sort_values("overall_score", ascending=False)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    recommendations = {
        "best_grader": df.loc[df["grader_score"].idxmax(), "model"],
        "best_rewriter": df.loc[df["rewriter_score"].idxmax(), "model"],
        "best_generator": df.loc[df["generator_score"].idxmax(), "model"],
        "best_reflector": df.loc[df["reflector_score"].idxmax(), "model"],
        "best_overall": df.loc[df["overall_score"].idxmax(), "model"],
    }

    details = {
        "items_evaluated": len(answerable),
        "judge_model": judge.get_model_name(),
        "weights": config.MODEL_EVAL_WEIGHTS,
        "recommendations": recommendations,
        "results": records,
    }
    OUT_JSON.write_text(json.dumps(details, indent=2), encoding="utf-8")

    print(f"\nSaved scorecard to {OUT_CSV}")
    print(f"Recommendations: {recommendations}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

