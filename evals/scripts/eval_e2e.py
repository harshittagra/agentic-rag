"""Phase 5: End-to-End Agentic RAG evaluation, failure attribution & Naive RAG ablation.

Runs:
  1. Full LangGraph AgentRAG via pipeline_adapter.run_pipeline() on a balanced
     subset of golden_v1 (using an isolated temp ChromaDB indexed with docs/).
  2. Naive RAG baseline (embed -> top-5 ChromaDB -> generate_answer) on the
     exact same questions.
  3. 5 DeepEval metrics on both: Faithfulness, AnswerRelevancy,
     ContextualPrecision, ContextualRecall, and GEval Correctness.
  4. Agentic metrics: routing accuracy, retry rate, whether retries improved
     scores, loop termination, per-node latency, and token usage.
  5. Failure attribution (retrieval / grading / generation / reflection) + chart.

Run:
    python -m evals.scripts.eval_e2e --limit 5
    python -m evals.scripts.eval_e2e --limit 10
"""

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.pop("OPENAI_API_KEY", None)

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402

import rag_pipeline.retriever as retriever_mod  # noqa: E402
from evals import config  # noqa: E402
from evals.judge import FreeJudgeLLM  # noqa: E402
from evals.pipeline_adapter import run_pipeline  # noqa: E402
from rag_pipeline.generator import generate_answer  # noqa: E402

DATASET_PATH = config.DATASETS_DIR / "golden_v1.json"
DOCS_DIR = config.DATASETS_DIR / "docs"
OUT_ABLATION_CSV = config.RESULTS_DIR / "e2e_ablation.csv"
OUT_ITEMS_CSV = config.RESULTS_DIR / "e2e_per_item.csv"
OUT_JSON = config.RESULTS_DIR / "e2e_summary.json"
OUT_SVG = config.RESULTS_DIR / "failure_breakdown.svg"

EVAL_APP_MODEL = os.getenv("EVAL_APP_MODEL", "openai/gpt-oss-20b")


def _select_balanced_e2e(raw_data: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """Pick a balanced slice across answerable, unanswerable, and needs_web types."""
    order = ["simple_factual", "numeric_table", "multi_hop", "unanswerable", "needs_web"]
    buckets: Dict[str, List[Dict[str, Any]]] = {t: [] for t in order}
    for row in raw_data:
        t = row.get("type")
        if t in buckets:
            buckets[t].append(row)

    selected: List[Dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added = False
        for t in order:
            if idx < len(buckets[t]) and len(selected) < limit:
                selected.append(buckets[t][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def _index_temp_docs() -> int:
    """Index evals/datasets/docs/*.txt into the active (temp) ChromaDB."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""]
    )
    docs: List[Document] = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for idx, chunk in enumerate(splitter.split_text(text)):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={"source": path.name, "chunk_id": f"{path.stem}__c{idx}"},
                )
            )
    retriever_mod.add_documents_to_vectorstore(docs)
    return len(docs)


def _build_metrics(judge: FreeJudgeLLM) -> Dict[str, Any]:
    return {
        "faithfulness": FaithfulnessMetric(threshold=0.7, model=judge, include_reason=False, async_mode=False),
        "answer_relevancy": AnswerRelevancyMetric(threshold=0.7, model=judge, include_reason=False, async_mode=False),
        "contextual_precision": ContextualPrecisionMetric(threshold=0.7, model=judge, include_reason=False, async_mode=False),
        "contextual_recall": ContextualRecallMetric(threshold=0.7, model=judge, include_reason=False, async_mode=False),
        "correctness": GEval(
            name="Correctness",
            criteria="Determine whether the actual output is factually accurate and aligns with the expected output.",
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
            model=judge,
            threshold=0.7,
            async_mode=False,
        ),
    }


def _score_case(
    metrics: Dict[str, Any],
    question: str,
    actual_output: str,
    expected_output: str,
    contexts: List[str],
) -> Dict[str, Any]:
    tc = LLMTestCase(
        input=question,
        actual_output=actual_output,
        expected_output=expected_output,
        retrieval_context=contexts if contexts else ["No context retrieved."],
    )
    scores: Dict[str, Any] = {}
    for name, metric in metrics.items():
        try:
            metric.measure(tc)
            scores[name] = round(float(metric.score), 4) if metric.score is not None else None
        except Exception as exc:
            print(f"    [warn] {name} failed: {str(exc)[:120]}", flush=True)
            scores[name] = None
        time.sleep(6.0)
    return scores


def _attribute_failure(
    item: Dict[str, Any],
    out: Dict[str, Any],
    scores: Dict[str, Any],
) -> str:
    """Classify a failed E2E case into retrieval / grading / generation / reflection."""
    expect_fallback = item.get("type") in ("unanswerable", "needs_web")
    used_fallback = out["route"] == "web_search_fallback"
    ctx_rec = scores.get("contextual_recall")

    if not out["retrieved_contexts"] or (ctx_rec is not None and ctx_rec < 0.7 and not expect_fallback):
        return "retrieval"
    if (expect_fallback and not used_fallback) or (not expect_fallback and used_fallback) or not out["graded_contexts"]:
        return "grading"
    if out["retries"] == 0:
        # Reflection accepted an answer that failed downstream quality checks.
        return "reflection"
    return "generation"


def _save_failure_svg(counts: Dict[str, int], path: Any) -> None:
    """Write a clean SVG horizontal bar chart of failure attribution counts."""
    categories = ["retrieval", "grading", "generation", "reflection"]
    colors = {"retrieval": "#6366f1", "grading": "#f59e0b", "generation": "#ef4444", "reflection": "#10b981"}
    max_val = max([counts.get(c, 0) for c in categories] + [1])

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="560" height="220" style="background:#0f172a;font-family:sans-serif">',
        '<text x="20" y="30" fill="#f8fafc" font-size="16" font-weight="bold">AgentRAG Failure Attribution Breakdown</text>',
    ]
    for i, cat in enumerate(categories):
        y = 58 + i * 38
        val = counts.get(cat, 0)
        bar_w = int((val / max_val) * 320)
        lines.append(f'<text x="20" y="{y + 16}" fill="#cbd5e1" font-size="13">{cat}</text>')
        lines.append(f'<rect x="120" y="{y}" width="{max(4, bar_w)}" height="22" rx="4" fill="{colors[cat]}"/>')
        lines.append(f'<text x="{130 + max(4, bar_w)}" y="{y + 16}" fill="#f8fafc" font-size="13">{val}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 End-to-End & Ablation evaluation.")
    parser.add_argument("--limit", type=int, default=10, help="Balanced number of golden_v1 questions (default 10).")
    args = parser.parse_args()

    raw_data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    items = _select_balanced_e2e(raw_data, args.limit)

    judge = FreeJudgeLLM()
    metrics = _build_metrics(judge)
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    naive_llm = ChatGroq(model=EVAL_APP_MODEL, api_key=api_key, temperature=0, timeout=30)

    print(f"Phase 5 E2E: {len(items)} items | app={EVAL_APP_MODEL} | judge={judge.get_model_name()}")

    orig_chroma_dir = retriever_mod.CHROMA_PERSIST_DIR
    per_item_rows: List[Dict[str, Any]] = []
    node_lat_buckets: Dict[str, List[float]] = {}
    failure_counts: Counter = Counter()
    retry_improved = 0
    retry_total = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        retriever_mod.CHROMA_PERSIST_DIR = tmp_dir
        try:
            n_chunks = _index_temp_docs()
            print(f"Indexed {n_chunks} chunks into isolated temp ChromaDB.")

            for idx, item in enumerate(items, 1):
                q = item["question"]
                qtype = item["type"]
                expect_fallback = qtype in ("unanswerable", "needs_web")

                # 1. Full Agentic RAG
                agent_out = run_pipeline(q, model_name=EVAL_APP_MODEL)
                agent_ctx = agent_out["graded_contexts"] or agent_out["retrieved_contexts"]
                agent_scores = _score_case(metrics, q, agent_out["answer"], item["reference_answer"], agent_ctx)

                # Check whether retries improved correctness
                if agent_out["retries"] > 0 and agent_out["first_answer"] != agent_out["answer"]:
                    retry_total += 1
                    first_sc = _score_case({"correctness": metrics["correctness"]}, q, agent_out["first_answer"], item["reference_answer"], agent_ctx)
                    if (agent_scores.get("correctness") or 0) > (first_sc.get("correctness") or 0):
                        retry_improved += 1

                for node_name, lat in agent_out["node_latencies"].items():
                    node_lat_buckets.setdefault(node_name, []).append(lat)

                # 2. Naive RAG ablation (embed -> top-5 -> generate)
                t0 = time.perf_counter()
                naive_docs = retriever_mod.search_vectorstore(q, k=5)
                naive_ans = generate_answer(naive_llm, q, naive_docs)
                naive_lat = round(time.perf_counter() - t0, 4)
                naive_ctx = [d.page_content for d in naive_docs]
                naive_scores = _score_case(metrics, q, naive_ans, item["reference_answer"], naive_ctx)

                # Failure attribution for Agentic RAG
                failed = any(
                    agent_scores.get(m) is not None and agent_scores[m] < 0.7
                    for m in ("correctness", "faithfulness", "answer_relevancy")
                )
                fail_cause = _attribute_failure(item, agent_out, agent_scores) if failed else ""
                if fail_cause:
                    failure_counts[fail_cause] += 1

                route_ok = (agent_out["route"] == "web_search_fallback") == expect_fallback
                per_item_rows.append(
                    {
                        "id": item["id"],
                        "type": qtype,
                        "route": agent_out["route"],
                        "route_ok": route_ok,
                        "retries": agent_out["retries"],
                        "terminated_cleanly": agent_out["terminated_cleanly"],
                        "total_tokens": agent_out["tokens"]["total_tokens"],
                        "agent_latency_s": round(sum(agent_out["node_latencies"].values()), 3),
                        "naive_latency_s": naive_lat,
                        **{f"agent_{k}": v for k, v in agent_scores.items()},
                        **{f"naive_{k}": v for k, v in naive_scores.items()},
                        "failure_cause": fail_cause,
                    }
                )
                print(
                    f"  [{idx}/{len(items)}] {item['id']} ({qtype}) | "
                    f"agent_corr={agent_scores.get('correctness')} vs naive_corr={naive_scores.get('correctness')} | "
                    f"route={agent_out['route']} retries={agent_out['retries']} fail={fail_cause or 'none'}",
                    flush=True,
                )
        finally:
            retriever_mod.CHROMA_PERSIST_DIR = orig_chroma_dir

    df = pd.DataFrame(per_item_rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_ITEMS_CSV, index=False)

    metric_names = ["faithfulness", "answer_relevancy", "contextual_precision", "contextual_recall", "correctness"]
    ablation_rows = []
    for system, prefix in [("Agentic RAG (Full)", "agent_"), ("Naive RAG (Top-5)", "naive_")]:
        row = {"system": system}
        for m in metric_names:
            vals = df[f"{prefix}{m}"].dropna()
            row[m] = round(float(vals.mean()), 4) if not vals.empty else None
        row["avg_latency_s"] = round(
            float(df["agent_latency_s" if prefix == "agent_" else "naive_latency_s"].mean()), 3
        )
        ablation_rows.append(row)

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(OUT_ABLATION_CSV, index=False)
    _save_failure_svg(dict(failure_counts), OUT_SVG)

    summary = {
        "items_evaluated": len(df),
        "app_model": EVAL_APP_MODEL,
        "judge_model": judge.get_model_name(),
        "ablation": ablation_rows,
        "agentic_metrics": {
            "routing_accuracy": round(float(df["route_ok"].mean()), 4),
            "retry_rate": round(float((df["retries"] > 0).mean()), 4),
            "retries_observed_with_diff": retry_total,
            "retries_improved_correctness": retry_improved,
            "loop_termination_rate": round(float(df["terminated_cleanly"].mean()), 4),
            "avg_total_tokens": round(float(df["total_tokens"].mean()), 1),
            "mean_node_latencies_s": {
                k: round(float(np.mean(v)), 3) for k, v in node_lat_buckets.items()
            },
        },
        "failure_attribution": dict(failure_counts),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Ablation Table ===")
    print(ablation_df.to_string(index=False))
    print("\n=== Agentic & Failure Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {OUT_ABLATION_CSV}, {OUT_ITEMS_CSV}, {OUT_JSON}, {OUT_SVG}")


if __name__ == "__main__":
    main()
