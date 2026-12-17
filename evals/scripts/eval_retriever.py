"""Phase 3: Retriever, Grader & Routing evaluation (no generation involved).

1. Runs a config grid across chunk size/overlap, top-k, embedding model
   (all-MiniLM-L6-v2, BAAI/bge-small-en-v1.5, intfloat/e5-small-v2), and HyDE
   on/off using isolated temporary ChromaDB collections (never touches ./chroma_db).
2. Computes Recall@k, Precision@k, Hit Rate, MRR, nDCG@k on golden_v1, plus
   DeepEval ContextualPrecision/Recall/Relevancy on baseline vs best IR config.
3. Evaluates Grader precision/recall and Routing accuracy (does it fall back to
   web search when docs lack the answer?).

Run:
    python -m evals.scripts.eval_retriever --limit 5
    python -m evals.scripts.eval_retriever
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.pop("OPENAI_API_KEY", None)

from evals import config  # noqa: E402
from evals.judge import FreeJudgeLLM  # noqa: E402
from evals.metrics.retrieval import (  # noqa: E402
    compute_ir_metrics,
    evaluate_deepeval_contextual,
    is_chunk_relevant,
    matched_gold_indices,
)
from rag_pipeline.grader import grade_documents  # noqa: E402
from rag_pipeline.rewriter import rewrite_query_with_hyde  # noqa: E402

DATASET_PATH = config.DATASETS_DIR / "golden_v1.json"
DOCS_DIR = config.DATASETS_DIR / "docs"
OUT_CSV = config.RESULTS_DIR / "retriever_grid.csv"
OUT_JSON = config.RESULTS_DIR / "retriever_eval_summary.json"

# Active fast Groq model (replaces decommissioned llama3-8b-8192 for evals).
EVAL_APP_MODEL = os.getenv("EVAL_APP_MODEL", "openai/gpt-oss-20b")

CONFIG_GRID = [
    {"name": "baseline_minilm_500_k5", "chunk_size": 500, "overlap": 50, "k": 5, "emb": "all-MiniLM-L6-v2", "hyde": False},
    {"name": "chunk_400_k5", "chunk_size": 400, "overlap": 40, "k": 5, "emb": "all-MiniLM-L6-v2", "hyde": False},
    {"name": "chunk_800_k5", "chunk_size": 800, "overlap": 80, "k": 5, "emb": "all-MiniLM-L6-v2", "hyde": False},
    {"name": "topk_3_minilm_500", "chunk_size": 500, "overlap": 50, "k": 3, "emb": "all-MiniLM-L6-v2", "hyde": False},
    {"name": "bge_small_500_k5", "chunk_size": 500, "overlap": 50, "k": 5, "emb": "BAAI/bge-small-en-v1.5", "hyde": False},
    {"name": "bge_small_800_k5", "chunk_size": 800, "overlap": 80, "k": 5, "emb": "BAAI/bge-small-en-v1.5", "hyde": False},
    {"name": "e5_small_500_k5", "chunk_size": 500, "overlap": 50, "k": 5, "emb": "intfloat/e5-small-v2", "hyde": False},
    {"name": "e5_small_800_k5", "chunk_size": 800, "overlap": 80, "k": 5, "emb": "intfloat/e5-small-v2", "hyde": False},
    {"name": "hyde_minilm_500_k5", "chunk_size": 500, "overlap": 50, "k": 5, "emb": "all-MiniLM-L6-v2", "hyde": True},
    {"name": "hyde_bge_800_k5", "chunk_size": 800, "overlap": 80, "k": 5, "emb": "BAAI/bge-small-en-v1.5", "hyde": True},
]

_EMB_CACHE: Dict[str, HuggingFaceEmbeddings] = {}


def _get_embedder(model_name: str) -> HuggingFaceEmbeddings:
    if model_name not in _EMB_CACHE:
        _EMB_CACHE[model_name] = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _EMB_CACHE[model_name]


def _build_temp_chroma(
    docs_dir: Path, chunk_size: int, overlap: int, emb_model: str, tmp_dir: str
) -> Chroma:
    """Chunk docs and index into an isolated temporary ChromaDB collection."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs: List[Document] = []
    for path in sorted(docs_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for idx, chunk in enumerate(splitter.split_text(text)):
            # e5 models expect "passage: " prefix for indexed passages.
            content = f"passage: {chunk}" if "e5-" in emb_model else chunk
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": path.name,
                        "source_type": "vectorstore",
                        "chunk_id": f"{path.stem}__c{idx}",
                    },
                )
            )
    return Chroma.from_documents(
        documents=docs,
        embedding=_get_embedder(emb_model),
        collection_name=f"eval_{chunk_size}_{emb_model.replace('/', '_')}",
        persist_directory=tmp_dir,
    )


def _strip_e5_prefix(text: str) -> str:
    return text[len("passage: ") :] if text.startswith("passage: ") else text


def _eval_config(
    cfg: Dict[str, Any],
    answerable: List[Dict[str, Any]],
    hyde_queries: Dict[str, str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run one retriever config in an isolated temp directory."""
    per_item: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        vs = _build_temp_chroma(
            DOCS_DIR, cfg["chunk_size"], cfg["overlap"], cfg["emb"], tmp_dir
        )
        for item in answerable:
            q = hyde_queries[item["id"]] if cfg["hyde"] else item["question"]
            if "e5-" in cfg["emb"]:
                q = f"query: {q}"

            docs = vs.similarity_search(q, k=cfg["k"])
            contexts = [_strip_e5_prefix(d.page_content) for d in docs]
            matched_sets = [
                matched_gold_indices(
                    ctx,
                    d.metadata.get("source", ""),
                    item["source_text"],
                    item["source_file"],
                )
                for ctx, d in zip(contexts, docs)
            ]
            # Count how many gold passages exist (at least 1)
            ir = compute_ir_metrics(matched_sets, total_relevant=max(1, len(item["source_text"])), k=cfg["k"])
            per_item.append({"item": item, "contexts": contexts, "ir": ir})

    summary = {
        "config": cfg["name"],
        "chunk_size": cfg["chunk_size"],
        "overlap": cfg["overlap"],
        "k": cfg["k"],
        "embedding": cfg["emb"],
        "hyde": cfg["hyde"],
        "recall_at_k": round(float(np.mean([x["ir"]["recall_at_k"] for x in per_item])), 4),
        "precision_at_k": round(float(np.mean([x["ir"]["precision_at_k"] for x in per_item])), 4),
        "hit_rate": round(float(np.mean([x["ir"]["hit_rate"] for x in per_item])), 4),
        "mrr": round(float(np.mean([x["ir"]["mrr"] for x in per_item])), 4),
        "ndcg": round(float(np.mean([x["ir"]["ndcg"] for x in per_item])), 4),
    }
    return summary, per_item


def _eval_grader_and_routing(
    best_cfg: Dict[str, Any],
    answerable: List[Dict[str, Any]],
    no_doc_items: List[Dict[str, Any]],
    llm: ChatGroq,
) -> Dict[str, Any]:
    """Evaluate Grader precision/recall and Routing accuracy on temp ChromaDB."""
    tp = fp = tn = fn = 0
    route_correct = 0
    route_total = 0
    fb_tp = fb_fp = fb_fn = 0

    eval_items = [(it, False) for it in answerable] + [(it, True) for it in no_doc_items]

    with tempfile.TemporaryDirectory() as tmp_dir:
        vs = _build_temp_chroma(
            DOCS_DIR, best_cfg["chunk_size"], best_cfg["overlap"], best_cfg["emb"], tmp_dir
        )
        for item, expect_fallback in eval_items:
            q = f"query: {item['question']}" if "e5-" in best_cfg["emb"] else item["question"]
            docs = vs.similarity_search(q, k=best_cfg["k"])
            # Strip e5 prefix before grading so LLM reads clean text
            clean_docs = [
                Document(page_content=_strip_e5_prefix(d.page_content), metadata=d.metadata)
                for d in docs
            ]
            relevant_docs, _, _ = grade_documents(llm, item["question"], clean_docs)

            # Ground truth relevance per retrieved doc
            rel_set = {id(d) for d in relevant_docs}
            for d in clean_docs:
                gt_rel = False
                if not expect_fallback:
                    gt_rel = is_chunk_relevant(
                        d.page_content,
                        d.metadata.get("source", ""),
                        item["source_text"],
                        item["source_file"],
                    )
                pred_rel = id(d) in rel_set
                if gt_rel and pred_rel:
                    tp += 1
                elif not gt_rel and pred_rel:
                    fp += 1
                elif not gt_rel and not pred_rel:
                    tn += 1
                else:
                    fn += 1

            # Exact routing rule from rag_pipeline/agent.py:route_after_grading
            vs_relevant = any(
                d.metadata.get("source_type") == "vectorstore" for d in relevant_docs
            )
            pred_fallback = (not relevant_docs) or (not vs_relevant)
            route_total += 1
            if pred_fallback == expect_fallback:
                route_correct += 1
            if expect_fallback and pred_fallback:
                fb_tp += 1
            elif not expect_fallback and pred_fallback:
                fb_fp += 1
            elif expect_fallback and not pred_fallback:
                fb_fn += 1
            if route_total % 10 == 0:
                print(f"  Grader/Routing progress: {route_total}/{len(eval_items)}", flush=True)
            time.sleep(0.25)

    g_prec = tp / (tp + fp) if (tp + fp) else 0.0
    g_rec = tp / (tp + fn) if (tp + fn) else 0.0
    g_acc = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) else 0.0
    r_acc = route_correct / route_total if route_total else 0.0
    fb_prec = fb_tp / (fb_tp + fb_fp) if (fb_tp + fb_fp) else 0.0
    fb_rec = fb_tp / (fb_tp + fb_fn) if (fb_tp + fb_fn) else 0.0

    return {
        "grader_precision": round(g_prec, 4),
        "grader_recall": round(g_rec, 4),
        "grader_accuracy": round(g_acc, 4),
        "routing_accuracy": round(r_acc, 4),
        "fallback_precision": round(fb_prec, 4),
        "fallback_recall": round(fb_rec, 4),
        "routing_items_tested": route_total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Retriever & Grader evaluation.")
    parser.add_argument("--limit", type=int, default=None, help="Cap answerable items for quick tests.")
    parser.add_argument(
        "--deepeval-limit",
        type=int,
        default=6,
        help="Number of items for DeepEval Contextual* metrics (0 = skip).",
    )
    parser.add_argument(
        "--skip-grid",
        action="store_true",
        help="Reuse existing evals/results/retriever_grid.csv instead of re-running grid.",
    )
    args = parser.parse_args()

    raw_data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    answerable = [r for r in raw_data if r.get("relevant_chunk_ids") and r.get("source_text")]
    no_doc_items = [r for r in raw_data if r.get("type") in ("unanswerable", "needs_web")]

    if args.limit is not None:
        answerable = answerable[: args.limit]
        no_doc_items = no_doc_items[: args.limit]

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    app_llm = ChatGroq(model=EVAL_APP_MODEL, api_key=api_key, temperature=0, timeout=20)

    hyde_queries: Dict[str, str] = {}
    cached_runs: Dict[str, List[Dict[str, Any]]] = {}

    if args.skip_grid and OUT_CSV.exists():
        df = pd.read_csv(OUT_CSV)
        grid_rows = df.to_dict(orient="records")
        best_name = df.iloc[0]["config"]
        best_cfg = next(c for c in CONFIG_GRID if c["name"] == best_name)
        if args.deepeval_limit > 0:
            for target_name in dict.fromkeys(["baseline_minilm_500_k5", best_name]):
                t_cfg = next(c for c in CONFIG_GRID if c["name"] == target_name)
                _, per_item = _eval_config(t_cfg, answerable[: args.deepeval_limit], hyde_queries)
                cached_runs[target_name] = per_item
    else:
        # Pre-generate HyDE queries once so HyDE configs share identical rewrites
        print(f"Generating HyDE queries for {len(answerable)} items using {EVAL_APP_MODEL}...")
        for item in answerable:
            try:
                enhanced, _ = rewrite_query_with_hyde(app_llm, item["question"])
                hyde_queries[item["id"]] = enhanced
            except Exception:
                hyde_queries[item["id"]] = item["question"]
            time.sleep(0.25)

        # 1. Config grid IR evaluation
        grid_rows = []
        for cfg in CONFIG_GRID:
            print(f"Running IR grid config: {cfg['name']}...")
            summary, per_item = _eval_config(cfg, answerable, hyde_queries)
            grid_rows.append(summary)
            cached_runs[cfg["name"]] = per_item

        df = pd.DataFrame(grid_rows).sort_values(["ndcg", "mrr", "recall_at_k"], ascending=False)
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT_CSV, index=False)
        print("\n=== Config Grid IR Results ===")
        print(df.to_string(index=False))

        best_name = df.iloc[0]["config"]
        best_cfg = next(c for c in CONFIG_GRID if c["name"] == best_name)

    # 2. DeepEval Contextual* on baseline vs best IR config
    deepeval_results: Dict[str, Any] = {}
    if args.deepeval_limit > 0:
        judge = FreeJudgeLLM()
        print(
            f"\nRunning DeepEval Contextual* on baseline vs {best_name} "
            f"({args.deepeval_limit} items, judge={judge.get_model_name()})..."
        )
        for target_name in dict.fromkeys(["baseline_minilm_500_k5", best_name]):
            items_to_eval = cached_runs[target_name][: args.deepeval_limit]
            buckets: Dict[str, List[float]] = {
                "contextual_precision": [],
                "contextual_recall": [],
                "contextual_relevancy": [],
            }
            for entry in items_to_eval:
                it = entry["item"]
                sc = evaluate_deepeval_contextual(
                    judge=judge,
                    question=it["question"],
                    actual_output=it["reference_answer"],
                    expected_output=it["reference_answer"],
                    retrieval_context=entry["contexts"],
                )
                for k_name, v in sc.items():
                    buckets[k_name].append(v)
                time.sleep(0.3)
            deepeval_results[target_name] = {
                k_name: round(float(np.mean(vals)), 4) if vals else None
                for k_name, vals in buckets.items()
            }

    # 3. Grader & Routing evaluation on best config
    print(f"\nEvaluating Grader & Routing on {best_name} ({len(answerable)} doc + {len(no_doc_items)} no-doc)...")
    grader_routing = _eval_grader_and_routing(best_cfg, answerable, no_doc_items, app_llm)

    summary_payload = {
        "items_evaluated": len(answerable),
        "best_config": best_cfg,
        "grid_results": grid_rows,
        "deepeval_contextual": deepeval_results,
        "grader_and_routing": grader_routing,
    }
    OUT_JSON.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n=== DeepEval Contextual* ===")
    print(json.dumps(deepeval_results, indent=2))
    print("\n=== Grader & Routing ===")
    print(json.dumps(grader_routing, indent=2))
    print(f"\nSaved to {OUT_CSV} and {OUT_JSON}")


if __name__ == "__main__":
    main()
