"""Phase 8: Sequential ops benchmark (latency p50/p95, tokens, ingestion, memory).

Measures:
  1. Ingestion time & RSS memory across document sizes (1KB, 10KB, 50KB, 200KB)
  2. Single-user p50/p95 end-to-end & per-node latency, tokens/query, error/429 rate

Run:
    python -m evals.scripts.ops_bench --limit 8
"""

import argparse
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import psutil
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.pop("OPENAI_API_KEY", None)

import rag_pipeline.retriever as retriever_mod  # noqa: E402
from evals import config  # noqa: E402
from evals.pipeline_adapter import run_pipeline  # noqa: E402
from evals.tracing import log_trace  # noqa: E402

DATASET_PATH = config.DATASETS_DIR / "golden_v1.json"
DOCS_DIR = config.DATASETS_DIR / "docs"
OUT_INGEST_CSV = config.RESULTS_DIR / "ops_ingestion.csv"
OUT_LATENCY_JSON = config.RESULTS_DIR / "ops_sequential.json"
EVAL_APP_MODEL = os.getenv("EVAL_APP_MODEL", "allam-2-7b")


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def benchmark_ingestion() -> List[Dict[str, Any]]:
    """Measure chunking + embedding + ChromaDB write latency by doc size."""
    sizes_kb = [1, 10, 50, 200]
    base_sentence = (
        "AgentRAG uses LangGraph for stateful retrieval, batch grading, "
        "HyDE query expansion, and self-reflection loops. "
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""]
    )
    rows: List[Dict[str, Any]] = []
    orig_dir = retriever_mod.CHROMA_PERSIST_DIR

    for kb in sizes_kb:
        target_bytes = kb * 1024
        text = (base_sentence * ((target_bytes // len(base_sentence)) + 1))[:target_bytes]
        with tempfile.TemporaryDirectory() as tmp_dir:
            retriever_mod.CHROMA_PERSIST_DIR = tmp_dir
            try:
                rss_before = _rss_mb()
                t0 = time.perf_counter()
                chunks = [
                    Document(page_content=c, metadata={"source": f"bench_{kb}kb.txt"})
                    for c in splitter.split_text(text)
                ]
                retriever_mod.add_documents_to_vectorstore(chunks)
                elapsed = round(time.perf_counter() - t0, 4)
                rss_after = _rss_mb()
                rows.append(
                    {
                        "size_kb": kb,
                        "chunks": len(chunks),
                        "ingest_time_s": elapsed,
                        "rss_after_mb": round(rss_after, 2),
                        "rss_delta_mb": round(rss_after - rss_before, 2),
                    }
                )
            finally:
                retriever_mod.CHROMA_PERSIST_DIR = orig_dir
    return rows


def benchmark_sequential_queries(limit: int) -> Dict[str, Any]:
    """Run N sequential queries and compute p50/p95 latencies and token stats."""
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    items = [r for r in raw if r.get("source_text")][:limit]

    orig_dir = retriever_mod.CHROMA_PERSIST_DIR
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""]
    )
    e2e_latencies: List[float] = []
    node_lats: Dict[str, List[float]] = {}
    tokens_no_retry: List[int] = []
    tokens_with_retry: List[int] = []
    errors = 0
    rate_limits = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        retriever_mod.CHROMA_PERSIST_DIR = tmp_dir
        try:
            docs = []
            for p in sorted(DOCS_DIR.glob("*.txt")):
                for c in splitter.split_text(p.read_text(encoding="utf-8")):
                    docs.append(Document(page_content=c, metadata={"source": p.name}))
            retriever_mod.add_documents_to_vectorstore(docs)

            for idx, item in enumerate(items, 1):
                q = item["question"]
                t0 = time.perf_counter()
                try:
                    out = run_pipeline(q, model_name=EVAL_APP_MODEL)
                    elapsed = time.perf_counter() - t0
                    e2e_latencies.append(elapsed)
                    for n, lat in out["node_latencies"].items():
                        node_lats.setdefault(n, []).append(lat)
                    tot_tok = out["tokens"].get("total_tokens", 0)
                    if out["retries"] > 0:
                        tokens_with_retry.append(tot_tok)
                    else:
                        tokens_no_retry.append(tot_tok)
                    log_trace(q, result=out, total_latency_s=elapsed, rss_mb=_rss_mb())
                    print(
                        f"  [{idx}/{len(items)}] lat={elapsed:.2f}s tok={tot_tok} retries={out['retries']}",
                        flush=True,
                    )
                except Exception as exc:
                    elapsed = time.perf_counter() - t0
                    errors += 1
                    if "429" in str(exc) or "rate_limit" in str(exc).lower():
                        rate_limits += 1
                    log_trace(q, total_latency_s=elapsed, rss_mb=_rss_mb(), error=str(exc))
                    print(f"  [{idx}/{len(items)}] ERROR: {str(exc)[:100]}", flush=True)
                time.sleep(0.5)
        finally:
            retriever_mod.CHROMA_PERSIST_DIR = orig_dir

    def _p50_p95(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"p50_s": None, "p95_s": None}
        return {
            "p50_s": round(float(np.percentile(vals, 50)), 3),
            "p95_s": round(float(np.percentile(vals, 95)), 3),
        }

    return {
        "app_model": EVAL_APP_MODEL,
        "queries_run": len(items),
        "error_rate": round(errors / len(items), 4) if items else 0.0,
        "rate_limit_rate": round(rate_limits / len(items), 4) if items else 0.0,
        "e2e_latency": _p50_p95(e2e_latencies),
        "per_node_latency": {k: _p50_p95(v) for k, v in node_lats.items()},
        "tokens_no_retry_mean": round(float(np.mean(tokens_no_retry)), 1) if tokens_no_retry else None,
        "tokens_with_retry_mean": round(float(np.mean(tokens_with_retry)), 1) if tokens_with_retry else None,
        "peak_rss_mb": round(_rss_mb(), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 sequential ops benchmark.")
    parser.add_argument("--limit", type=int, default=8, help="Number of sequential queries.")
    args = parser.parse_args()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ingest_rows = benchmark_ingestion()
    pd.DataFrame(ingest_rows).to_csv(OUT_INGEST_CSV, index=False)
    print("=== Ingestion by Size ===")
    print(pd.DataFrame(ingest_rows).to_string(index=False))

    print(f"\n=== Sequential Queries (N={args.limit}, model={EVAL_APP_MODEL}) ===")
    seq_stats = benchmark_sequential_queries(args.limit)
    OUT_LATENCY_JSON.write_text(json.dumps(seq_stats, indent=2), encoding="utf-8")
    print(json.dumps(seq_stats, indent=2))


if __name__ == "__main__":
    main()
