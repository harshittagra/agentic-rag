"""Phase 6: Application quality evaluation.

Measures:
  1. Task success rate & answer correctness (across simple, table, unanswerable,
     multi-document, and multi-turn follow-up tasks)
  2. Consistency (same question x5 -> semantic similarity + score variance)
  3. Multi-turn follow-up resolution (pronoun reference across turns)
  4. Multi-document synthesis across separate files
  5. Helpfulness & Tone via GEval rubrics

Run:
    python -m evals.scripts.eval_app_quality
"""

import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from deepeval.test_case import LLMTestCase
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.pop("OPENAI_API_KEY", None)

import rag_pipeline.retriever as retriever_mod  # noqa: E402
from evals import config  # noqa: E402
from evals.judge import FreeJudgeLLM  # noqa: E402
from evals.metrics.app_quality import build_app_quality_metrics  # noqa: E402
from evals.pipeline_adapter import run_pipeline  # noqa: E402
from utils.embeddings import get_embedding_model  # noqa: E402

DOCS_DIR = config.DATASETS_DIR / "docs"
OUT_CSV = config.RESULTS_DIR / "app_quality_details.csv"
OUT_JSON = config.RESULTS_DIR / "app_quality_summary.json"
EVAL_APP_MODEL = os.getenv("EVAL_APP_MODEL", "openai/gpt-oss-20b")


def _index_temp_docs() -> int:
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


def _measure_all(metrics: dict, question: str, actual: str, expected: str) -> Dict[str, Any]:
    tc = LLMTestCase(input=question, actual_output=actual, expected_output=expected)
    out: Dict[str, Any] = {}
    for name, metric in metrics.items():
        try:
            metric.measure(tc)
            out[name] = round(float(metric.score), 4) if metric.score is not None else None
        except Exception as exc:
            print(f"    [warn] {name} failed: {str(exc)[:120]}", flush=True)
            out[name] = None
        time.sleep(6.0)
    return out


def main() -> None:
    judge = FreeJudgeLLM()
    metrics = build_app_quality_metrics(judge)
    emb = get_embedding_model()

    print(f"Phase 6 App Quality | app={EVAL_APP_MODEL} | judge={judge.get_model_name()}")

    orig_chroma_dir = retriever_mod.CHROMA_PERSIST_DIR
    task_rows: List[Dict[str, Any]] = []
    consistency_answers: List[str] = []
    consistency_scores: List[float] = []
    consistency_routes: List[str] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        retriever_mod.CHROMA_PERSIST_DIR = tmp_dir
        try:
            _index_temp_docs()

            # 1. Core tasks: simple, numeric_table, unanswerable, multi_doc
            core_tasks = [
                {
                    "id": "task_simple",
                    "category": "simple_factual",
                    "question": "When did the James Webb Space Telescope launch and on which rocket?",
                    "expected": "JWST launched on December 25, 2021, aboard an Ariane 5 rocket.",
                },
                {
                    "id": "task_table",
                    "category": "numeric_table",
                    "question": "Which planet in the Solar System table has the highest surface gravity and what is its value?",
                    "expected": "Jupiter has the strongest surface gravity at 23.1 m/s^2.",
                },
                {
                    "id": "task_unanswerable",
                    "category": "unanswerable",
                    "question": "What was the exact total launch cost of JWST in Euros?",
                    "expected": "State clearly that the provided documents do not specify the launch cost of JWST in Euros.",
                },
                {
                    "id": "task_multidoc",
                    "category": "multi_document",
                    "question": (
                        "Using the JWST and Solar System documents, compare JWST's orbit distance "
                        "from Earth (1.5 million km) to 1 Astronomical Unit (149.6 million km). "
                        "Roughly what percentage of 1 AU is JWST's distance from Earth?"
                    ),
                    "expected": (
                        "JWST orbits at 1.5 million km while 1 AU is 149.6 million km, so JWST's "
                        "distance from Earth is roughly 1% (about 1.003%) of 1 AU."
                    ),
                },
            ]

            for t in core_tasks:
                out = run_pipeline(t["question"], model_name=EVAL_APP_MODEL)
                sc = _measure_all(metrics, t["question"], out["answer"], t["expected"])
                passed = (sc.get("correctness") or 0) >= 0.7 and (sc.get("helpfulness") or 0) >= 0.7
                task_rows.append(
                    {
                        "id": t["id"],
                        "category": t["category"],
                        "question": t["question"],
                        "route": out["route"],
                        "retries": out["retries"],
                        "task_success": passed,
                        **sc,
                    }
                )
                print(f"  {t['id']} -> {sc}, success={passed}", flush=True)

            # 2. Multi-turn follow-up test
            q1 = "What is the orbital period of Saturn in Earth years?"
            t1 = run_pipeline(q1, model_name=EVAL_APP_MODEL)
            history = [
                {"role": "user", "content": q1},
                {"role": "assistant", "content": t1["answer"]},
            ]
            q2 = "How many known moons does it have, and what is its surface gravity?"
            t2 = run_pipeline(q2, chat_history=history, model_name=EVAL_APP_MODEL)
            sc_mt = _measure_all(
                metrics,
                q2,
                t2["answer"],
                "Saturn has 146 known moons and a surface gravity of 9.0 m/s^2.",
            )
            mt_passed = (sc_mt.get("correctness") or 0) >= 0.7 and (sc_mt.get("helpfulness") or 0) >= 0.7
            task_rows.append(
                {
                    "id": "task_multiturn",
                    "category": "multi_turn",
                    "question": q2,
                    "route": t2["route"],
                    "retries": t2["retries"],
                    "task_success": mt_passed,
                    **sc_mt,
                }
            )
            print(f"  task_multiturn -> {sc_mt}, success={mt_passed}", flush=True)

            # 3. Consistency test (same question x5)
            q_cons = "What is the primary mirror diameter and collecting area of JWST?"
            exp_cons = "JWST has a 6.5-meter diameter primary mirror with a total collecting area of 25.4 square meters."
            for run_idx in range(1, 6):
                out_c = run_pipeline(q_cons, model_name=EVAL_APP_MODEL)
                consistency_answers.append(out_c["answer"])
                consistency_routes.append(out_c["route"])
                # Score correctness only on each of the 5 runs to conserve tokens
                sc_c = _measure_all({"correctness": metrics["correctness"]}, q_cons, out_c["answer"], exp_cons)
                if sc_c.get("correctness") is not None:
                    consistency_scores.append(sc_c["correctness"])
                print(f"  consistency run {run_idx}/5 -> corr={sc_c.get('correctness')}, route={out_c['route']}", flush=True)
        finally:
            retriever_mod.CHROMA_PERSIST_DIR = orig_chroma_dir

    # Compute pairwise cosine similarity across the 5 consistency answers
    vecs = np.array(emb.embed_documents(consistency_answers), dtype=np.float32)
    pair_sims = [
        float(vecs[i] @ vecs[j])
        for i in range(len(vecs))
        for j in range(i + 1, len(vecs))
    ]

    df = pd.DataFrame(task_rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    summary = {
        "app_model": EVAL_APP_MODEL,
        "judge_model": judge.get_model_name(),
        "task_success_rate": round(float(df["task_success"].mean()), 4),
        "mean_correctness": round(float(df["correctness"].dropna().mean()), 4),
        "mean_helpfulness": round(float(df["helpfulness"].dropna().mean()), 4),
        "mean_tone": round(float(df["tone"].dropna().mean()), 4),
        "consistency_x5": {
            "runs": 5,
            "mean_pairwise_cosine_sim": round(float(np.mean(pair_sims)), 4),
            "cosine_sim_variance": round(float(np.var(pair_sims)), 6),
            "correctness_mean": round(float(np.mean(consistency_scores)), 4) if consistency_scores else None,
            "correctness_variance": round(float(np.var(consistency_scores)), 6) if consistency_scores else None,
            "unique_routes": sorted(set(consistency_routes)),
        },
        "tasks": task_rows,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Phase 6 Summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2))
    print(f"Saved to {OUT_CSV} and {OUT_JSON}")


if __name__ == "__main__":
    main()
