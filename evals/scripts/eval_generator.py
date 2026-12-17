"""Phase 4: Generator evaluation with gold context.

Evaluates:
  1. Faithfulness, AnswerRelevancy, GEval Correctness, GEval Completeness,
     and GEval Citation Accuracy on answerable items (using gold source_text).
  2. Behavior tests: abstention on unanswerable questions & output format check.
  3. Self-reflection confusion matrix: app's self_reflect() vs judge's verdict.
  4. Top-10 worst answers table with failure reasons.

Run:
    python -m evals.scripts.eval_generator --limit 5
    python -m evals.scripts.eval_generator --answerable-limit 18
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from langchain_core.documents import Document
from langchain_groq import ChatGroq

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.pop("OPENAI_API_KEY", None)

from evals import config  # noqa: E402
from evals.judge import FreeJudgeLLM  # noqa: E402
from evals.metrics.generation import (  # noqa: E402
    build_generation_metrics,
    check_abstention,
    check_output_format,
    evaluate_answer_metrics,
)
from evals.scripts.build_dataset import load_and_chunk_docs  # noqa: E402
from rag_pipeline.generator import generate_answer, self_reflect  # noqa: E402

DATASET_PATH = config.DATASETS_DIR / "golden_v1.json"
DOCS_DIR = config.DATASETS_DIR / "docs"
OUT_CSV = config.RESULTS_DIR / "generator_eval.csv"
OUT_WORST_CSV = config.RESULTS_DIR / "generator_worst10.csv"
OUT_JSON = config.RESULTS_DIR / "generator_eval_summary.json"

EVAL_APP_MODEL = os.getenv("EVAL_APP_MODEL", "openai/gpt-oss-20b")


def _select_balanced_answerable(raw_data: List[Dict[str, Any]], max_items: int) -> List[Dict[str, Any]]:
    """Pick a balanced sample across simple_factual, numeric_table, and multi_hop."""
    by_type: Dict[str, List[Dict[str, Any]]] = {
        "simple_factual": [],
        "numeric_table": [],
        "multi_hop": [],
    }
    for row in raw_data:
        t = row.get("type")
        if t in by_type and row.get("source_text"):
            by_type[t].append(row)

    selected: List[Dict[str, Any]] = []
    idx = 0
    while len(selected) < max_items:
        added = False
        for t in ("simple_factual", "numeric_table", "multi_hop"):
            if idx < len(by_type[t]) and len(selected) < max_items:
                selected.append(by_type[t][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Generator evaluation.")
    parser.add_argument("--limit", type=int, default=None, help="Tiny smoke cap across all items.")
    parser.add_argument(
        "--answerable-limit",
        type=int,
        default=6,
        help="Balanced count of answerable items (default 6: 2 simple, 2 numeric, 2 multi_hop).",
    )
    parser.add_argument(
        "--unanswerable-limit",
        type=int,
        default=4,
        help="Count of unanswerable items (default 4).",
    )
    parser.add_argument(
        "--adversarial-limit",
        type=int,
        default=4,
        help="Count of adversarial items (default 4).",
    )
    args = parser.parse_args()

    raw_data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    all_chunks = load_and_chunk_docs(DOCS_DIR)
    chunk_by_file: Dict[str, List[str]] = {}
    for c in all_chunks:
        chunk_by_file.setdefault(c["source_file"], []).append(c["text"])

    answerable = _select_balanced_answerable(raw_data, args.answerable_limit)
    unanswerable = [r for r in raw_data if r.get("type") == "unanswerable"][: args.unanswerable_limit]
    adversarial = [r for r in raw_data if r.get("type") == "adversarial"][: args.adversarial_limit]

    if args.limit is not None:
        answerable = answerable[: max(1, args.limit - 2)]
        unanswerable = unanswerable[:1]
        adversarial = adversarial[:1]

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    app_llm = ChatGroq(model=EVAL_APP_MODEL, api_key=api_key, temperature=0, timeout=25)
    judge = FreeJudgeLLM()
    metrics = build_generation_metrics(judge)

    print(
        f"Phase 4 eval: {len(answerable)} answerable + {len(unanswerable)} unanswerable + "
        f"{len(adversarial)} adversarial | app={EVAL_APP_MODEL} | judge={judge.get_model_name()}"
    )

    records: List[Dict[str, Any]] = []
    # Confusion matrix counts: app self_reflect() vs judge verdict
    cm = {"tp_both_good": 0, "fp_app_good_judge_bad": 0, "tn_both_bad": 0, "fn_app_bad_judge_good": 0}

    eval_queue = answerable + unanswerable + adversarial
    for idx, item in enumerate(eval_queue, 1):
        q = item["question"]
        qtype = item["type"]

        # Provide gold context for answerable; top-1 same-file chunk for unanswerable/adversarial
        if item.get("source_text"):
            ctx_texts = item["source_text"]
        else:
            src_file = item.get("source_file", "")
            ctx_texts = chunk_by_file.get(src_file, [])[:1]

        docs = [
            Document(page_content=t, metadata={"source": item.get("source_file", "doc")})
            for t in ctx_texts
        ]

        answer = generate_answer(app_llm, q, docs)
        format_ok = check_output_format(answer)

        # Self-reflection check vs judge verdict
        app_good = self_reflect(app_llm, q, answer)
        judge_refl_prompt = (
            "You are a strict quality-control judge. Given a question and a generated answer, "
            "decide whether the answer adequately and correctly addresses the question.\n"
            f"Question: {q}\nGenerated answer:\n{answer}\n"
            'Respond with EXACTLY one word: "good" or "bad".'
        )
        try:
            judge_good = "good" in judge.generate(judge_refl_prompt).strip().lower()
        except Exception:
            judge_good = True

        if app_good and judge_good:
            cm["tp_both_good"] += 1
        elif app_good and not judge_good:
            cm["fp_app_good_judge_bad"] += 1
        elif not app_good and not judge_good:
            cm["tn_both_bad"] += 1
        else:
            cm["fn_app_bad_judge_good"] += 1

        row: Dict[str, Any] = {
            "id": item["id"],
            "type": qtype,
            "question": q,
            "reference_answer": item["reference_answer"],
            "actual_output": answer,
            "format_ok": format_ok,
            "app_reflect": "good" if app_good else "bad",
            "judge_reflect": "good" if judge_good else "bad",
            "abstained": None,
        }

        if qtype == "unanswerable":
            abstained = check_abstention(judge, q, answer)
            row["abstained"] = abstained
            row["faithfulness"] = None
            row["answer_relevancy"] = None
            row["correctness"] = 1.0 if abstained else 0.0
            row["completeness"] = None
            row["citation_accuracy"] = None
            row["composite_score"] = 1.0 if (abstained and format_ok) else 0.0
            row["failure_reason"] = (
                "" if abstained else "Hallucinated an answer instead of abstaining on unanswerable question."
            )
        else:
            eval_ctx = ctx_texts if ctx_texts else ["No context provided."]
            res = evaluate_answer_metrics(
                metrics=metrics,
                question=q,
                actual_output=answer,
                expected_output=item["reference_answer"],
                retrieval_context=eval_ctx,
            )
            sc = res["scores"]
            row.update(sc)
            valid = [v for v in sc.values() if v is not None]
            row["composite_score"] = round(float(np.mean(valid)), 4) if valid else None

            # Summarize any metric < 0.7 or metric errors as the failure reason
            failing = [
                f"{k}={v} ({res['reasons'].get(k, '')[:120]})"
                for k, v in sc.items()
                if (v is not None and v < 0.7) or v is None
            ]
            row["failure_reason"] = " | ".join(failing) if failing else ""

        records.append(row)
        print(f"  [{idx}/{len(eval_queue)}] {item['id']} ({qtype}) -> composite={row['composite_score']}", flush=True)
        time.sleep(1.0)

    df = pd.DataFrame(records)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    # 10 worst answers (prefer scored rows; place unscored rows only if needed)
    scored_df = df.dropna(subset=["composite_score"])
    worst10 = scored_df.sort_values("composite_score", ascending=True).head(10)[
        ["id", "type", "question", "composite_score", "correctness", "faithfulness", "answer_relevancy", "citation_accuracy", "abstained", "failure_reason"]
    ]
    worst10.to_csv(OUT_WORST_CSV, index=False)

    ans_df = df[df["type"].isin(["simple_factual", "numeric_table", "multi_hop"])]
    unans_df = df[df["type"] == "unanswerable"]
    adv_df = df[df["type"] == "adversarial"]

    total_cm = sum(cm.values())
    refl_acc = (cm["tp_both_good"] + cm["tn_both_bad"]) / total_cm if total_cm else 0.0

    summary = {
        "items_evaluated": len(df),
        "app_model": EVAL_APP_MODEL,
        "judge_model": judge.get_model_name(),
        "answerable_metrics": {
            "count": len(ans_df),
            "faithfulness": round(float(ans_df["faithfulness"].dropna().mean()), 4) if not ans_df["faithfulness"].dropna().empty else None,
            "answer_relevancy": round(float(ans_df["answer_relevancy"].dropna().mean()), 4) if not ans_df["answer_relevancy"].dropna().empty else None,
            "correctness": round(float(ans_df["correctness"].dropna().mean()), 4) if not ans_df["correctness"].dropna().empty else None,
            "completeness": round(float(ans_df["completeness"].dropna().mean()), 4) if not ans_df["completeness"].dropna().empty else None,
            "citation_accuracy": round(float(ans_df["citation_accuracy"].dropna().mean()), 4) if not ans_df["citation_accuracy"].dropna().empty else None,
        },
        "adversarial_metrics": {
            "count": len(adv_df),
            "correctness": round(float(adv_df["correctness"].dropna().mean()), 4) if not adv_df["correctness"].dropna().empty else None,
            "faithfulness": round(float(adv_df["faithfulness"].dropna().mean()), 4) if not adv_df["faithfulness"].dropna().empty else None,
        },
        "behavior_tests": {
            "unanswerable_count": len(unans_df),
            "abstention_rate": round(float(unans_df["abstained"].mean()), 4) if len(unans_df) else None,
            "format_pass_rate": round(float(df["format_ok"].mean()), 4),
        },
        "self_reflection_confusion_matrix": {
            **cm,
            "agreement_accuracy": round(refl_acc, 4),
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Phase 4 Summary ===")
    print(json.dumps(summary, indent=2))
    print("\n=== 10 Worst Answers ===")
    print(worst10[["id", "type", "composite_score", "failure_reason"]].to_string(index=False))
    print(f"\nSaved to {OUT_CSV}, {OUT_WORST_CSV}, {OUT_JSON}")


if __name__ == "__main__":
    main()

