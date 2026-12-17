"""Phase 0 smoke test: verify FreeJudgeLLM + FaithfulnessMetric + pipeline_adapter.

Run:
    python -m evals.scripts.smoke_test
"""

import json
import os
import sys
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Explicitly ensure no OpenAI key is used anywhere in the evaluation run.
os.environ.pop("OPENAI_API_KEY", None)

from deepeval.metrics import FaithfulnessMetric  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402

from evals import config  # noqa: E402
from evals.judge import FreeJudgeLLM  # noqa: E402
from evals.pipeline_adapter import run_pipeline  # noqa: E402


def main() -> None:
    judge = FreeJudgeLLM()
    print(f"Using judge: {judge.get_model_name()}")
    print(f"DEEPEVAL_TELEMETRY_OPT_OUT={os.getenv('DEEPEVAL_TELEMETRY_OPT_OUT')}")
    print(f"OPENAI_API_KEY present: {'OPENAI_API_KEY' in os.environ}")

    # 1. Hand-written FaithfulnessMetric smoke test (no OpenAI key).
    test_case = LLMTestCase(
        input="What is the main benefit of batch document grading in AgentRAG?",
        actual_output=(
            "Batch document grading evaluates all retrieved documents in a single "
            "LLM call instead of one call per document, which cuts grading latency "
            "by around 80% and saves API tokens."
        ),
        retrieval_context=[
            "In AgentRAG, batch grading formats all retrieved documents into a "
            "single prompt and asks the LLM for comma-separated verdicts. This "
            "reduces LLM calls from N to 1, cutting grading latency by ~80% and "
            "saving tokens."
        ],
    )

    metric = FaithfulnessMetric(threshold=0.7, model=judge, include_reason=True)
    metric.measure(test_case)

    print(
        f"FaithfulnessMetric -> score={metric.score}, "
        f"success={metric.success}, reason={metric.reason}"
    )

    # 2. Verify pipeline_adapter.run_pipeline on a quick question.
    pipeline_out = None
    pipeline_error = None
    try:
        pipeline_out = run_pipeline("What is HyDE in RAG?")
        print(
            f"pipeline_adapter -> route={pipeline_out['route']}, "
            f"retries={pipeline_out['retries']}, "
            f"retrieved={len(pipeline_out['retrieved_contexts'])}, "
            f"graded={len(pipeline_out['graded_contexts'])}, "
            f"tokens={pipeline_out['tokens']}, "
            f"latencies={pipeline_out['node_latencies']}"
        )
    except Exception as exc:
        pipeline_error = str(exc)
        print(f"pipeline_adapter error: {pipeline_error}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.RESULTS_DIR / "phase0_smoke_test.json"
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "judge_model": judge.get_model_name(),
        "openai_api_key_present": "OPENAI_API_KEY" in os.environ,
        "telemetry_opt_out": os.getenv("DEEPEVAL_TELEMETRY_OPT_OUT"),
        "smoke_test": {
            "metric": "FaithfulnessMetric",
            "threshold": 0.7,
            "score": metric.score,
            "success": metric.success,
            "reason": metric.reason,
        },
        "pipeline_adapter_check": {
            "ok": pipeline_error is None,
            "error": pipeline_error,
            "route": pipeline_out["route"] if pipeline_out else None,
            "retries": pipeline_out["retries"] if pipeline_out else None,
            "retrieved_count": (
                len(pipeline_out["retrieved_contexts"]) if pipeline_out else None
            ),
            "graded_count": (
                len(pipeline_out["graded_contexts"]) if pipeline_out else None
            ),
            "node_latencies": pipeline_out["node_latencies"] if pipeline_out else None,
            "tokens": pipeline_out["tokens"] if pipeline_out else None,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()

