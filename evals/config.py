"""Central configuration for the AgentRAG DeepEval evaluation suite."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Disable DeepEval telemetry before importing deepeval anywhere else.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = PROJECT_ROOT / "evals"
DATASETS_DIR = EVALS_DIR / "datasets"
RESULTS_DIR = EVALS_DIR / "results"

# Load local .env so GROQ_API_KEY and optional judge overrides are available.
load_dotenv(PROJECT_ROOT / ".env")

# Judge configuration: switchable between "groq" (free tier) and "ollama" (local).
# Default Groq judge uses openai/gpt-oss-120b (open-weights 120B on Groq free tier),
# which is different from and stronger than the app's generator model (llama3-8b-8192).
EVAL_JUDGE_PROVIDER = os.getenv("EVAL_JUDGE_PROVIDER", "groq").strip().lower()
EVAL_JUDGE_GROQ_MODEL = os.getenv("EVAL_JUDGE_GROQ_MODEL", "openai/gpt-oss-120b")
EVAL_JUDGE_OLLAMA_MODEL = os.getenv("EVAL_JUDGE_OLLAMA_MODEL", "qwen2.5:14b")
EVAL_JUDGE_OLLAMA_URL = os.getenv("EVAL_JUDGE_OLLAMA_URL", "http://localhost:11434")

# Rate-limit and run defaults.
EVAL_DEFAULT_LIMIT = int(os.getenv("EVAL_DEFAULT_LIMIT", "5"))
EVAL_RETRY_ATTEMPTS = int(os.getenv("EVAL_RETRY_ATTEMPTS", "4"))
EVAL_RETRY_MIN_WAIT = float(os.getenv("EVAL_RETRY_MIN_WAIT", "2.0"))
EVAL_RETRY_MAX_WAIT = float(os.getenv("EVAL_RETRY_MAX_WAIT", "30.0"))


# ── Phase 2: Candidate models & weighted scorecard weights ────────────────
# Verified active on Groq free tier via client.models.list().
CANDIDATE_MODELS = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
    "openai/gpt-oss-120b",
]

# Weights used to compute per-role and overall weighted scores (sum to 1.0).
MODEL_EVAL_WEIGHTS = {
    "grader": {"f1": 0.6, "accuracy": 0.25, "format_ok": 0.15},
    "rewriter": {"recall_at_5": 0.8, "speed_score": 0.2},
    "generator": {"faithfulness": 0.35, "answer_relevancy": 0.30, "correctness": 0.35},
    "reflector": {"agreement": 0.85, "format_ok": 0.15},
    "overall": {
        "grader": 0.25,
        "rewriter": 0.20,
        "generator": 0.40,
        "reflector": 0.15,
    },
}
