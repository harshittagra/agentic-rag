"""Adapter exposing AgentRAG's LangGraph pipeline for evaluation.

Streams `build_agent_graph()` directly so we can capture retrieved docs,
graded docs, routing decisions, per-node latencies, retries, and token
usage without modifying existing application logic or hitting the
semantic cache.
"""

import os
import sys
import time
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

# Ensure project root is importable when running scripts from anywhere.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evals import config  # noqa: E402, F401 — loads .env & opt-out env var
import rag_pipeline.agent as agent_mod  # noqa: E402
from rag_pipeline.agent import AgentState, build_agent_graph  # noqa: E402
from langchain_groq import ChatGroq  # noqa: E402


class _TokenUsageCallback(BaseCallbackHandler):
    """Accumulates prompt/completion/total tokens across all LLM calls in a run."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        # Prefer LangChain's standardized usage_metadata on AIMessage when present.
        found_usage = False
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg else None
                if isinstance(usage, dict):
                    self.input_tokens += int(usage.get("input_tokens", 0))
                    self.output_tokens += int(usage.get("output_tokens", 0))
                    self.total_tokens += int(usage.get("total_tokens", 0))
                    found_usage = True

        if not found_usage and isinstance(response.llm_output, dict):
            token_usage = response.llm_output.get("token_usage") or {}
            self.input_tokens += int(token_usage.get("prompt_tokens", 0))
            self.output_tokens += int(token_usage.get("completion_tokens", 0))
            self.total_tokens += int(token_usage.get("total_tokens", 0))

    def to_dict(self) -> Dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


def run_pipeline(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Run AgentRAG end-to-end and return full evaluation telemetry.

    Returns:
        {
            "answer": str,
            "first_answer": str,
            "retrieved_contexts": list[str],
            "graded_contexts": list[str],
            "route": str,  # "vectorstore_and_web" or "web_search_fallback"
            "retries": int,
            "terminated_cleanly": bool,
            "node_latencies": dict[str, float],
            "tokens": {"input_tokens": int, "output_tokens": int, "total_tokens": int},
        }
    """
    target_model = model_name or os.getenv("EVAL_APP_MODEL", "openai/gpt-oss-20b")
    orig_get_llm = agent_mod.get_llm

    def _eval_get_llm():
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        return ChatGroq(model=target_model, api_key=api_key, temperature=0, timeout=30)

    agent_mod.get_llm = _eval_get_llm
    try:
        return _run_graph(question, chat_history)
    finally:
        agent_mod.get_llm = orig_get_llm


def _run_graph(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    history_text = ""
    if chat_history:
        recent = chat_history[-10:]
        history_text = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in recent
        )

    initial_state: AgentState = {
        "question": question,
        "chat_history": history_text,
        "hyde_query": "",
        "hyde_passage": "",
        "vectorstore_docs": [],
        "web_docs": [],
        "graded_docs": [],
        "generation": "",
        "retry_count": 0,
        "max_retries": 2,
        "reasoning_trace": [],
        "sources": [],
        "vectorstore_had_relevant": False,
        "answer_is_good": False,
    }

    graph = build_agent_graph()
    token_cb = _TokenUsageCallback()

    node_latencies: Dict[str, float] = {}
    retrieved_docs = []
    graded_docs = []
    answer = ""
    first_answer = ""
    retry_count = 0
    used_web_fallback = False
    terminated_cleanly = True

    # Measure wall-clock time between stream yields to get per-node latencies
    # without altering any node implementation in rag_pipeline/agent.py.
    last_ts = time.perf_counter()
    try:
        for event in graph.stream(
            initial_state,
            stream_mode="updates",
            config={"callbacks": [token_cb]},
        ):
            now = time.perf_counter()
            elapsed = round(now - last_ts, 4)
            last_ts = now

            for node_name, update in event.items():
                node_latencies[node_name] = round(
                    node_latencies.get(node_name, 0.0) + elapsed, 4
                )
                if not isinstance(update, dict):
                    continue

                if "vectorstore_docs" in update or "web_docs" in update:
                    retrieved_docs = (
                        update.get("vectorstore_docs", [])
                        + update.get("web_docs", [])
                    )
                if "graded_docs" in update:
                    graded_docs = update["graded_docs"]
                if node_name == "web_search_fallback":
                    used_web_fallback = True
                if "generation" in update:
                    answer = update["generation"]
                    if not first_answer:
                        first_answer = answer
                if "retry_count" in update:
                    retry_count = update["retry_count"]
    except Exception:
        terminated_cleanly = False
        raise

    # node_self_reflect increments retry_count on every pass (1 = first try, no retry).
    actual_retries = max(0, retry_count - 1)

    return {
        "answer": answer,
        "first_answer": first_answer,
        "retrieved_contexts": [d.page_content for d in retrieved_docs],
        "graded_contexts": [d.page_content for d in graded_docs],
        "route": "web_search_fallback" if used_web_fallback else "vectorstore_and_web",
        "retries": actual_retries,
        "terminated_cleanly": terminated_cleanly,
        "node_latencies": node_latencies,
        "tokens": token_cb.to_dict(),
    }

