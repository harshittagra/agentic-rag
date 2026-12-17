"""Lightweight structured JSONL tracing for AgentRAG operations.

Writes one JSON object per pipeline execution to evals/results/traces.jsonl
with zero external server dependencies (Langfuse/Phoenix-free, HF CPU safe).
"""

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from evals import config

DEFAULT_TRACE_PATH = config.RESULTS_DIR / "traces.jsonl"
_LOCK = threading.Lock()


def log_trace(
    question: str,
    result: Optional[Dict[str, Any]] = None,
    total_latency_s: float = 0.0,
    rss_mb: float = 0.0,
    error: Optional[str] = None,
    trace_path: Path = DEFAULT_TRACE_PATH,
) -> Dict[str, Any]:
    """Append a structured JSON trace event thread-safely."""
    is_rate_limit = bool(error and ("429" in error or "rate_limit" in error.lower()))
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "trace_id": uuid.uuid4().hex[:12],
        "question": question[:120],
        "route": result.get("route") if result else None,
        "retries": result.get("retries") if result else None,
        "node_latencies": result.get("node_latencies") if result else {},
        "total_latency_s": round(total_latency_s, 4),
        "tokens": result.get("tokens") if result else {},
        "rss_mb": round(rss_mb, 2),
        "ok": error is None,
        "rate_limited": is_rate_limit,
        "error": error[:200] if error else None,
    }
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    return record
