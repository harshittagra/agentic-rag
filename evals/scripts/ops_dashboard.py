"""Phase 8: Ops Dashboard (Markdown generator + Streamlit viewer).

Run as CLI to generate evals/results/ops_dashboard.md:
    python -m evals.scripts.ops_dashboard

Or view interactively in Streamlit:
    streamlit run evals/scripts/ops_dashboard.py
"""

import json
import os
import sys
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evals import config  # noqa: E402

SEQ_PATH = config.RESULTS_DIR / "ops_sequential.json"
INGEST_PATH = config.RESULTS_DIR / "ops_ingestion.csv"
OUT_MD = config.RESULTS_DIR / "ops_dashboard.md"


def _load_locust_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for users in (5, 10, 20):
        p = config.RESULTS_DIR / f"locust_{users}u_stats.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        agg = df[df["Name"] == "Aggregated"].iloc[0]
        reqs = int(agg["Request Count"])
        fails = int(agg["Failure Count"])
        rows.append(
            {
                "concurrent_users": users,
                "requests": reqs,
                "failures": fails,
                "failure_rate": round(fails / reqs, 4) if reqs else 0.0,
                "p50_ms": int(agg["50%"]),
                "p95_ms": int(agg["95%"]),
                "rps": round(float(agg["Requests/s"]), 2),
            }
        )
    return rows


def build_markdown_dashboard() -> str:
    seq = json.loads(SEQ_PATH.read_text(encoding="utf-8"))
    ingest_df = pd.read_csv(INGEST_PATH)
    locust_df = pd.DataFrame(_load_locust_rows())

    node_rows = [
        {"node": k, "p50_s": v["p50_s"], "p95_s": v["p95_s"]}
        for k, v in seq.get("per_node_latency", {}).items()
    ]
    node_df = pd.DataFrame(node_rows)

    md = [
        "# AgentRAG Operations Dashboard (Phase 8)",
        "",
        f"- **Model tested:** `{seq.get('app_model')}` | **Queries:** `{seq.get('queries_run')}`",
        f"- **E2E Latency:** p50 = `{seq['e2e_latency']['p50_s']}s`, p95 = `{seq['e2e_latency']['p95_s']}s`",
        f"- **Tokens / Query (no retry):** `{seq.get('tokens_no_retry_mean')}` | **Error Rate:** `{seq.get('error_rate')}`",
        f"- **Peak Process RSS:** `{seq.get('peak_rss_mb')} MB` (query) / `{ingest_df['rss_after_mb'].max()} MB` (200 KB ingest)",
        "",
        "## Per-Node Latency",
        node_df.to_markdown(index=False),
        "",
        "## Ingestion Time & Memory by Document Size",
        ingest_df.to_markdown(index=False),
        "",
        "## Concurrency (Locust — 15s runs, Groq Free Tier)",
        locust_df.to_markdown(index=False),
        "",
        "## Hugging Face Spaces Free CPU Tier Notes",
        "- Free tier provides **2 vCPU, 16 GB RAM** (ephemeral disk unless persistent storage is attached).",
        "- Peak measured RSS (`~787 MB`) fits comfortably inside 16 GB RAM, and `all-MiniLM-L6-v2` + ChromaDB ingest 200 KB (458 chunks) in `1.40s` after cold model load (`8.13s`).",
        "- **Real bottleneck:** Groq free-tier TPM (`6,000–8,000 TPM`), NOT HF CPU — at 10–20 concurrent users, Groq returns `429 Too Many Requests` (`100%` failure rate without queueing/caching).",
    ]
    text = "\n".join(md) + "\n"
    OUT_MD.write_text(text, encoding="utf-8")
    return text


def _render_streamlit() -> None:
    import streamlit as st

    st.set_page_config(page_title="AgentRAG Ops Dashboard", layout="wide")
    st.title("AgentRAG Operations Dashboard")
    seq = json.loads(SEQ_PATH.read_text(encoding="utf-8"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("E2E p50", f"{seq['e2e_latency']['p50_s']}s")
    c2.metric("E2E p95", f"{seq['e2e_latency']['p95_s']}s")
    c3.metric("Avg Tokens", f"{seq['tokens_no_retry_mean']}")
    c4.metric("Peak RSS", f"{seq['peak_rss_mb']} MB")
    st.subheader("Per-Node Latency")
    st.dataframe(pd.DataFrame([{"node": k, **v} for k, v in seq["per_node_latency"].items()]))
    st.subheader("Ingestion by Document Size")
    st.dataframe(pd.read_csv(INGEST_PATH))
    st.subheader("Locust Concurrency (5 / 10 / 20 Users)")
    st.dataframe(pd.DataFrame(_load_locust_rows()))


if __name__ == "__main__":
    if os.environ.get("STREAMLIT_SERVER_PORT") or "streamlit" in sys.modules:
        _render_streamlit()
    else:
        print(build_markdown_dashboard())
