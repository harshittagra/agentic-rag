"""Lightweight threaded HTTP wrapper for Locust concurrency testing.

Exposes POST /query -> pipeline_adapter.run_pipeline() against an isolated
temp ChromaDB, logging every request to evals/results/traces.jsonl.
"""

import json
import os
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psutil
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.pop("OPENAI_API_KEY", None)

import rag_pipeline.agent as agent_mod  # noqa: E402
import rag_pipeline.retriever as retriever_mod  # noqa: E402
from langchain_groq import ChatGroq  # noqa: E402
from evals import config  # noqa: E402
from evals.pipeline_adapter import _run_graph  # noqa: E402
from evals.tracing import log_trace  # noqa: E402

DOCS_DIR = config.DATASETS_DIR / "docs"
EVAL_APP_MODEL = os.getenv("EVAL_APP_MODEL", "allam-2-7b")


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/query":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        q = body.get("question", "What is JWST's mirror diameter?")
        rss = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()
        try:
            out = _run_graph(q)
            lat = time.perf_counter() - t0
            log_trace(q, result=out, total_latency_s=lat, rss_mb=rss)
            resp = json.dumps({"ok": True, "latency_s": lat, "tokens": out["tokens"]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(resp)
        except Exception as exc:
            lat = time.perf_counter() - t0
            log_trace(q, total_latency_s=lat, rss_mb=rss, error=str(exc))
            code = 429 if ("429" in str(exc) or "rate_limit" in str(exc).lower()) else 500
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": False, "error": str(exc)[:200]}).encode("utf-8"))

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    port = int(os.getenv("OPS_SERVER_PORT", "8787"))
    orig_dir = retriever_mod.CHROMA_PERSIST_DIR
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " ", ""]
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        retriever_mod.CHROMA_PERSIST_DIR = tmp_dir
        try:
            docs = []
            for p in sorted(DOCS_DIR.glob("*.txt")):
                for c in splitter.split_text(p.read_text(encoding="utf-8")):
                    docs.append(Document(page_content=c, metadata={"source": p.name}))
            retriever_mod.add_documents_to_vectorstore(docs)
            # Pin get_llm once at server startup so concurrent threads never race on monkey-patching.
            agent_mod.get_llm = lambda: ChatGroq(
                model=EVAL_APP_MODEL,
                api_key=os.getenv("GROQ_API_KEY", "").strip(),
                temperature=0,
                timeout=30,
            )
            server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
            print(f"Ops server listening on http://127.0.0.1:{port} (model={EVAL_APP_MODEL})", flush=True)
            server.serve_forever()
        finally:
            retriever_mod.CHROMA_PERSIST_DIR = orig_dir


if __name__ == "__main__":
    main()
