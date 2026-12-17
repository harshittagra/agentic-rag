"""AgentRAG — Agentic Document Q&A with Streamlit.

A beautiful, interactive document Q&A system where an AI agent
autonomously decides when to retrieve, when to search the web,
and when to retry if the answer quality is poor.
"""

import os
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from rag_pipeline.agent import run_agent, get_llm
from rag_pipeline.retriever import add_documents_to_vectorstore, get_document_count, clear_vectorstore
from utils.document_loader import load_document, chunk_documents
from utils.cache import get_cache

# ══════════════════════════════════════════════════════════════════════
# Page configuration
# ══════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AgentRAG — Agentic Document Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════
# Custom CSS — premium dark glassmorphism theme
# ══════════════════════════════════════════════════════════════════════

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Global ────────────────────────────────────────────────── */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header banner ─────────────────────────────────────────── */
    .hero-banner {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .hero-banner h1 {
        background: linear-gradient(90deg, #a78bfa, #818cf8, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
    }
    .hero-banner p {
        color: #a5b4fc;
        font-size: 1rem;
        margin: 0;
        opacity: 0.85;
    }

    /* ── Feature pills ─────────────────────────────────────────── */
    .feature-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1rem;
    }
    .feature-pill {
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.3);
        color: #c4b5fd;
        padding: 0.3rem 0.75rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 500;
        backdrop-filter: blur(4px);
    }

    /* ── Chat messages ─────────────────────────────────────────── */
    .chat-user {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border: 1px solid rgba(129, 140, 248, 0.2);
        border-radius: 14px 14px 4px 14px;
        padding: 1rem 1.25rem;
        margin: 0.5rem 0;
        color: #e0e7ff;
    }
    .chat-agent {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 14px 14px 14px 4px;
        padding: 1rem 1.25rem;
        margin: 0.5rem 0;
        color: #e2e8f0;
        line-height: 1.65;
    }

    /* ── Source cards ───────────────────────────────────────────── */
    .source-card {
        background: rgba(30, 27, 75, 0.5);
        border: 1px solid rgba(129, 140, 248, 0.15);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin: 0.3rem 0;
        backdrop-filter: blur(8px);
    }
    .source-card .src-type {
        font-size: 0.7rem;
        color: #818cf8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .source-card .src-name {
        color: #c4b5fd;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .source-card .src-preview {
        color: #94a3b8;
        font-size: 0.78rem;
        margin-top: 0.3rem;
        line-height: 1.4;
    }

    /* ── Reasoning trace ───────────────────────────────────────── */
    .trace-step {
        background: rgba(15, 12, 41, 0.6);
        border-left: 3px solid #6366f1;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.82rem;
        color: #cbd5e1;
        line-height: 1.5;
    }

    /* ── Sidebar metrics ───────────────────────────────────────── */
    .metric-card {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        margin: 0.3rem 0;
    }
    .metric-card .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card .metric-label {
        color: #a5b4fc;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* ── Status badge ──────────────────────────────────────────── */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.35rem 0.8rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .status-ready {
        background: rgba(34, 197, 94, 0.15);
        border: 1px solid rgba(34, 197, 94, 0.3);
        color: #86efac;
    }
    .status-empty {
        background: rgba(250, 204, 21, 0.15);
        border: 1px solid rgba(250, 204, 21, 0.3);
        color: #fde047;
    }

    /* ── Hide default streamlit cruft ──────────────────────────── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════
# Session state initialisation
# ══════════════════════════════════════════════════════════════════════

if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_count" not in st.session_state:
    st.session_state.doc_count = get_document_count()

# ══════════════════════════════════════════════════════════════════════
# Sidebar — document upload & settings
# ══════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 📁 Document Manager")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, DOCX",
    )

    if uploaded_files:
        if st.button("📥 Process & Index Documents", use_container_width=True):
            with st.spinner("Processing documents..."):
                total_chunks = 0
                empty_files = []
                for f in uploaded_files:
                    docs = load_document(f)
                    chunks = chunk_documents(docs)
                    if not chunks:
                        empty_files.append(f.name)
                        continue
                    add_documents_to_vectorstore(chunks)
                    total_chunks += len(chunks)
                st.session_state.doc_count = get_document_count()
                get_cache().clear()  # Invalidate cache on new documents
            if empty_files:
                st.warning(
                    f"⚠️ No extractable text found in: **{', '.join(empty_files)}**. "
                    "Scanned/image-only PDFs require OCR before uploading."
                )
            st.success(
                f"✅ Indexed **{len(uploaded_files)}** file(s) → "
                f"**{total_chunks}** chunks"
            )

    st.markdown("---")

    # Metrics
    doc_count = st.session_state.doc_count
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{doc_count}</div>
            <div class="metric-label">Indexed Chunks</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if doc_count > 0:
        st.markdown(
            '<span class="status-badge status-ready">🟢 Knowledge base ready</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-badge status-empty">🟡 No documents — web search only</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Settings
    st.markdown("## ⚙️ Settings")
    groq_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Free at https://console.groq.com/keys",
    )
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    st.markdown("---")

    if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
        clear_vectorstore()
        st.session_state.doc_count = 0
        get_cache().clear()  # Invalidate cache on clear
        st.success("Knowledge base cleared.")

    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown(
        """
        <div style="text-align:center; color:#64748b; font-size:0.72rem;">
            Built with LangGraph · ChromaDB · Groq/Ollama<br>
            100% free & open source
        </div>
        """,
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════
# Main content — hero banner
# ══════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <div class="hero-banner">
        <h1>🧠 AgentRAG</h1>
        <p>Agentic Document Q&A — the AI decides when to retrieve, search the web, or retry.</p>
        <div class="feature-row">
            <span class="feature-pill">🔄 HyDE Rewriting</span>
            <span class="feature-pill">🔍 Multi-Source Retrieval</span>
            <span class="feature-pill">📋 Document Grading</span>
            <span class="feature-pill">🔁 Self-Reflection Loop</span>
            <span class="feature-pill">🌐 Auto Re-Routing</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════
# Chat history display
# ══════════════════════════════════════════════════════════════════════

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f'<div class="chat-user">🧑 {msg["content"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="chat-agent">🤖 {msg["content"]}</div>',
            unsafe_allow_html=True,
        )

        # Show reasoning trace
        if msg.get("reasoning_trace"):
            with st.expander("🔍 Agent Reasoning Trace", expanded=False):
                for step in msg["reasoning_trace"]:
                    st.markdown(
                        f'<div class="trace-step">{step}</div>',
                        unsafe_allow_html=True,
                    )

        # Show source citations
        if msg.get("sources"):
            with st.expander(f"📚 Sources ({len(msg['sources'])})", expanded=False):
                for src in msg["sources"]:
                    src_type = src.get("type", "unknown")
                    src_name = src.get("source", "Unknown")
                    preview = src.get("preview", "")
                    icon = "🌐" if src_type == "web_search" else "📄"
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="src-type">{icon} {src_type}</div>
                            <div class="src-name">{src_name}</div>
                            <div class="src-preview">{preview}...</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# ══════════════════════════════════════════════════════════════════════
# Chat input
# ══════════════════════════════════════════════════════════════════════

user_question = st.chat_input("Ask anything about your documents or the web...")

if user_question:
    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_question})
    st.markdown(
        f'<div class="chat-user">🧑 {user_question}</div>',
        unsafe_allow_html=True,
    )

    # Run the agent
    with st.spinner("🧠 Agent is thinking — retrieving, grading, generating..."):
        try:
            result = run_agent(user_question, chat_history=st.session_state.messages)
            answer = result["generation"]
            reasoning = result["reasoning_trace"]
            sources = result["sources"]
            retries = result["retry_count"]
        except Exception as e:
            answer = f"❌ **Error:** {str(e)}"
            reasoning = [f"⚠️ Agent encountered an error: {str(e)}"]
            sources = []
            retries = 0

    # Append agent message
    agent_msg = {
        "role": "agent",
        "content": answer,
        "reasoning_trace": reasoning,
        "sources": sources,
    }
    st.session_state.messages.append(agent_msg)

    # Render
    st.markdown(
        f'<div class="chat-agent">🤖 {answer}</div>',
        unsafe_allow_html=True,
    )

    if reasoning:
        with st.expander("🔍 Agent Reasoning Trace", expanded=True):
            for step in reasoning:
                st.markdown(
                    f'<div class="trace-step">{step}</div>',
                    unsafe_allow_html=True,
                )

    if sources:
        with st.expander(f"📚 Sources ({len(sources)})", expanded=True):
            for src in sources:
                src_type = src.get("type", "unknown")
                src_name = src.get("source", "Unknown")
                preview = src.get("preview", "")
                icon = "🌐" if src_type == "web_search" else "📄"
                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="src-type">{icon} {src_type}</div>
                        <div class="src-name">{src_name}</div>
                        <div class="src-preview">{preview}...</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if retries > 1:
        st.info(f"🔁 Agent refined its answer over **{retries}** attempt(s).")
