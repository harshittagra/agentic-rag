"""Agentic RAG orchestration using LangGraph.

This module defines the stateful agent graph that implements all eight
agentic features:

1. HyDE query rewriting
2. Multi-source parallel retrieval (ChromaDB + DuckDuckGo)
3. Batch LLM document grading (single call)
4. Self-reflection loop (up to 2 retries)
5. Auto re-routing (fallback to web search when vectorstore fails)
6. Conversation memory (follow-up questions)
7. Semantic caching (skip pipeline for repeated questions)
8. Cost-optimized grading (batch mode)
"""

import operator
import os
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, StateGraph

from rag_pipeline.generator import generate_answer, self_reflect
from rag_pipeline.grader import grade_documents
from rag_pipeline.retriever import multi_source_retrieve, search_web
from rag_pipeline.rewriter import rewrite_query_with_hyde


# ══════════════════════════════════════════════════════════════════════
# State definition
# ══════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    """Typed state that flows through every node in the graph."""

    question: str                          # original user question
    chat_history: str                      # formatted previous Q&A for context
    hyde_query: str                        # enhanced query after HyDE
    hyde_passage: str                      # the hypothetical answer text
    vectorstore_docs: List[Document]       # docs from ChromaDB
    web_docs: List[Document]              # docs from DuckDuckGo
    graded_docs: List[Document]           # docs that passed grading
    generation: str                        # final generated answer
    retry_count: int                       # current retry iteration
    max_retries: int                       # cap (default 2)
    reasoning_trace: Annotated[List[str], operator.add]  # accumulates
    sources: List[Dict[str, str]]         # citation metadata
    vectorstore_had_relevant: bool         # did ChromaDB have good docs?
    answer_is_good: bool                   # self-reflection verdict


# ══════════════════════════════════════════════════════════════════════
# LLM factory
# ══════════════════════════════════════════════════════════════════════

def get_llm(role: str = "generate") -> BaseChatModel:
    """Instantiate the Groq LLM using hybrid per-role routing.

    - Fast control roles (hyde, grade, reflect) use openai/gpt-oss-20b (~1.0s/call).
    - Final answer generation uses qwen/qwen3.8-27b (highest quality & injection safety).
    """
    from langchain_groq import ChatGroq

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys"
        )

    fast_model = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
    gen_model = os.getenv("GROQ_GEN_MODEL", "qwen/qwen3.8-27b")
    model_name = fast_model if role in ("hyde", "grade", "reflect") else gen_model

    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=0,
        max_retries=3,
        timeout=30,
    )


# ══════════════════════════════════════════════════════════════════════
# Graph node functions
# ══════════════════════════════════════════════════════════════════════

def node_hyde_rewrite(state: AgentState) -> Dict[str, Any]:
    """Node 1 — HyDE query rewriting."""
    llm = get_llm(role="hyde")
    question = state["question"]
    retry = state.get("retry_count", 0)

    trace_prefix = f"[Attempt {retry + 1}] " if retry > 0 else ""
    enhanced_query, hyde_passage = rewrite_query_with_hyde(llm, question)

    return {
        "hyde_query": enhanced_query,
        "hyde_passage": hyde_passage,
        "reasoning_trace": [
            f"{trace_prefix}🔄 **HyDE Rewriting** — Generated hypothetical passage:\n"
            f"_{hyde_passage[:200]}{'...' if len(hyde_passage) > 200 else ''}_"
        ],
    }


def node_retrieve(state: AgentState) -> Dict[str, Any]:
    """Node 2 — Multi-source parallel retrieval."""
    query = state.get("hyde_query", state["question"])
    vs_docs, web_docs = multi_source_retrieve(query, k=5)

    return {
        "vectorstore_docs": vs_docs,
        "web_docs": web_docs,
        "reasoning_trace": [
            f"🔍 **Multi-Source Retrieval** — "
            f"ChromaDB: {len(vs_docs)} docs | Web: {len(web_docs)} docs"
        ],
    }


def node_grade(state: AgentState) -> Dict[str, Any]:
    """Node 3 — LLM grades each retrieved document."""
    llm = get_llm(role="grade")
    question = state["question"]

    all_docs = state.get("vectorstore_docs", []) + state.get("web_docs", [])
    if not all_docs:
        return {
            "graded_docs": [],
            "vectorstore_had_relevant": False,
            "reasoning_trace": [
                "📋 **Document Grading** — No documents to grade."
            ],
            "sources": [],
        }

    relevant, irrelevant, details = grade_documents(llm, question, all_docs)

    # Check whether any vectorstore docs survived grading
    vs_relevant = any(
        d.metadata.get("source_type") == "vectorstore" for d in relevant
    )

    # Build a compact trace
    detail_lines = "\n".join(
        f"  • {d['type']}: {d['source'][:60]} → {d['verdict']}"
        for d in details
    )
    sources = [
        {
            "source": d.metadata.get("source", "unknown"),
            "type": d.metadata.get("source_type", "unknown"),
            "preview": d.page_content[:150],
        }
        for d in relevant
    ]

    return {
        "graded_docs": relevant,
        "vectorstore_had_relevant": vs_relevant,
        "reasoning_trace": [
            f"📋 **Document Grading** — "
            f"{len(relevant)} relevant, {len(irrelevant)} filtered out\n"
            f"{detail_lines}"
        ],
        "sources": sources,
    }


def node_web_search_fallback(state: AgentState) -> Dict[str, Any]:
    """Node 4 — Full web search fallback (auto re-routing)."""
    question = state["question"]
    web_results = search_web(question, max_results=8)

    # Replace graded docs with fresh web results (no re-grading needed)
    sources = [
        {
            "source": d.metadata.get("source", "unknown"),
            "type": "web_search",
            "preview": d.page_content[:150],
        }
        for d in web_results
    ]

    return {
        "graded_docs": web_results,
        "reasoning_trace": [
            f"🌐 **Auto Re-Routing** — ChromaDB had no relevant docs. "
            f"Switched to full web search → {len(web_results)} results"
        ],
        "sources": sources,
    }


def node_generate(state: AgentState) -> Dict[str, Any]:
    """Node 5 — Generate an answer from graded documents (with chat history)."""
    llm = get_llm(role="generate")
    question = state["question"]
    chat_history = state.get("chat_history", "")
    docs = state.get("graded_docs", [])

    answer = generate_answer(llm, question, docs, chat_history=chat_history)

    return {
        "generation": answer,
        "reasoning_trace": [
            f"💡 **Answer Generated** — {len(answer)} chars from {len(docs)} source(s)"
        ],
    }


def node_self_reflect(state: AgentState) -> Dict[str, Any]:
    """Node 6 — Self-reflection: does the answer address the question?"""
    llm = get_llm(role="reflect")
    question = state["question"]
    answer = state.get("generation", "")
    retry_count = state.get("retry_count", 0)

    is_good = self_reflect(llm, question, answer)

    if is_good:
        trace_msg = "✅ **Self-Reflection** — Answer quality: GOOD. Finalising."
    else:
        remaining = state.get("max_retries", 2) - retry_count - 1
        if remaining > 0:
            trace_msg = (
                f"⚠️ **Self-Reflection** — Answer quality: POOR. "
                f"Retrying ({remaining} attempt(s) left)."
            )
        else:
            trace_msg = (
                "⚠️ **Self-Reflection** — Answer quality: POOR. "
                "Max retries reached — returning best effort."
            )

    return {
        "answer_is_good": is_good,
        "retry_count": retry_count + 1,
        "reasoning_trace": [trace_msg],
    }


# ══════════════════════════════════════════════════════════════════════
# Conditional edge functions
# ══════════════════════════════════════════════════════════════════════

def route_after_grading(state: AgentState) -> str:
    """After grading, decide: generate or fallback to web search?"""
    graded = state.get("graded_docs", [])
    vs_relevant = state.get("vectorstore_had_relevant", False)

    if not graded or not vs_relevant:
        return "web_search_fallback"
    return "generate"


def route_after_reflection(state: AgentState) -> str:
    """After self-reflection, decide: finish or retry?"""
    is_good = state.get("answer_is_good", True)
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    if is_good or retry_count >= max_retries:
        return "finish"
    return "retry"


# ══════════════════════════════════════════════════════════════════════
# Graph construction
# ══════════════════════════════════════════════════════════════════════

def build_agent_graph() -> StateGraph:
    """Build and compile the LangGraph agent workflow.

    Flow:
        START → hyde_rewrite → retrieve → grade
                                            ├─ (has relevant docs) → generate
                                            └─ (no relevant docs)  → web_search_fallback → generate
                                                                       generate → self_reflect
                                                                                    ├─ (good)    → END
                                                                                    ├─ (retry)   → hyde_rewrite
                                                                                    └─ (max)     → END
    """
    workflow = StateGraph(AgentState)

    # ── Register nodes ────────────────────────────────────────────────
    workflow.add_node("hyde_rewrite", node_hyde_rewrite)
    workflow.add_node("retrieve", node_retrieve)
    workflow.add_node("grade", node_grade)
    workflow.add_node("web_search_fallback", node_web_search_fallback)
    workflow.add_node("generate", node_generate)
    workflow.add_node("self_reflect", node_self_reflect)

    # ── Edges ─────────────────────────────────────────────────────────
    workflow.set_entry_point("hyde_rewrite")
    workflow.add_edge("hyde_rewrite", "retrieve")
    workflow.add_edge("retrieve", "grade")

    # Conditional: after grading
    workflow.add_conditional_edges(
        "grade",
        route_after_grading,
        {
            "generate": "generate",
            "web_search_fallback": "web_search_fallback",
        },
    )
    workflow.add_edge("web_search_fallback", "generate")
    workflow.add_edge("generate", "self_reflect")

    # Conditional: after self-reflection
    workflow.add_conditional_edges(
        "self_reflect",
        route_after_reflection,
        {
            "finish": END,
            "retry": "hyde_rewrite",
        },
    )

    return workflow.compile()


# ══════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════

def run_agent(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Run the full agentic RAG pipeline on a question.

    Args:
        question: The user's question.
        chat_history: Optional list of {"role": ..., "content": ...} dicts
                      from previous conversation turns.

    Returns a dict with keys:
        - generation: the final answer string
        - reasoning_trace: list of trace strings
        - sources: list of source citation dicts
        - retry_count: how many attempts were made
        - from_cache: whether the result came from semantic cache
    """
    from utils.cache import get_cache

    cache = get_cache()

    # ── Check semantic cache first ────────────────────────────────
    cached_result, similarity = cache.lookup(question)
    if cached_result is not None:
        # Prepend a cache-hit trace entry
        cached_result["reasoning_trace"] = [
            f"⚡ **Cache Hit** — Found similar cached question "
            f"(similarity: {similarity:.1%}). Returning instant answer."
        ] + cached_result.get("reasoning_trace", [])
        cached_result["from_cache"] = True
        return cached_result

    # ── Format chat history for the generation prompt ─────────────
    history_text = ""
    if chat_history:
        history_parts = []
        # Keep last 5 exchanges to stay within context window
        recent = chat_history[-10:]  # 10 messages = 5 Q&A pairs
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            history_parts.append(f"{role}: {msg['content']}")
        history_text = "\n".join(history_parts)

    # ── Run the full agent pipeline ───────────────────────────────
    graph = build_agent_graph()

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

    final_state = graph.invoke(initial_state)

    result = {
        "generation": final_state.get("generation", "Unable to generate an answer."),
        "reasoning_trace": final_state.get("reasoning_trace", []),
        "sources": final_state.get("sources", []),
        "retry_count": final_state.get("retry_count", 0),
        "from_cache": False,
    }

    # ── Store in cache for future lookups ──────────────────────────
    cache.store(question, result)

    return result
