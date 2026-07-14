"""LLM-based document relevance grader (batch mode).

All retrieved documents are graded in a SINGLE LLM call instead of
one call per document. This reduces API calls from N to 1, cutting
grading latency by ~80% and saving tokens.
"""

from typing import Dict, List, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

BATCH_GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict document relevance grader. You will be given a user "
            "question and multiple retrieved documents (numbered). For EACH document, "
            "decide whether it contains information that is **directly useful** for "
            "answering the question.\n\n"
            "Respond with ONLY a comma-separated list of verdicts in order.\n"
            "Each verdict must be exactly \"relevant\" or \"irrelevant\".\n"
            "Example for 4 documents: relevant,irrelevant,relevant,relevant\n\n"
            "Do NOT add any explanation, numbering, or extra text.",
        ),
        (
            "human",
            "Question: {question}\n\n"
            "{documents_text}\n\n"
            "Verdicts (comma-separated, one per document):",
        ),
    ]
)


def _format_documents_for_grading(documents: List[Document]) -> str:
    """Format documents into a numbered list for the batch prompt."""
    parts = []
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("source", "unknown")
        preview = doc.page_content[:500]  # Limit each doc to save tokens
        parts.append(f"[Document {i}] (Source: {source})\n{preview}")
    return "\n\n---\n\n".join(parts)


def _parse_batch_verdicts(response_text: str, num_docs: int) -> List[bool]:
    """Parse the comma-separated verdicts from the LLM response.

    Handles messy LLM output gracefully — if parsing fails for a
    document, defaults to True (keep it).
    """
    # Clean up the response
    cleaned = response_text.strip().lower()
    # Split by comma, handling various separators the LLM might use
    parts = [p.strip().strip(".-) ") for p in cleaned.replace("\n", ",").split(",")]
    # Remove empty parts
    parts = [p for p in parts if p]

    verdicts = []
    for i in range(num_docs):
        if i < len(parts):
            verdicts.append("relevant" in parts[i])
        else:
            # If LLM returned fewer verdicts than docs, default to keeping
            verdicts.append(True)

    return verdicts


def grade_documents(
    llm: BaseChatModel,
    question: str,
    documents: List[Document],
) -> Tuple[List[Document], List[Document], List[Dict]]:
    """Grade all documents in a SINGLE LLM call (batch mode).

    Returns:
        (relevant_docs, irrelevant_docs, grade_details)
    """
    if not documents:
        return [], [], []

    # Format all docs into one prompt
    documents_text = _format_documents_for_grading(documents)
    chain = BATCH_GRADER_PROMPT | llm

    try:
        response = chain.invoke(
            {"question": question, "documents_text": documents_text}
        )
        verdicts = _parse_batch_verdicts(response.content, len(documents))
    except Exception:
        # If batch grading fails entirely, keep all documents (conservative)
        verdicts = [True] * len(documents)

    # Partition into relevant / irrelevant
    relevant: List[Document] = []
    irrelevant: List[Document] = []
    details: List[Dict] = []

    for doc, is_relevant in zip(documents, verdicts):
        source = doc.metadata.get("source", "unknown")
        source_type = doc.metadata.get("source_type", "unknown")

        if is_relevant:
            relevant.append(doc)
            details.append(
                {"source": source, "type": source_type, "verdict": "✅ Relevant"}
            )
        else:
            irrelevant.append(doc)
            details.append(
                {"source": source, "type": source_type, "verdict": "❌ Irrelevant"}
            )

    return relevant, irrelevant, details
