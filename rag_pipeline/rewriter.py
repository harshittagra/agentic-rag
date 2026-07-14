"""HyDE (Hypothetical Document Embeddings) query rewriting.

Before retrieving, the LLM generates a *hypothetical* answer passage.
This synthetic passage is concatenated with the original question to
form a richer embedding query, dramatically improving recall.
"""

from typing import Tuple

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseChatModel

HYDE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a knowledgeable assistant. Given a user question, write a "
            "short paragraph (3-5 sentences) that would serve as an ideal answer. "
            "This passage will be used as a search query to find real documents. "
            "Write ONLY the hypothetical answer — no preamble, no caveats.",
        ),
        ("human", "Question: {question}\n\nHypothetical answer:"),
    ]
)


def rewrite_query_with_hyde(
    llm: BaseChatModel, question: str
) -> Tuple[str, str]:
    """Generate a hypothetical answer and build an enhanced search query.

    Args:
        llm: The language model to use.
        question: The user's original question.

    Returns:
        (enhanced_query, hyde_passage)
        - enhanced_query: original question + hypothetical passage
        - hyde_passage: the raw hypothetical passage (for the reasoning trace)
    """
    chain = HYDE_PROMPT | llm
    response = chain.invoke({"question": question})
    hyde_passage = response.content.strip()

    # Combine for richer embedding similarity
    enhanced_query = f"{question} {hyde_passage}"
    return enhanced_query, hyde_passage
