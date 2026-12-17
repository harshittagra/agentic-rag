"""Document loading and chunking utilities.

Supports PDF, TXT, and DOCX files. Documents are split into
overlapping chunks for optimal retrieval performance.
"""

import os
import tempfile
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_document(uploaded_file) -> List[Document]:
    """Load documents from a Streamlit UploadedFile object.

    Args:
        uploaded_file: A Streamlit UploadedFile with .name and .getbuffer().

    Returns:
        List of LangChain Document objects with page_content and metadata.

    Raises:
        ValueError: If the file extension is not supported.
    """
    file_name = uploaded_file.name
    suffix = os.path.splitext(file_name)[1].lower()

    # Write to a temp file so loaders can read from disk
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(tmp_path)
        elif suffix == ".txt":
            from langchain_community.document_loaders import TextLoader
            loader = TextLoader(tmp_path, encoding="utf-8")
        elif suffix in (".docx", ".doc"):
            from langchain_community.document_loaders import Docx2txtLoader
            loader = Docx2txtLoader(tmp_path)
        else:
            raise ValueError(
                f"Unsupported file type: '{suffix}'. "
                "Supported formats: .pdf, .txt, .docx"
            )

        documents = loader.load()

        # Inject the original filename into metadata
        for doc in documents:
            doc.metadata["source"] = file_name

    finally:
        os.unlink(tmp_path)

    return documents


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 80,
) -> List[Document]:
    """Split documents into overlapping chunks for embedding.

    Uses 800/80 (proven in Phase 3 evals to keep markdown tables intact) and
    drops tiny (<40 char) orphan header chunks when multiple chunks exist.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    if len(chunks) > 1:
        chunks = [c for c in chunks if len(c.page_content.strip()) >= 40]
    return chunks
