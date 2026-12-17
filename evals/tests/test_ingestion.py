"""Phase 6: Ingestion quality tests for PDF, DOCX, TXT, tables, and scanned pages.

Tests utils/document_loader.py (load_document, chunk_documents) directly
without calling any external APIs.
"""

import io
import os
import sys

import docx
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.document_loader import chunk_documents, load_document  # noqa: E402


class _MockUploadedFile:
    """Minimal stand-in for Streamlit's UploadedFile (.name and .getbuffer())."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getbuffer(self) -> memoryview:
        return memoryview(self._data)


def _build_minimal_pdf(text: str = "") -> bytes:
    """Build a valid single-page PDF in pure Python (text='' simulates a scanned page)."""
    stream_body = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
    stream_bytes = stream_body.encode("latin-1")

    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        (
            f"4 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream endobj\n"
        ),
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return buf.getvalue()


def test_txt_loading_and_chunk_integrity():
    sample = (
        "Section 1: Overview.\n" + ("AgentRAG uses LangGraph for orchestration. " * 20) + "\n\n"
        "Section 2: Caching.\n" + ("Semantic caching reuses similar queries. " * 20)
    )
    uf = _MockUploadedFile("sample_notes.txt", sample.encode("utf-8"))
    docs = load_document(uf)
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "sample_notes.txt"

    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=50)
    assert len(chunks) >= 3
    assert all(len(c.page_content.strip()) > 0 for c in chunks)
    assert sum(len(c.page_content.strip()) >= 40 for c in chunks) >= 2
    assert all(c.metadata["source"] == "sample_notes.txt" for c in chunks)


def test_docx_loading_and_table_extraction():
    document = docx.Document()
    document.add_heading("JWST Comparison", level=1)
    document.add_paragraph("JWST orbits the Sun-Earth L2 point.")
    table = document.add_table(rows=2, cols=3)
    headers = ["Metric", "Hubble", "JWST"]
    values = ["Mirror", "2.4m", "6.5m"]
    for j, h in enumerate(headers):
        table.rows[0].cells[j].text = h
    for j, v in enumerate(values):
        table.rows[1].cells[j].text = v

    bio = io.BytesIO()
    document.save(bio)
    uf = _MockUploadedFile("jwst_table.docx", bio.getvalue())
    docs = load_document(uf)
    assert len(docs) >= 1
    full_text = "\n".join(d.page_content for d in docs)
    assert "Sun-Earth L2" in full_text
    assert "6.5m" in full_text
    assert docs[0].metadata["source"] == "jwst_table.docx"

    chunks = chunk_documents(docs)
    assert len(chunks) >= 1


def test_pdf_text_extraction():
    pdf_bytes = _build_minimal_pdf("JWST mirror diameter is 6.5 meters.")
    uf = _MockUploadedFile("jwst_text.pdf", pdf_bytes)
    docs = load_document(uf)
    assert len(docs) == 1
    assert "6.5 meters" in docs[0].page_content
    assert docs[0].metadata["source"] == "jwst_text.pdf"


def test_pdf_scanned_page_returns_empty_text():
    """Scanned/image-only PDFs have no text layer; PyPDFLoader has no OCR fallback."""
    scanned_pdf = _build_minimal_pdf(text="")
    uf = _MockUploadedFile("scanned_page.pdf", scanned_pdf)
    docs = load_document(uf)
    assert len(docs) == 1
    assert docs[0].page_content.strip() == ""
    chunks = chunk_documents(docs)
    # Empty scanned page yields 0 usable chunks (known limitation: no OCR).
    assert chunks == []


def test_unsupported_extension_raises():
    uf = _MockUploadedFile("data.csv", b"a,b\n1,2\n")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(uf)
