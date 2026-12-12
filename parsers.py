"""Document text extraction for PDF (PyMuPDF), DOCX (python-docx), and TXT files."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union


@dataclass(frozen=True)
class ResumeDocument:
    """Normalized raw resume payload ready for extraction and caching."""

    filename: str
    raw_text: str
    content_hash: str


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def compute_text_hash(text: str) -> str:
    """Compute a stable SHA-256 hash over normalized text."""
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_text_from_pdf_bytes(data: bytes) -> str:
    """Extract text from PDF bytes using PyMuPDF (fitz)."""
    import fitz  # PyMuPDF

    pages = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            page_text = page.get_text("text").strip()
            if page_text:
                pages.append(page_text)
    return "\n\n".join(pages).strip()


def extract_text_from_docx_bytes(data: bytes) -> str:
    """Extract text from DOCX paragraphs and tables using python-docx."""
    from docx import Document

    document = Document(io.BytesIO(data))
    chunks = []

    for para in document.paragraphs:
        txt = para.text.strip()
        if txt:
            chunks.append(txt)

    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                chunks.append(" | ".join(row_cells))

    return "\n".join(chunks).strip()


def extract_text_from_txt_bytes(data: bytes) -> str:
    """Decode plain text bytes with UTF-8 / Latin-1 fallback."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace").strip()


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Extract raw text from uploaded file bytes based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf_bytes(data)
    if ext == ".docx":
        return extract_text_from_docx_bytes(data)
    if ext == ".txt":
        return extract_text_from_txt_bytes(data)
    raise ValueError(
        f"Unsupported file format '{ext}' for '{filename}'. "
        f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def load_resume_document(source: Union[Path, str, Tuple[str, bytes]]) -> ResumeDocument:
    """Load a resume from a file path or (filename, bytes) tuple."""
    if isinstance(source, tuple):
        filename, data = source
    else:
        path = Path(source)
        filename = path.name
        data = path.read_bytes()

    raw_text = extract_text_from_bytes(filename, data)
    if not raw_text:
        raise ValueError(f"No readable text could be extracted from '{filename}'.")

    return ResumeDocument(
        filename=filename,
        raw_text=raw_text,
        content_hash=compute_text_hash(raw_text),
    )


def load_jd_text(source: Union[Path, str, Tuple[str, bytes]]) -> str:
    """Load Job Description text from a file path, (filename, bytes), or raw text."""
    if isinstance(source, tuple):
        filename, data = source
        return extract_text_from_bytes(filename, data)
    path = Path(source)
    if path.exists() and path.is_file():
        return extract_text_from_bytes(path.name, path.read_bytes())
    return str(source).strip()
