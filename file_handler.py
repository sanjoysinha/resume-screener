"""
file_handler.py
---------------
Validates file types and extracts raw text from PDF and DOCX resumes.
Only .pdf and .docx are accepted — everything else raises FileTypeError.
"""

import os
import pathlib
import pdfplumber
import docx

from config import ALLOWED_EXTENSIONS


class FileTypeError(Exception):
    """Raised when an unsupported file type is supplied."""


def validate_file(file_path: str) -> pathlib.Path:
    """Return a resolved Path if the file is valid; raise otherwise."""
    path = pathlib.Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise FileTypeError(
            f"'{ext}' is not supported. Allowed types: "
            + ", ".join(sorted(ALLOWED_EXTENSIONS))
        )
    return path


# ── PDF ──────────────────────────────────────────────────────────────────────

def _extract_pdf(path: pathlib.Path) -> str:
    """Extract text page-by-page from a PDF using pdfplumber."""
    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text(x_tolerance=2, y_tolerance=2)
            if text:
                pages.append(text.strip())
    if not pages:
        raise ValueError(f"No extractable text found in PDF: {path.name}")
    return "\n\n".join(pages)


# ── DOCX ─────────────────────────────────────────────────────────────────────

def _extract_docx(path: pathlib.Path) -> str:
    """Extract text from a .docx file, including tables."""
    doc = docx.Document(str(path))
    blocks = []

    for element in doc.element.body:
        tag = element.tag.split("}")[-1]  # strip namespace

        if tag == "p":
            # Regular paragraph
            para = docx.text.paragraph.Paragraph(element, doc)
            text = para.text.strip()
            if text:
                blocks.append(text)

        elif tag == "tbl":
            # Table — flatten rows into pipe-separated text
            table = docx.table.Table(element, doc)
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    blocks.append(" | ".join(cells))

    if not blocks:
        raise ValueError(f"No extractable text found in DOCX: {path.name}")
    return "\n".join(blocks)


# ── Public API ────────────────────────────────────────────────────────────────

def extract_text(file_path: str) -> str:
    """
    Validate file type and extract raw text.

    Parameters
    ----------
    file_path : str
        Absolute or relative path to a .pdf or .docx resume.

    Returns
    -------
    str
        Cleaned raw text of the document.

    Raises
    ------
    FileNotFoundError  – file does not exist
    FileTypeError      – extension not in ALLOWED_EXTENSIONS
    ValueError         – document has no extractable text
    """
    path = validate_file(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return _extract_pdf(path)
    elif ext == ".docx":
        return _extract_docx(path)
