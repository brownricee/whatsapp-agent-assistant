"""PDFs for tests: real UT syllabi (private, gitignored) and small built ones."""

from pathlib import Path

import pymupdf
import pytest

PDF_ENCRYPT_AES_256 = 5  # pymupdf.PDF_ENCRYPT_AES_256; not in every version's type information
# Gitignored, so course material stays off GitHub. Copy the syllabi here to run their tests.
SYLLABI = Path(__file__).parent.parent / "private" / "fixtures" / "syllabi"


def syllabus_bytes(name: str) -> bytes:
    """A real syllabus's bytes; the test skips (in CI too) when it isn't present locally."""
    path = SYLLABI / name
    if not path.is_file():
        pytest.skip(f"private syllabus {name} not found in private/fixtures/syllabi")
    return path.read_bytes()


def text_pdf(pages: list[str]) -> bytes:
    """A PDF whose pages carry the given text (a text layer, body-sized)."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
    return bytes(doc.tobytes())


def scanned_pdf(page_count: int = 2) -> bytes:
    """Pages that hold only a picture, so there is no text layer."""
    doc = pymupdf.open()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pixmap.clear_with(255)
    for _ in range(page_count):
        doc.new_page().insert_image(pymupdf.Rect(50, 50, 300, 300), pixmap=pixmap)
    return bytes(doc.tobytes())


def encrypted_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "CS 429 syllabus, Fall 2026")
    return bytes(doc.tobytes(encryption=PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner"))
