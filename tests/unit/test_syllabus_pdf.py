"""The syllabus text step: PDF bytes to cleaned pages, on real UT syllabi.

Pure (no database, no HTTP): bytes in, pages out. The fixtures are real syllabi under
``private/fixtures/syllabi`` (gitignored; these tests skip without them); the cases they
cannot supply (a scan, a locked file) are built.
"""

import re

import pytest

from app.ingestion.pdf import Line, Page, Unreadable, UnreadablePdf, clean, read_syllabus
from tests.pdfs import encrypted_pdf, scanned_pdf, syllabus_bytes, text_pdf


def lines_of(pages: list[Page]) -> list[str]:
    return [line.text for page in pages for line in page.lines]


def headings_of(pages: list[Page]) -> list[str]:
    return [line.text for page in pages for line in page.lines if line.heading]


def test_headings_are_found_from_bold_and_font_size() -> None:
    pages = read_syllabus(syllabus_bytes("ee306-fall2019.pdf"))

    headings = headings_of(pages)

    assert {"Prerequisites:", "Attendance:", "Grading:"} <= set(headings)
    # Body text is not a heading, and a long sentence never is.
    assert not any(h.startswith("You are expected to attend") for h in headings)


def test_a_syllabus_set_in_one_size_has_headings_from_bold_only() -> None:
    pages = read_syllabus(syllabus_bytes("cs324e-fall2021.pdf"))

    assert {"Office Hours:", "Reading:"} <= set(headings_of(pages))


def test_a_header_repeated_on_every_page_is_removed() -> None:
    pages = read_syllabus(syllabus_bytes("cs324e-fall2021.pdf"))

    assert len(pages) == 5
    assert not [t for t in lines_of(pages) if re.fullmatch(r"Page \d+ of \d+", t)]
    assert "Syllabus" in lines_of(pages)  # content next to the header stays


def test_a_table_page_keeps_its_rows_and_columns() -> None:
    pages = read_syllabus(syllabus_bytes("ee306-fall2019.pdf"))

    rows = lines_of(pages)

    assert "Homework #1 | 9/13 (Fri) |" in rows
    assert "Final | 25 %" in rows
    assert any(r.startswith("Lectures | Topics | Chapter") for r in rows)


def test_page_numbers_follow_the_file() -> None:
    pages = read_syllabus(syllabus_bytes("ee306-fall2019.pdf"))

    assert [p.number for p in pages] == list(range(1, 9))


def test_hyphenated_line_breaks_are_joined_and_whitespace_is_normalized() -> None:
    page = Page(
        1,
        (
            Line("The assign-"),
            Line("ments   are\u00a0due   weekly."),
            Line("A well-"),
            Line("Known Policy"),
            Line("   "),
        ),
    )

    [cleaned] = clean([page])

    assert [line.text for line in cleaned.lines] == [
        "The assignments are due weekly.",
        "A well-",  # a capital after the hyphen is a new sentence, not a split word
        "Known Policy",
    ]


def test_headers_and_footers_that_repeat_are_removed_but_a_repeated_body_line_is_not() -> None:
    def body(n: int) -> Page:
        return Page(
            n,
            (
                Line(f"CS 429 - Fall 2026 - Page {n}"),
                *(Line(f"Unique body {n}.{k}") for k in range(5)),
                Line("Same sentence in the middle."),
                Line("Same sentence in the middle again."),
                Line(f"Unique closing {n}"),
                Line("Confidential"),
            ),
        )

    pages = clean([body(n) for n in range(1, 5)])

    text = lines_of(pages)
    assert not [t for t in text if t.startswith("CS 429 - Fall 2026")]
    assert "Confidential" not in text
    assert text.count("Same sentence in the middle.") == 4


def test_two_pages_never_lose_lines_as_headers() -> None:
    pages = [Page(n, (Line("Syllabus"), Line(f"Body {n}"))) for n in (1, 2)]

    assert lines_of(clean(pages)) == ["Syllabus", "Body 1", "Syllabus", "Body 2"]


def test_a_scan_has_no_readable_text() -> None:
    with pytest.raises(UnreadablePdf) as error:
        read_syllabus(scanned_pdf())

    assert error.value.reason is Unreadable.NO_TEXT


def test_a_locked_pdf_is_refused() -> None:
    with pytest.raises(UnreadablePdf) as error:
        read_syllabus(encrypted_pdf())

    assert error.value.reason is Unreadable.ENCRYPTED


def test_a_pdf_over_the_page_cap_is_refused_before_reading_it() -> None:
    with pytest.raises(UnreadablePdf) as error:
        read_syllabus(text_pdf(["Some text about the course."] * 41))

    assert error.value.reason is Unreadable.TOO_LONG


@pytest.mark.parametrize("data", [b"", b"plain text", b"%PDF-1.4 but then nonsense"])
def test_bytes_that_are_not_a_readable_pdf_are_refused(data: bytes) -> None:
    with pytest.raises(UnreadablePdf) as error:
        read_syllabus(data)

    assert error.value.reason is Unreadable.NOT_A_PDF
