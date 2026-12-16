"""Syllabus chunking for keyword search: cleaned pages in, chunks out (#54).

Pure (no database): the pages come from ``read_syllabus`` on real UT syllabi, or are built
where a fixture cannot supply the case (a section long enough to split).
"""

from app.ingestion.chunk import CHUNK_WORDS, OVERLAP_WORDS, ChunkText, chunk_syllabus
from app.ingestion.pdf import Line, Page, read_syllabus
from tests.pdfs import syllabus_bytes, text_pdf


def sections(chunks: list[ChunkText]) -> dict[str | None, ChunkText]:
    return {c.section: c for c in chunks}


def test_a_syllabus_with_headings_is_split_by_section_with_its_starting_page() -> None:
    chunks = chunk_syllabus(read_syllabus(syllabus_bytes("ee306-fall2019.pdf")))

    found = sections(chunks)
    late = found["Policy for late assignments (both homework and programming)"]
    assert late.page_start == 4
    assert "medical or family emergency" in late.content
    assert found["Grading"].page_start == 3
    assert found["Attendance"].page_start == 2
    # A section holds its own text, not the next section's.
    assert "Policy for late" not in found["Attendance"].content


def test_a_run_of_bold_lines_under_a_heading_is_that_sections_text() -> None:
    chunks = chunk_syllabus(read_syllabus(syllabus_bytes("cs303e-fall2018.pdf")))

    late = sections(chunks)["LATE ASSIGNMENTS"]
    assert late.page_start == 3
    assert "You will have 4 late days" in late.content
    assert "You may divide your late days" in late.content
    assert not any((c.section or "").startswith("You may divide") for c in chunks)
    # The page is set all in bold: its next title still starts a section of its own.
    assert "Take notes in class" not in late.content
    assert "Take notes in class" in sections(chunks)["TIPS FOR SUCCESS"].content


def test_a_long_section_is_split_with_overlap_and_keeps_its_heading() -> None:
    words = [f"w{n}" for n in range(900)]
    pages = [
        Page(1, (Line("Late Work:", heading=True), Line(" ".join(words[:500])))),
        Page(2, (Line(" ".join(words[500:])),)),
    ]

    chunks = chunk_syllabus(pages)

    assert [c.section for c in chunks] == ["Late Work"] * 3
    first, second, third = (c.content.split() for c in chunks)
    assert len(first) == CHUNK_WORDS
    # Each chunk starts 50 words before the previous one ended.
    assert second[:OVERLAP_WORDS] == first[-OVERLAP_WORDS:]
    assert third[:OVERLAP_WORDS] == second[-OVERLAP_WORDS:]
    assert third[-1] == "w899"
    # The page a chunk starts on: the second starts at w350 (page 1), the third at w700 (page 2).
    assert [c.page_start for c in chunks] == [1, 1, 2]


def test_a_short_section_is_one_chunk() -> None:
    pages = [Page(3, (Line("Late Work:", heading=True), Line("10% off per day late.")))]

    assert chunk_syllabus(pages) == [ChunkText("Late Work", 3, "10% off per day late.")]


def test_with_no_headings_each_page_is_a_chunk_with_no_section() -> None:
    pages = read_syllabus(
        text_pdf(
            [
                "Assignments lose ten percent per day late. " * 5,
                "Exams cannot be made up without a documented emergency. " * 5,
            ]
        )
    )

    chunks = chunk_syllabus(pages)

    assert [(c.section, c.page_start) for c in chunks] == [(None, 1), (None, 2)]
    assert "ten percent per day late" in chunks[0].content
    assert "made up" in chunks[1].content


def test_text_before_the_first_heading_has_no_section() -> None:
    pages = [
        Page(1, (Line("CS 429 Fall 2026, Dr. Lovelace"),)),
        Page(2, (Line("Grading:", heading=True), Line("Exams 60%, labs 40%."))),
    ]

    assert [(c.section, c.page_start) for c in chunk_syllabus(pages)] == [
        (None, 1),
        ("Grading", 2),
    ]


def test_a_heading_at_the_top_of_a_page_starts_a_section_after_a_heading_ending_the_last() -> None:
    pages = [
        Page(1, (Line("Late Work", heading=True), Line("10% off per day late."))),
        Page(2, (Line("Exams Are Final", heading=True),)),
        Page(3, (Line("Grading", heading=True), Line("Exams 60%, labs 40%."))),
    ]

    # "Exams Are Final" ends page 2 as a heading run; "Grading" on the next page is not part of it.
    assert [c.section for c in chunk_syllabus(pages)] == ["Late Work", "Grading"]
