"""Syllabus pages to chunks for search: a pure step (pages in, chunks out; no I/O).

A Syllabus is split by its detected section headings ("Late Work", "Grading"). A section is
named by the heading line that starts it, without a trailing colon. Heading lines right after it
(a bold paragraph, a two-line title) are its text, not new sections, unless one looks like a
title of its own (all capitals, or ending in a colon); a heading line that starts in lowercase (a
bold sentence broken over lines) never starts a section. Text before the first heading,
and every page of a Syllabus with no headings at all, is named by its page ("p. 3"). A section
longer than ``CHUNK_WORDS`` words is split into chunks of that many words, each starting
``OVERLAP_WORDS`` words before the previous one ended. Words stand in for tokens.
"""

from dataclasses import dataclass

from app.ingestion.pdf import Line, Page

CHUNK_WORDS = 400
OVERLAP_WORDS = 50


@dataclass(frozen=True)
class ChunkText:
    section: str  # the heading text, or "p. N"
    page_start: int  # the page its first word is on (1-based)
    content: str  # the section's text, without its heading


@dataclass
class _Section:
    name: str
    words: list[tuple[str, int]]  # each word with its page


def chunk_syllabus(pages: list[Page]) -> list[ChunkText]:
    """The chunks of a Syllabus's cleaned pages, in reading order."""
    return [chunk for section in _sections(pages) for chunk in _split(section)]


def _sections(pages: list[Page]) -> list[_Section]:
    has_headings = any(line.heading for page in pages for line in page.lines)
    sections: list[_Section] = []
    previous: Line | None = None
    for page in pages:
        if not has_headings:
            sections.append(_Section(f"p. {page.number}", []))
        for line in page.lines:
            if _starts_section(line, previous):
                sections.append(_Section(line.text.strip().rstrip(":").strip(), []))
            else:
                if not sections:
                    sections.append(_Section(f"p. {page.number}", []))
                sections[-1].words.extend((word, page.number) for word in line.text.split())
            previous = line
    return [s for s in sections if s.words]


def _starts_section(line: Line, previous: Line | None) -> bool:
    if not line.heading or line.text[:1].islower():
        return False
    continues_run = previous is not None and previous.heading
    return not continues_run or _looks_like_title(line.text)


def _looks_like_title(text: str) -> bool:
    """A heading inside a run of heading lines that still starts a section: "LATE ASSIGNMENTS"
    or "Grading:" (a page set all in bold has nothing else to go by)."""
    text = text.strip()
    return text.endswith(":") or (text.upper() == text and any(c.isalpha() for c in text))


def _split(section: _Section) -> list[ChunkText]:
    words = section.words
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks = []
    start = 0
    while True:
        window = words[start : start + CHUNK_WORDS]
        chunks.append(ChunkText(section.name, window[0][1], " ".join(w for w, _ in window)))
        if start + CHUNK_WORDS >= len(words):
            return chunks
        start += step
