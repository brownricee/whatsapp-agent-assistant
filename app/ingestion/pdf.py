"""Syllabus PDF to cleaned pages: a pure step (bytes in, pages out; no I/O, no model).

Each page is read with PyMuPDF line by line, keeping font size and bold flags so headings can be
told from body text. A page that holds a table is read again with ``pdfplumber``, and its rows
replace the lines the table covers (so a schedule keeps its columns, as ``a | b | c``). Cleaning
then fixes hyphenated line breaks, drops headers and footers that repeat across pages and
normalizes whitespace. Anything that cannot be read raises ``UnreadablePdf`` with a reason.
"""

import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

import pdfplumber
import pymupdf

MAX_PAGES = 40
# A line is a heading when it is short and either all bold or clearly bigger than the body text.
HEADING_MAX_CHARS = 80
HEADING_SIZE_RATIO = 1.15
# When most of the text is bold, bold says nothing about headings, so only size counts.
BOLD_BODY_SHARE = 0.5
# A "table" that covers more than this share of a page is the page's layout, not a table.
TABLE_MAX_PAGE_SHARE = 0.6
# Fewer characters than this in the whole file means there is no text layer (a scan).
MIN_TEXT_CHARS = 100
# A header or footer is one of the first or last lines of a page that repeats on at least this
# share of the pages; it takes at least three pages to tell.
EDGE_LINES = 2
REPEAT_SHARE = 0.5
MIN_PAGES_FOR_REPEATS = 3


class Unreadable(StrEnum):
    NOT_A_PDF = "not_a_pdf"
    ENCRYPTED = "encrypted"
    TOO_LONG = "too_long"
    NO_TEXT = "no_text"


class UnreadablePdf(Exception):
    def __init__(self, reason: Unreadable) -> None:
        self.reason = reason
        super().__init__(reason.value)


@dataclass(frozen=True)
class Line:
    text: str
    heading: bool = False


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    lines: tuple[Line, ...]

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


@dataclass(frozen=True)
class _Styled:
    """A line as PyMuPDF read it: its text, its biggest font size, whether all of it is bold,
    and where its middle is on the page (points, origin top left)."""

    text: str
    size: float
    bold: bool
    x: float
    y: float


@dataclass(frozen=True)
class _Table:
    left: float
    top: float
    right: float
    bottom: float
    rows: tuple[str, ...]  # each row as "cell | cell | cell"

    def covers(self, x: float, y: float) -> bool:
        return self.left <= x <= self.right and self.top <= y <= self.bottom


def read_syllabus(data: bytes) -> list[Page]:
    """The cleaned pages of a syllabus PDF; raises ``UnreadablePdf`` when it cannot be read."""
    with _open(data) as doc:
        if doc.page_count > MAX_PAGES:
            raise UnreadablePdf(Unreadable.TOO_LONG)
        styled = [_styled_lines(page) for page in doc]
        count = doc.page_count
    tables = _tables_by_page(data, count)
    body_size, bold_is_heading = _body_profile(styled)
    pages = [
        Page(
            number,
            tuple(
                _classify(item, body_size, bold_is_heading)
                for item in _merge_tables(lines, tables[number - 1])
            ),
        )
        for number, lines in enumerate(styled, start=1)
    ]
    pages = clean(pages)
    if sum(len(line.text) for page in pages for line in page.lines) < MIN_TEXT_CHARS:
        raise UnreadablePdf(Unreadable.NO_TEXT)
    return pages


def clean(pages: list[Page]) -> list[Page]:
    """Whitespace normalized, hyphenated line breaks fixed, repeated headers and footers removed."""
    squashed = [
        Page(
            p.number,
            tuple(Line(text, line.heading) for line in p.lines if (text := _squash(line.text))),
        )
        for p in pages
    ]
    joined = [Page(p.number, _join_hyphenated(p.lines)) for p in squashed]
    return _drop_repeated_edges(joined)


def _open(data: bytes) -> pymupdf.Document:
    if b"%PDF-" not in data[:1024]:
        raise UnreadablePdf(Unreadable.NOT_A_PDF)
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError):
        raise UnreadablePdf(Unreadable.NOT_A_PDF) from None
    if doc.needs_pass:
        doc.close()
        raise UnreadablePdf(Unreadable.ENCRYPTED)
    return doc


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _styled_lines(page: pymupdf.Page) -> list[_Styled]:
    result: list[_Styled] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            x0, y0, x1, y1 = line["bbox"]
            result.append(
                _Styled(
                    text="".join(s["text"] for s in line["spans"]),
                    size=max(s["size"] for s in spans),
                    bold=all(s["flags"] & 16 or "bold" in s["font"].lower() for s in spans),
                    x=(x0 + x1) / 2,
                    y=(y0 + y1) / 2,
                )
            )
    return result


def _body_profile(styled: list[list[_Styled]]) -> tuple[float, bool]:
    """The body font size (the size most characters are set in) and whether bold can mark
    headings (it cannot when most of the text is bold)."""
    by_size: Counter[float] = Counter()
    bold_chars = total = 0
    for lines in styled:
        for item in lines:
            by_size[round(item.size, 1)] += len(item.text)
            total += len(item.text)
            bold_chars += len(item.text) if item.bold else 0
    body = by_size.most_common(1)[0][0] if by_size else 0.0
    return body, total > 0 and bold_chars / total <= BOLD_BODY_SHARE


def _classify(item: _Styled | str, body_size: float, bold_is_heading: bool) -> Line:
    if isinstance(item, str):  # a table row
        return Line(item)
    text = _squash(item.text)
    short = 0 < len(text) <= HEADING_MAX_CHARS
    bigger = body_size > 0 and item.size >= body_size * HEADING_SIZE_RATIO
    return Line(item.text, short and ((item.bold and bold_is_heading) or bigger))


def _tables_by_page(data: bytes, page_count: int) -> list[list[_Table]]:
    """The tables of each page, read with pdfplumber. A page it cannot read has none."""
    result: list[list[_Table]] = [[] for _ in range(page_count)]
    try:
        with pdfplumber.open(io.BytesIO(data)) as plumber:
            for index, page in enumerate(plumber.pages[:page_count]):
                for table in page.find_tables():
                    rows = tuple(
                        row
                        for cells in table.extract()
                        if (row := " | ".join(_squash(c or "") for c in cells)).strip(" |")
                    )
                    left, top, right, bottom = table.bbox
                    area = (right - left) * (bottom - top)
                    if rows and area <= TABLE_MAX_PAGE_SHARE * page.width * page.height:
                        result[index].append(_Table(left, top, right, bottom, rows))
    except Exception:  # noqa: BLE001  pdfplumber raises many kinds on odd files; text still reads
        return [[] for _ in range(page_count)]
    return result


def _merge_tables(lines: list[_Styled], tables: list[_Table]) -> list[_Styled | str]:
    """The page's lines with each table's text lines replaced by its rows, at the table's place
    (the first line it covered; tables that covered no line go last)."""
    merged: list[_Styled | str] = []
    placed: set[int] = set()
    for line in lines:
        hit = next((i for i, t in enumerate(tables) if t.covers(line.x, line.y)), None)
        if hit is None:
            merged.append(line)
        elif hit not in placed:
            placed.add(hit)
            merged.extend(tables[hit].rows)
    for i, table in enumerate(tables):
        if i not in placed:
            merged.extend(table.rows)
    return merged


def _join_hyphenated(lines: tuple[Line, ...]) -> tuple[Line, ...]:
    """A word split over two lines ("assign-" / "ments") is made whole again."""
    result: list[Line] = []
    for line in lines:
        previous = result[-1] if result else None
        if (
            previous is not None
            and not previous.heading
            and not line.heading
            and re.search(r"[A-Za-z]-$", previous.text)
            and line.text[:1].islower()
        ):
            result[-1] = Line(previous.text[:-1] + line.text)
        else:
            result.append(line)
    return tuple(result)


def _edge_key(text: str) -> str:
    """A line with its numbers masked, so "Page 3 of 5" and "Page 4 of 5" repeat."""
    return re.sub(r"\d+", "#", text).lower()


def _edge_indexes(page: Page) -> set[int]:
    count = len(page.lines)
    return set(range(min(EDGE_LINES, count))) | set(range(max(count - EDGE_LINES, 0), count))


def _drop_repeated_edges(pages: list[Page]) -> list[Page]:
    if len(pages) < MIN_PAGES_FOR_REPEATS:
        return pages
    seen: Counter[str] = Counter()
    for page in pages:
        seen.update({_edge_key(page.lines[i].text) for i in _edge_indexes(page)})
    needed = max(2, math.ceil(len(pages) * REPEAT_SHARE))
    repeated = {key for key, pages_with in seen.items() if pages_with >= needed}
    return [
        Page(
            page.number,
            tuple(
                line
                for i, line in enumerate(page.lines)
                if not (i in _edge_indexes(page) and _edge_key(line.text) in repeated)
            ),
        )
        for page in pages
    ]
