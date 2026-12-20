"""Run the Test Set syllabus draw against UT Austin's public syllabus search (#88).

``python -m evals.syllabus_draw`` draws with the committed plan, fetching at a person's pace
(the plan's delay between requests, stopping at its request cap) and caching every response
under ``private/fixtures/syllabus-draw/`` so a rerun fetches nothing again. The picked PDFs are
copied into ``private/fixtures/syllabi/`` as ``test-NN-<course>-<semester>.pdf`` and the
manifest is written to ``evals/datasets/syllabi.test.manifest.json`` (committed: URL, draw
order, SHA-256 and fallback flag of each pick, and every redrawn attempt with its reason).
"""

import hashlib
import json
import re
import time
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urljoin, urlparse

import httpx
import pymupdf

from evals.harness import EVALS, PRIVATE_SYLLABI
from evals.syllabus_draw import PLAN, Draw, Redraw, Section, draw, load_plan

SITE = "https://utdirect.utexas.edu"
SEARCH = f"{SITE}/apps/student/coursedocs/nlogon/"
SEMESTER_CODES = {"spring": "2", "summer": "6", "fall": "9"}
CACHE = PRIVATE_SYLLABI.parent / "syllabus-draw"
MANIFEST = EVALS / "datasets" / "syllabi.test.manifest.json"
USER_AGENT = "Mozilla/5.0 (compatible; syllabus-sample/1.0)"


class Fetcher:
    """GETs at a person's pace, each response cached by URL; a cached URL costs no request."""

    def __init__(self, cache: Path, delay: float, max_requests: int) -> None:
        self.cache, self.delay, self.max_requests = cache, delay, max_requests
        self.requests = 0
        self._last = 0.0
        self._client = httpx.Client(
            follow_redirects=True, timeout=60, headers={"User-Agent": USER_AGENT}
        )

    def get(self, url: str) -> bytes:
        path = self.cache / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".bin")
        if path.is_file():
            return path.read_bytes()
        if self.requests >= self.max_requests:
            raise RuntimeError(f"Request cap of {self.max_requests} reached; stopping the draw")
        time.sleep(max(0.0, self._last + self.delay - time.monotonic()))
        self.requests += 1
        response = self._client.get(url)
        self._last = time.monotonic()
        if urlparse(str(response.url)).hostname != urlparse(SITE).hostname:
            raise RuntimeError(f"{url} redirected to {response.url}: a login is needed")
        response.raise_for_status()
        self.cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        print(f"  request {self.requests}: {url}")
        return response.content


class _Rows(HTMLParser):
    """The results table's rows: each cell's text, and the row's syllabus link."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[list[str], str | None]] = []
        self._in_table = False
        self._cell: list[str] | None = None
        self._cells: list[str] = []
        self._link: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        found = dict(attrs)
        if tag == "table" and found.get("id") == "results_table":
            self._in_table = True
        elif self._in_table and tag == "tr":
            self._cells, self._link = [], None
        elif self._in_table and tag == "td":
            self._cell = []
        elif self._in_table and tag == "a" and found.get("title") == "download syllabus":
            self._link = found.get("href")

    def handle_endtag(self, tag: str) -> None:
        if tag == "table":
            self._in_table = False
        elif self._in_table and tag == "td" and self._cell is not None:
            self._cells.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif self._in_table and tag == "tr" and self._cells:
            self.rows.append((self._cells, self._link))

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def parse_sections(html: str) -> list[Section]:
    parser = _Rows()
    parser.feed(html)
    return [
        Section(course=cells[1], unique=cells[2], syllabus_url=link and urljoin(SITE, link))
        for cells, link in parser.rows
        if len(cells) >= 3
    ]


def search_url(department: str, semester: str, search_codes: dict[str, str]) -> str:
    year, term = semester.split("-")
    query = {
        "year": year,
        "semester": SEMESTER_CODES[term],
        "department": search_codes.get(department, department.ljust(3)),
        "course_type": "In Residence",
        "search": "",
    }
    return f"{SEARCH}?{urlencode(query)}"


def text_chars(data: bytes) -> int | None:
    """Characters of text in a PDF (whitespace aside); None when it is not a PDF."""
    if b"%PDF-" not in data[:1024]:
        return None
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError):
        return 0
    with doc:
        if doc.needs_pass:
            return 0
        pages: list[str] = [doc[i].get_text() for i in range(doc.page_count)]
    return sum(len(re.sub(r"\s", "", text)) for text in pages)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def main() -> None:
    raw: dict[str, Any] = json.loads(PLAN.read_text(encoding="utf-8"))
    plan = load_plan(PLAN)
    fetch = Fetcher(CACHE, raw["fetch"]["delay_seconds"], raw["fetch"]["max_requests"])
    seen = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in PRIVATE_SYLLABI.glob("*.pdf")
        if not p.name.startswith("test-")
    }
    kept: dict[Section, bytes] = {}

    def listing(department: str, semester: str) -> list[Section]:
        url = search_url(department, semester, raw["search_codes"])
        return parse_sections(fetch.get(url).decode("utf-8"))

    def check(section: Section) -> Redraw | None:
        data = fetch.get(str(section.syllabus_url))  # the draw checks only sections with one
        chars = text_chars(data)
        if chars is None:
            return Redraw.NO_PDF
        if chars < raw["min_text_chars"]:
            return Redraw.NO_TEXT
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            return Redraw.DUPLICATE
        seen.add(digest)
        kept[section] = data
        return None

    result = draw(plan, listing, check)
    write(result, kept, raw, fetch.requests)
    print(f"Drew {len(result.picks)} syllabi in {len(result.attempts)} attempts")


def write(result: Draw, kept: dict[Section, bytes], raw: dict[str, Any], requests: int) -> None:
    PRIVATE_SYLLABI.mkdir(parents=True, exist_ok=True)
    for old in PRIVATE_SYLLABI.glob("test-*.pdf"):
        old.unlink()
    picks = []
    for pick in result.picks:
        data = kept[pick.section]
        name = f"test-{pick.order:02d}-{_slug(pick.section.course)}-{pick.semester}.pdf"
        (PRIVATE_SYLLABI / name).write_bytes(data)
        picks.append(
            {
                "order": pick.order,
                "college": pick.college,
                "department": pick.department,
                "course": pick.section.course,
                "unique": pick.section.unique,
                "semester": pick.semester,
                "url": pick.section.syllabus_url,
                "sha256": hashlib.sha256(data).hexdigest(),
                "pdf": name,
                "fallback": False,
            }
        )
    attempts = [
        {
            "college": a.college,
            "department": a.department,
            "semester": a.semester,
            "course": a.section and a.section.course,
            "unique": a.section and a.section.unique,
            "url": a.section and a.section.syllabus_url,
            "redraw": a.redraw and a.redraw.value,
        }
        for a in result.attempts
    ]
    manifest = {
        "issue": 88,
        "drawn": date.today().isoformat(),
        "plan": PLAN.name,
        "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        "requests": requests,
        "picks": picks,
        "attempts": attempts,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
