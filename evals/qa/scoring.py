"""The syllabus Q&A scorers. Pure: no database, no API.

Retrieval: a question's reference is the section its answer is in, and the page (``Reference``).
A search result is a hit when its section matches the reference's (ignoring case, spacing and a
trailing colon), or, when the reference's text is under no heading (section None), when its page
does. The question is a hit at 5 when any of the top 5 results is. The hit rate has a Wilson 95%
interval over the questions (``evals.stats``).

Judging: ordinal agreement between the owner (rows) and the Q&A judge (columns).
"""

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from app.agent.search_tools import TOP_K
from evals.stats import Interval, wilson


@dataclass(frozen=True)
class Reference:
    """Where a question's answer is: its section (None for text under no heading) and page."""

    section: str | None
    page: int


@dataclass(frozen=True)
class Found:
    """A search result's section (None for text under no heading) and first page."""

    section: str | None
    page: int


def _section(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().rstrip(":").strip().casefold()


def is_hit(reference: Reference, results: Sequence[Found]) -> bool:
    """Whether any of the top ``TOP_K`` (5) results matches the reference."""
    for found in results[:TOP_K]:
        if reference.section is None:
            if found.page == reference.page:
                return True
        elif found.section is not None and _section(found.section) == _section(reference.section):
            return True
    return False


@dataclass(frozen=True)
class HitRate:
    hits: int
    questions: int
    rate: float
    interval: Interval  # Wilson 95%, over the questions


def hit_rate(hits: Sequence[bool]) -> HitRate:
    n = len(hits)
    rate = sum(hits) / n if n else 0.0
    return HitRate(sum(hits), n, rate, wilson(rate, n))


class Grade(StrEnum):
    WRONG = "wrong"
    PARTIAL = "partial"
    CORRECT = "correct"


@dataclass(frozen=True)
class Agreement:
    matrix: dict[Grade, dict[Grade, int]]
    kappa: float | None

    @property
    def accepted(self) -> bool:
        return (
            self.kappa is not None
            and self.kappa >= 0.7
            and self.matrix[Grade.WRONG][Grade.CORRECT] == 0
        )


def agreement(pairs: Iterable[tuple[str, str]]) -> Agreement:
    """Linearly weighted Cohen's kappa. Zero expected distance leaves kappa undefined."""
    matrix = {a: dict.fromkeys(Grade, 0) for a in Grade}
    rows: Counter[Grade] = Counter()
    columns: Counter[Grade] = Counter()
    for owner, judge in pairs:
        a, b = Grade(owner), Grade(judge)
        matrix[a][b] += 1
        rows[a] += 1
        columns[b] += 1

    observed = expected = 0
    for i, a in enumerate(Grade):
        for j, b in enumerate(Grade):
            distance = abs(i - j)
            observed += distance * matrix[a][b]
            expected += distance * rows[a] * columns[b]
    return Agreement(matrix, 1 - observed * rows.total() / expected if expected else None)
