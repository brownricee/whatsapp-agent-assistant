"""The Test Set syllabus draw (#88): which 10 syllabi, chosen by a seed rather than by a person.

``draw`` is pure. The course listing and the check of a drawn syllabus are passed in, so the
same seed, listing and check answers always give the same picks (``__main__`` passes in the UT
syllabus search and a PDF download; the unit tests pass in fakes). The committed plan
(``evals/datasets/syllabus_draw.json``) holds the seed, the semesters, the departments of each
college and the redraw rules in prose; ``docs/syllabus-draw.md`` explains them.
"""

import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from evals.harness import EVALS

PLAN = EVALS / "datasets" / "syllabus_draw.json"


class Redraw(StrEnum):
    NO_PDF = "no_pdf"
    NO_TEXT = "no_text"
    DUPLICATE = "duplicate"


@dataclass(frozen=True)
class Section:
    """One row of the syllabus search: a section of a course in a semester."""

    course: str  # department and number, e.g. "C S 429"
    unique: str
    syllabus_url: str | None


@dataclass(frozen=True)
class Plan:
    seed: int
    picks: int
    semesters: tuple[str, ...]
    colleges: Mapping[str, tuple[str, ...]]
    max_attempts_per_college: int


@dataclass(frozen=True)
class Attempt:
    """One drawn department and section; ``redraw`` says why it was not kept (None: kept)."""

    college: str
    department: str
    semester: str
    section: Section | None
    redraw: Redraw | None


@dataclass(frozen=True)
class Pick:
    order: int
    college: str
    department: str
    semester: str
    section: Section


@dataclass(frozen=True)
class Draw:
    picks: list[Pick] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)


Listing = Callable[[str, str], Sequence[Section]]
"""The sections a department lists in a semester ("2024-fall")."""
Check = Callable[[Section], Redraw | None]
"""Why a drawn section's syllabus must be redrawn, or None to keep it."""


def load_plan(path: Path = PLAN) -> Plan:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Plan(
        seed=data["seed"],
        picks=data["picks"],
        semesters=tuple(data["semesters"]),
        colleges={name: tuple(depts) for name, depts in data["colleges"].items()},
        max_attempts_per_college=data["max_attempts_per_college"],
    )


def draw(plan: Plan, listing: Listing, check: Check) -> Draw:
    """The plan's picks in draw order, with every attempt (kept or redrawn) in order."""
    rng = random.Random(plan.seed)  # noqa: S311  a reproducible draw, not a secret
    colleges = sorted(plan.colleges)
    rng.shuffle(colleges)
    semesters = list(plan.semesters)
    rng.shuffle(semesters)

    result = Draw()
    for order in range(1, plan.picks + 1):
        semester = semesters[(order - 1) % len(semesters)]
        while True:
            if not colleges:
                raise ValueError(f"Every college failed before pick {order} was drawn")
            college = colleges.pop(0)
            kept = _attempts(plan, college, semester, rng, listing, check, result.attempts)
            if kept is not None:
                department, section = kept
                result.picks.append(Pick(order, college, department, semester, section))
                break
    return result


def _attempts(
    plan: Plan,
    college: str,
    semester: str,
    rng: random.Random,
    listing: Listing,
    check: Check,
    log: list[Attempt],
) -> tuple[str, Section] | None:
    """Up to the plan's attempts in one college and semester, each logged; the kept one."""
    for _ in range(plan.max_attempts_per_college):
        department = rng.choice(sorted(plan.colleges[college]))
        section = _section(listing(department, semester), rng)
        if section is None or section.syllabus_url is None:
            redraw: Redraw | None = Redraw.NO_PDF
        else:
            redraw = check(section)
        log.append(Attempt(college, department, semester, section, redraw))
        if redraw is None and section is not None:
            return department, section
    return None


def _section(sections: Sequence[Section], rng: random.Random) -> Section | None:
    """A course drawn uniformly from those listed, then one of its sections; None if none."""
    if not sections:
        return None
    course = rng.choice(sorted({s.course for s in sections}))
    return rng.choice(sorted((s for s in sections if s.course == course), key=_unique))


def _unique(section: Section) -> str:
    return section.unique
