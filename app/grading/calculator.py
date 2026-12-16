"""The grade calculator: the course percent from Grades, and the score needed for a target.

All of the arithmetic is here; the model never does any. Percents run from 0 to 100.

- **Scorer** (``course_percent``): a component scores the mean percent of its Grades; the course
  percent is each component's score times its weight, summed. A component with no Grades adds
  nothing: the solver gives every component it solves for a Grade first. Weights are used as
  stored, so weights that sum to 90% can reach at most 90%.
- **Solver** (``needed_score``): the unknown is one Grade at a uniform percent on each component
  it solves for: every remaining component (one with no Grades and no What-if), with the named
  one first when one is named (for which it is one more Grade among the component's own, if it
  has any). Components with Grades count at their averages. What-ifs are Grades that count in the
  calculation only; one with a stored Grade's component and label stands in for it. The course
  percent never falls as the unknown rises, so the least percent reaching the target is found by
  binary search over tenths of a percent.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.grading.scheme import Component, find_component, same_name

EPSILON = 1e-9  # a course percent this close under the target reaches it
TENTHS = 1000  # 100% in tenths of a percent, the solver's resolution


@dataclass(frozen=True)
class Grade:
    """A score on a component, stored or a What-if."""

    component: str
    label: str
    score: float
    max_score: float

    @property
    def percent(self) -> float:
        return self.score / self.max_score * 100


@dataclass(frozen=True)
class Needed:
    """What the owner needs. ``status`` is ``needed`` with ``percent`` (to 0.1) on each of the
    ``solved`` components; ``not_reachable`` when even 100% falls short; ``already_secured`` when
    0% reaches the target. ``worst`` and ``best`` are the course percent at 0% and at 100%;
    with nothing left to solve for they are both the course percent as it stands."""

    status: Literal["needed", "not_reachable", "already_secured"]
    percent: float | None
    solved: list[str]
    worst: float
    best: float


def course_percent(components: Sequence[Component], grades: Sequence[Grade]) -> float:
    """The course percent the Grades earn; a component with none adds nothing."""
    total = 0.0
    for component in components:
        own = [g.percent for g in grades if same_name(g.component, component.name)]
        if own:
            total += component.weight * sum(own) / len(own)
    return total


def with_what_ifs(grades: Sequence[Grade], what_ifs: Sequence[Grade]) -> list[Grade]:
    """``grades`` with each What-if counted: in place of the Grade it names, else added."""

    def overridden(grade: Grade) -> bool:
        return any(
            same_name(grade.component, w.component) and same_name(grade.label, w.label)
            for w in what_ifs
        )

    return [g for g in grades if not overridden(g)] + list(what_ifs)


def needed_score(
    components: Sequence[Component],
    grades: Sequence[Grade],
    target: float,
    component: str | None = None,
    what_ifs: Sequence[Grade] = (),
) -> Needed:
    """The least uniform percent, to 0.1, that brings the course percent to ``target``: on the
    remaining components, and on ``component`` when one is named (``UnknownComponent`` when the
    scheme lacks it)."""
    counted = with_what_ifs(grades, what_ifs)
    solved = [
        c.name for c in components if not any(same_name(g.component, c.name) for g in counted)
    ]
    if component is not None:
        named = find_component(list(components), component)
        solved = [named, *(name for name in solved if name != named)]

    def at(tenths: int) -> float:
        unknown = [Grade(name, "needed", tenths / 10, 100) for name in solved]
        return course_percent(components, counted + unknown)

    def reaches(tenths: int) -> bool:
        return at(tenths) >= target - EPSILON

    worst, best = at(0), at(TENTHS)
    if reaches(0):
        return Needed("already_secured", None, solved, worst, best)
    if not reaches(TENTHS):
        return Needed("not_reachable", None, solved, worst, best)
    low, high = 0, TENTHS  # low falls short, high reaches
    while high - low > 1:
        middle = (low + high) // 2
        if reaches(middle):
            high = middle
        else:
            low = middle
    return Needed("needed", high / 10, solved, worst, best)
