"""The grade calculator: the course percent from Grades, and the score needed for a target.

All of the arithmetic is here; the model never does any. Percents run from 0 to 100.

- **Scorer** (``course_percent``): a component scores the mean percent of its Grades after its
  Grading Rules apply; the course percent is each component's score times its weight, summed. A
  component with no Grades adds nothing: the solver gives every component it solves for a Grade
  first. Weights are used as stored, so weights that sum to 90% can reach at most 90%. The rules
  apply in this order: ``replace_lowest`` (the source's own mean in place of the lowest target
  Grade, or of every Grade of the target component it helps most), then ``drop_lowest`` and
  ``keep_best`` (only once more Grades exist than they drop or keep), the component ``cap`` (the
  lowest, if several), the weighted sum, ``bonus`` (never past its cap, never lowering the
  grade), the course ``cap``, and last ``minimum`` (a graded component under it holds the course
  percent to 0 for a fail, else to the cutoff of the letter it caps at). ``uncomputed`` rules
  are skipped; the answer quotes them.
- **Solver** (``needed_score``): the unknown is one Grade at a uniform percent on each component
  it solves for: every remaining component (one with no Grades and no What-if), with the named
  one first when one is named (for which it is one more Grade among the component's own, if it
  has any). Components with Grades count at their averages. What-ifs are Grades that count in the
  calculation only; one with a stored Grade's component and label stands in for it. Every rule
  can only help as a score rises, so the course percent never falls as the unknown rises, and
  the least percent reaching the target is found by binary search over tenths of a percent.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.grading.scheme import (
    Bonus,
    Cap,
    Component,
    DropLowest,
    GradingRule,
    KeepBest,
    Minimum,
    ReplaceLowest,
    ScaleLetter,
    find_component,
    link_rules,
    same_name,
)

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


def _mean(percents: list[float]) -> float:
    return sum(percents) / len(percents)


def _replace_lowest(
    scores: dict[str, list[float]],
    rule: ReplaceLowest,
    source: list[float],
    weights: dict[str, float],
) -> None:
    """Count the mean of ``source`` (the source component's Grades) in place of the lowest of
    the rule's targets, in ``scores``: the lowest Grade of one target component; of several, every
    Grade of the target it raises the course percent most (with equal weights, the lowest), which
    keeps the course percent from ever falling as a score rises. Nothing when the source or the
    targets have no Grades, or (only if higher) when it is not higher."""
    if not source:
        return
    replacement = _mean(source)
    if len(rule.targets) == 1:
        own = sorted(scores[rule.targets[0]])
        if own and (replacement > own[0] or not rule.only_if_higher):
            scores[rule.targets[0]] = [replacement, *own[1:]]
        return
    graded = [t for t in rule.targets if scores[t]]
    if graded:
        best = max(graded, key=lambda t: weights[t] * (replacement - _mean(scores[t])))
        if replacement > _mean(scores[best]) or not rule.only_if_higher:
            scores[best] = [replacement] * len(scores[best])


class MissingCutoff(ValueError):
    """A ``minimum`` caps the grade at a letter the Grading Scale has no cutoff for."""

    def __init__(self, letter: str) -> None:
        super().__init__(f"the grading scale has no cutoff for {letter!r}")
        self.letter = letter


def _held_to(rule: Minimum, scale: Sequence[ScaleLetter]) -> float:
    """The most the course percent can be when ``rule``'s minimum is missed: 0 for a fail, else
    the cutoff of the letter it caps the grade at (``MissingCutoff`` when the scale lacks it)."""
    if rule.consequence.casefold() == "fail":
        return 0.0
    for letter in scale:
        if same_name(letter.letter, rule.consequence):
            return letter.min_percent
    raise MissingCutoff(rule.consequence)


def course_percent(
    components: Sequence[Component],
    grades: Sequence[Grade],
    rules: Sequence[GradingRule] = (),
    scale: Sequence[ScaleLetter] = (),
) -> float:
    """The course percent the Grades earn under ``rules``; a component with none adds nothing.
    ``MissingCutoff`` when a ``minimum`` caps the grade at a letter ``scale`` lacks; ``ValueError``
    when a rule names a component the scheme lacks."""
    rules = link_rules(list(rules), list(components))
    minimums = [(r, _held_to(r, scale)) for r in rules if isinstance(r, Minimum)]
    weights = {c.name: c.weight for c in components}
    graded = {
        c.name: [g.percent for g in grades if same_name(g.component, c.name)] for c in components
    }
    scores = {name: list(own) for name, own in graded.items()}
    for rule in rules:
        if isinstance(rule, ReplaceLowest):
            _replace_lowest(scores, rule, graded[rule.source], weights)
    for rule in rules:
        if isinstance(rule, DropLowest | KeepBest):
            own = scores[rule.component]
            kept = len(own) - rule.n if isinstance(rule, DropLowest) else rule.n
            if 0 < kept < len(own):
                scores[rule.component] = sorted(own)[-kept:]
    counted: dict[str, float] = {}
    for name, own in scores.items():
        if own:
            caps = [r.max_percent for r in rules if isinstance(r, Cap) and r.component == name]
            counted[name] = min([_mean(own), *caps])
    total = sum(weights[name] * score for name, score in counted.items())
    for rule in rules:
        if isinstance(rule, Bonus):
            boosted = total + rule.points
            total = max(total, boosted if rule.cap is None else min(boosted, rule.cap))
    for rule in rules:
        if isinstance(rule, Cap) and rule.component is None:
            total = min(total, rule.max_percent)
    for minimum, held_to in minimums:
        if minimum.component in counted and counted[minimum.component] < minimum.percent - EPSILON:
            total = min(total, held_to)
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
    rules: Sequence[GradingRule] = (),
    scale: Sequence[ScaleLetter] = (),
) -> Needed:
    """The least uniform percent, to 0.1, that brings the course percent to ``target``: on the
    remaining components, and on ``component`` when one is named (``UnknownComponent`` when the
    scheme lacks it), with ``rules`` applied (``MissingCutoff`` as ``course_percent``)."""
    counted = with_what_ifs(grades, what_ifs)
    solved = [
        c.name for c in components if not any(same_name(g.component, c.name) for g in counted)
    ]
    if component is not None:
        named = find_component(list(components), component)
        solved = [named, *(name for name in solved if name != named)]

    def at(tenths: int) -> float:
        unknown = [Grade(name, "needed", tenths / 10, 100) for name in solved]
        return course_percent(components, counted + unknown, rules, scale)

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
