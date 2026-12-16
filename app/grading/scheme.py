"""A Course's grading scheme as validated models, and how it reads in plain English.

The scheme is Grading Components (name, weight as a fraction), Grading Rules and the Grading
Scale. A rule is one of the computed primitives (``drop_lowest``, ``keep_best``,
``replace_lowest``, ``cap``, ``bonus``, ``minimum``), told apart by ``kind``, or ``uncomputed``
with the Syllabus's sentence word for word. Adding a primitive means a model here, its plain
English in ``describe_rule``, and (#57) one scorer step.

The same models check structured extraction's answer and the owner's corrections
(``set_grading_scheme``, ``set_grading_scale``): weights from 0 to 1, component names and scale
letters unique (however cased or spaced), and every component a rule names is one of the
scheme's (and is spelled as the component is). The owner's rule that names no component is
refused; extraction keeps one as ``uncomputed`` with its sentence (``settle_rules``), so a
misread rule never costs the Syllabus its Deadlines.
"""

import math
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

WEIGHTS_TOLERANCE = 0.005  # weights summing within this of 1 add up to 100%


def tidy(value: str) -> str:
    """``value`` with its whitespace collapsed; ``ValueError`` when nothing is left."""
    tidied = " ".join(value.split())
    if not tidied:
        raise ValueError("must not be empty")
    return tidied


def same_name(a: str, b: str) -> bool:
    """Whether two component names (or letters) are the same however cased or spaced."""
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


class Component(BaseModel):
    name: str = Field(description="The component as the syllabus names it: 'Exams', 'Homework'.")
    weight: float = Field(
        ge=0, le=1, description="Its share of the course grade as a fraction: 30% is 0.3."
    )

    @field_validator("name")
    @classmethod
    def _tidy_name(cls, value: str) -> str:
        return tidy(value)


class UnknownComponent(ValueError):
    """A name that is none of the scheme's components."""

    def __init__(self, name: str) -> None:
        super().__init__(f"{name!r} is not one of the components")
        self.name = name


def find_component(components: list[Component], name: str) -> str:
    """The scheme's spelling of the component ``name`` names (however cased or spaced);
    ``UnknownComponent`` when it has none."""
    for component in components:
        if same_name(name, component.name):
            return component.name
    raise UnknownComponent(name)


class _Rule(BaseModel):
    source_text: str | None = Field(
        default=None, description="The syllabus sentence the rule comes from, word for word."
    )


class DropLowest(_Rule):
    kind: Literal["drop_lowest"]
    component: str = Field(description="The component whose lowest Grades are dropped.")
    n: int = Field(ge=1, description="How many of its lowest Grades are dropped.")


class KeepBest(_Rule):
    kind: Literal["keep_best"]
    component: str = Field(description="The component whose best Grades count.")
    n: int = Field(ge=1, description="How many of its best Grades count ('best 10 of 12': 10).")


class ReplaceLowest(_Rule):
    kind: Literal["replace_lowest"]
    source: str = Field(description="The component whose score replaces another, e.g. 'Final'.")
    targets: list[str] = Field(
        min_length=1,
        description=(
            "One component whose lowest Grade is replaced ('Exams'), or several components the "
            "lowest of which is replaced ('Midterm 1', 'Midterm 2')."
        ),
    )
    only_if_higher: bool = Field(
        description="True when it replaces only if higher; false when it always replaces."
    )


class Cap(_Rule):
    kind: Literal["cap"]
    component: str | None = Field(
        default=None, description="The capped component; null to cap the course grade."
    )
    max_percent: float = Field(gt=0, description="The cap, in percent.")


class Bonus(_Rule):
    kind: Literal["bonus"]
    points: float = Field(gt=0, description="Extra credit, in percentage points of the grade.")
    cap: float | None = Field(
        default=None, ge=0, description="The most the course grade can reach with it, if stated."
    )


class Minimum(_Rule):
    kind: Literal["minimum"]
    component: str = Field(description="The component with a minimum, e.g. 'Final'.")
    percent: float = Field(ge=0, le=100, description="The minimum percent on it.")
    consequence: str = Field(
        description="'fail' when falling short fails the course, else the letter the grade is "
        "capped at ('C')."
    )

    @field_validator("consequence")
    @classmethod
    def _tidy_consequence(cls, value: str) -> str:
        return tidy(value)


class Uncomputed(BaseModel):
    kind: Literal["uncomputed"]
    source_text: str = Field(
        min_length=1, description="The rule's sentence from the syllabus, word for word."
    )


GradingRule = Annotated[
    DropLowest | KeepBest | ReplaceLowest | Cap | Bonus | Minimum | Uncomputed,
    Field(discriminator="kind"),
]


class ScaleLetter(BaseModel):
    letter: str = Field(description="The letter exactly as the syllabus writes it: 'A-', 'B+'.")
    min_percent: float = Field(ge=0, le=100, description="The minimum percent for it.")

    @field_validator("letter")
    @classmethod
    def _tidy_letter(cls, value: str) -> str:
        return tidy(value)


def check_components(components: list[Component]) -> None:
    """``ValueError`` when two components share a name."""
    for i, component in enumerate(components):
        if any(same_name(component.name, other.name) for other in components[:i]):
            raise ValueError(f"the component {component.name!r} is listed twice")


def link_rule(rule: GradingRule, components: list[Component]) -> GradingRule:
    """``rule`` with every component it names spelled as the scheme's component is;
    ``ValueError`` for one the scheme does not have."""

    def linked(name: str) -> str:
        for component in components:
            if same_name(name, component.name):
                return component.name
        raise ValueError(f"a rule names {name!r}, which is not one of the components")

    if isinstance(rule, DropLowest | KeepBest | Minimum | Cap) and rule.component is not None:
        return rule.model_copy(update={"component": linked(rule.component)})
    if isinstance(rule, ReplaceLowest):
        return rule.model_copy(
            update={"source": linked(rule.source), "targets": [linked(t) for t in rule.targets]}
        )
    return rule


def link_rules(rules: list[GradingRule], components: list[Component]) -> list[GradingRule]:
    """``rules`` linked to ``components`` (``link_rule``); ``ValueError`` for any that names a
    component the scheme does not have."""
    return [link_rule(rule, components) for rule in rules]


def settle_rules(rules: list[GradingRule], components: list[Component]) -> list[GradingRule]:
    """``rules`` as read from a Syllabus, linked to ``components``; one that names a component
    the scheme does not have is kept as ``uncomputed``, with its sentence (or, lacking one, its
    plain English), so it is still quoted and never silently ignored."""
    settled = []
    for rule in rules:
        try:
            settled.append(link_rule(rule, components))
        except ValueError:
            sentence = rule.source_text or describe_rule(rule)
            settled.append(Uncomputed(kind="uncomputed", source_text=sentence))
    return settled


def check_scale(letters: list[ScaleLetter]) -> None:
    """``ValueError`` when a letter is listed twice."""
    for i, letter in enumerate(letters):
        if any(same_name(letter.letter, other.letter) for other in letters[:i]):
            raise ValueError(f"the letter {letter.letter!r} is listed twice")


def percent(value: float) -> str:
    """A percent as the owner reads it: "30%", "12.5%"."""
    return f"{round(value, 2):g}%"


def weights_total(components: list[Component]) -> float:
    return math.fsum(c.weight for c in components)


def weights_add_up(components: list[Component]) -> bool:
    return abs(weights_total(components) - 1) <= WEIGHTS_TOLERANCE


def weights_note(components: list[Component]) -> str | None:
    """The flag for weights that do not add up to 100%; None when they do."""
    if weights_add_up(components):
        return None
    return (
        f"The weights add up to {percent(weights_total(components) * 100)}, not 100%. "
        "Please check them."
    )


def describe_rule(rule: GradingRule) -> str:
    """A computed rule in plain English ("only the best 10 Homework grades count"); an
    uncomputed one is its sentence."""
    match rule:
        case DropLowest(component=c, n=1):
            return f"the lowest {c} grade is dropped"
        case DropLowest(component=c, n=n):
            return f"the {n} lowest {c} grades are dropped"
        case KeepBest(component=c, n=n):
            return f"only the best {n} {c} grades count"
        case ReplaceLowest(source=source, targets=targets, only_if_higher=if_higher):
            target = (
                f"the lowest {targets[0]} grade"
                if len(targets) == 1
                else f"the lowest of {', '.join(targets)}"
            )
            return (
                f"{source} replaces {target} if higher"
                if if_higher
                else f"{source} always replaces {target}"
            )
        case Cap(component=None, max_percent=most):
            return f"the course grade is capped at {percent(most)}"
        case Cap(component=c, max_percent=most):
            return f"{c} is capped at {percent(most)}"
        case Bonus(points=points, cap=cap):
            capped = f", up to a course grade of {percent(cap)}" if cap is not None else ""
            return f"up to {percent(points)} extra credit{capped}"
        case Minimum(component=c, percent=least, consequence=then):
            if then.casefold() == "fail":
                return f"at least {percent(least)} on {c} is needed to pass"
            return f"under {percent(least)} on {c} caps the grade at {then}"
        case Uncomputed(source_text=sentence):
            return f'"{sentence}"'
    raise ValueError(f"no plain English for {rule!r}")  # pragma: no cover


def scheme_lines(
    components: list[Component], rules: list[GradingRule], scale: list[ScaleLetter]
) -> list[str]:
    """The scheme in plain English, as the ingestion summary reads it back: the
    weights (flagged when they do not add up to 100%), the computed rules, each uncomputed rule
    quoted, and the scale, highest first. Nothing for a part the scheme lacks."""
    lines = []
    if components:
        weights = ", ".join(f"{c.name} {percent(c.weight * 100)}" for c in components)
        lines.append(f"Grading: {weights}.")
        note = weights_note(components)
        if note:
            lines.append(note)
    computed = [describe_rule(r) for r in rules if not isinstance(r, Uncomputed)]
    if computed:
        lines.append(f"Rules: {'; '.join(computed)}.")
    lines.extend(
        f"A rule I can't compute: {describe_rule(r)}" for r in rules if isinstance(r, Uncomputed)
    )
    if scale:
        letters = sorted(scale, key=lambda s: -s.min_percent)
        cutoffs = ", ".join(f"{s.letter} {percent(s.min_percent)}" for s in letters)
        lines.append(f"Scale: {cutoffs}.")
    return lines
