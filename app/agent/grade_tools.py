"""Grades by text, and "what do I need?".

``record_grade`` stores a Grade the owner reports ("got 42/50 on quiz 3"), in place of the one
with the same component and label, and echoes it so the reply can confirm it; ``remove_grade``
deletes one entered by mistake. ``calculate_needed_score`` answers "what do I need on the final
to get an A?" with ``app.grading.calculator`` and writes the answer itself: the model never does
the arithmetic, applying the Course's Grading Rules; an answer for a Course with a rule it cannot
compute ends by quoting it. A letter the Grading Scale lacks (the target, or one a ``minimum``
caps the grade at) is asked for, never assumed. What-ifs count in the calculation only and are
never stored.
"""

from itertools import count
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.agent.grading_tools import CourseInput, one_course
from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import Course
from app.grading.calculator import Grade, MissingCutoff, Needed, needed_score
from app.grading.scheme import (
    Component,
    ScaleLetter,
    Uncomputed,
    UnknownComponent,
    find_component,
    percent,
    same_name,
    tidy,
    weights_note,
)
from app.grading.store import StoredScheme, delete_grade, load_grades, load_scheme, store_grade
from app.ingestion.pipeline import course_label


def _described_grade(grade: Grade) -> dict[str, Any]:
    return {
        "component": grade.component,
        "label": grade.label,
        "score": grade.score,
        "max_score": grade.max_score,
        "percent": percent(grade.percent),
    }


async def _components(ctx: ToolContext, course: Course) -> list[Component]:
    """The Course's components; a ``ToolError`` when it has none."""
    return _with_components(course, await load_scheme(ctx.session, ctx.user_id, course.id))


def _with_components(course: Course, scheme: StoredScheme) -> list[Component]:
    """The scheme's components; a ``ToolError`` when it has none."""
    components = scheme.components
    if not components:
        raise ToolError(
            f"No grading scheme is stored for {course_label(course)}. Ask the user for its "
            "components and weights and store them with set_grading_scheme."
        )
    return components


def _unknown_component(course: Course, name: str, components: list[Component]) -> ToolError:
    names = ", ".join(c.name for c in components)
    return ToolError(
        f"{course_label(course)} has no component {name!r}; its components are {names}. Ask "
        "the user which one they mean."
    )


class _ComponentInput(CourseInput):
    component: str = Field(description="The grading component, as get_grading_scheme names it.")
    label: str = Field(description="Which grade within it, as the user names it: 'Quiz 3'.")

    @field_validator("component", "label")
    @classmethod
    def _tidy(cls, value: str) -> str:
        return tidy(value)


class RecordGradeInput(_ComponentInput):
    score: float = Field(ge=0, description="The points the user got: 42 in '42/50'.")
    max_score: float = Field(gt=0, description="The points it is out of: 50 in '42/50'; 100 "
                             "for a percent.")  # fmt: skip


async def record_grade(ctx: ToolContext, args: RecordGradeInput) -> dict[str, Any]:
    course = await one_course(ctx, args)
    components = await _components(ctx, course)
    grade = Grade(args.component, args.label, args.score, args.max_score)
    try:
        stored, replaced = await store_grade(ctx.session, ctx.user_id, course.id, grade)
    except UnknownComponent:
        raise _unknown_component(course, args.component, components) from None
    await ctx.session.commit()
    return {
        "course": course_label(course),
        "recorded": _described_grade(stored),
        "replaced": None if replaced is None else _described_grade(replaced),
    }


RECORD_GRADE = Tool(
    name="record_grade",
    description=(
        'Store a grade the user reports: "got 42/50 on quiz 3 in CS 429". The component is '
        "one of the course's grading components (get_grading_scheme); the label names the "
        "grade within it. Reporting a label again replaces the stored grade. Read the "
        "recorded grade back to the user so they can correct it, and mention the replaced one "
        "if any."
    ),
    input_model=RecordGradeInput,
    handler=record_grade,
    changes_state=True,
)


class RemoveGradeInput(_ComponentInput):
    pass


async def remove_grade(ctx: ToolContext, args: RemoveGradeInput) -> dict[str, Any]:
    course = await one_course(ctx, args)
    components = await _components(ctx, course)
    try:
        removed = await delete_grade(
            ctx.session, ctx.user_id, course.id, args.component, args.label
        )
    except UnknownComponent:
        raise _unknown_component(course, args.component, components) from None
    if removed is None:
        raise ToolError(
            f"{course_label(course)} has no {args.component} grade labelled {args.label!r}. "
            "Nothing was removed."
        )
    await ctx.session.commit()
    return {"course": course_label(course), "removed": _described_grade(removed)}


REMOVE_GRADE = Tool(
    name="remove_grade",
    description="Delete a grade the user entered by mistake, by its component and label.",
    input_model=RemoveGradeInput,
    handler=remove_grade,
    changes_state=True,
)


class WhatIf(BaseModel):
    component: str = Field(description="The grading component of the hypothetical score.")
    label: str | None = Field(
        default=None,
        description="The grade it stands for, to replace a stored one ('Quiz 3'); leave out "
        "for one not yet graded.",
    )
    score: float = Field(ge=0, description="The hypothetical points.")
    max_score: float = Field(gt=0, description="The points it is out of; 100 for a percent.")


class CalculateNeededScoreInput(CourseInput):
    target: str = Field(
        description="The goal: a letter exactly as the user says it ('A', 'B+') or a percent "
        "('85')."
    )
    component: str | None = Field(
        default=None,
        description="The one component to solve for when the user names it ('on the final'); "
        "leave out to solve across all the remaining work.",
    )
    what_ifs: list[WhatIf] = Field(
        default_factory=list,
        description="Hypothetical scores the user asks about ('if I get 90 on the midterm'). "
        "They count in this calculation only and are never stored.",
    )


def _percent_target(target: str) -> float | None:
    """A target given as a percent ("85", "85%"); None for a letter."""
    try:
        value = float(target.removesuffix("%").strip())
    except ValueError:
        return None
    if not 0 <= value <= 100:
        raise ToolError(f"A target of {target} is not a percent from 0 to 100.")
    return value


def _letter(scale: list[ScaleLetter], letter: str) -> ScaleLetter | None:
    return next((s for s in scale if same_name(s.letter, letter)), None)


def _answer(course: Course, goal: str, needed: Needed, named: bool, graded: bool) -> str:
    """The answer the reply gives, worked out from ``needed``."""
    where = course_label(course)
    if not needed.solved:
        stands = f"everything in {where} is graded, and the course stands at {percent(needed.best)}"
        if needed.status == "already_secured":
            return f"{goal} is already secured: {stands}."
        return f"{goal} is not reachable: {stands}."
    first, rest = needed.solved[0], needed.solved[1:]
    if named:
        on = f"your next {first} grade" if graded else first
        if rest:
            on += f" (and the same on the remaining {', '.join(rest)})"
    else:
        on = first if not rest else f"average across the remaining {', '.join(needed.solved)}"
    if needed.percent is not None:
        return f"To reach {goal} in {where} you need {percent(needed.percent)} on {on}."
    if needed.status == "already_secured":
        return (
            f"{goal} in {where} is already secured: even 0% on {on} gives {percent(needed.worst)}."
        )
    return f"{goal} is not reachable in {where}: even 100% on {on} gives {percent(needed.best)}."


async def calculate_needed_score(
    ctx: ToolContext, args: CalculateNeededScoreInput
) -> dict[str, Any]:
    course = await one_course(ctx, args)
    scheme = await load_scheme(ctx.session, ctx.user_id, course.id)
    components = _with_components(course, scheme)
    target = _percent_target(args.target)
    if target is None:
        letter = _letter(scheme.scale, args.target)
        if letter is None:
            return _needs_cutoff(course, scheme, args.target)
        target, goal = letter.min_percent, f"{letter.letter} ({percent(letter.min_percent)})"
    else:
        goal = percent(target)
    grades = await load_grades(ctx.session, ctx.user_id, course.id)
    unlabelled = count(1)
    try:
        what_ifs = [
            Grade(
                find_component(components, w.component),
                w.label or f"what-if {next(unlabelled)}",
                w.score,
                w.max_score,
            )
            for w in args.what_ifs
        ]
        needed = needed_score(
            components, grades, target, args.component, what_ifs, scheme.rules, scheme.scale
        )
    except UnknownComponent as exc:
        raise _unknown_component(course, exc.name, components) from None
    except MissingCutoff as exc:
        return _needs_cutoff(course, scheme, exc.letter)
    named = args.component is not None
    graded = named and any(same_name(g.component, needed.solved[0]) for g in grades + what_ifs)
    result: dict[str, Any] = {
        "course": course_label(course),
        "target": goal,
        "status": needed.status,
        "answer": " ".join(
            [_answer(course, goal, needed, named, graded), *_uncomputed_notes(scheme)]
        ),
    }
    if what_ifs:
        result["what_ifs_counted"] = [
            f"{w.component} {w.label}: {w.score:g}/{w.max_score:g}" for w in what_ifs
        ]
    return {**result, **_notes(scheme)}


def _needs_cutoff(course: Course, scheme: StoredScheme, letter: str) -> dict[str, Any]:
    """The result asking for ``letter``'s cutoff, which the target or a ``minimum`` needs."""
    return {
        **_notes(scheme),
        "course": course_label(course),
        "needs_cutoff": letter,
        "scale": [
            {"letter": s.letter, "min_percent": percent(s.min_percent)} for s in scheme.scale
        ],
        "message": (
            f"The {course_label(course)} grading scale has no cutoff for {letter}. Ask the user "
            "for the minimum percent for it (and any other letters), store the scale with "
            "set_grading_scale, then calculate again. Never assume a cutoff."
        ),
    }


def _uncomputed_notes(scheme: StoredScheme) -> list[str]:
    """The sentence each answer ends with for each Grading Rule it cannot compute."""
    return [
        f"Note: this course also has a rule I can't compute: '{r.source_text}'"
        for r in scheme.rules
        if isinstance(r, Uncomputed)
    ]


def _notes(scheme: StoredScheme) -> dict[str, str]:
    """What every result for the Course must also say: weights that do not add up."""
    weights = weights_note(scheme.components)
    return {"weights_note": weights} if weights else {}


CALCULATE_NEEDED_SCORE = Tool(
    name="calculate_needed_score",
    description=(
        'What the user needs to reach a grade: "what do I need on the final to get an A?". '
        "Pass the target letter or percent, the component if they name one, and any "
        "hypothetical scores as what_ifs. The course's grading rules are applied. Give the user "
        "the answer exactly as it reads, with weights_note if present; never do the arithmetic "
        "yourself. If the result has needs_cutoff, ask the user for that letter's cutoff "
        "instead of answering."
    ),
    input_model=CalculateNeededScoreInput,
    handler=calculate_needed_score,
    changes_state=False,
)
