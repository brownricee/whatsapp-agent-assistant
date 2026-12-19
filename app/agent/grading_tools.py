"""A Course's grading scheme by text.

``get_grading_scheme`` answers "how is CS 429 graded?": the components and weights, the Grading
Rules in plain English (an uncomputed one quoted word for word) and the Grading Scale.
``set_grading_scheme`` corrects or replaces the components (and the rules, when given), and
``set_grading_scale`` the scale. Input that does not validate (a negative weight, an unknown rule
kind, a rule naming a component the scheme lacks) is refused and nothing changes.
"""

from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.agent.deadline_tools import courses_with_code
from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import Course
from app.grading.scheme import (
    Component,
    GradingRule,
    ScaleLetter,
    check_components,
    check_scale,
    describe_rule,
    link_rules,
    percent,
    weights_add_up,
    weights_note,
)
from app.grading.store import (
    StoredScheme,
    load_scheme,
    store_components,
    store_rules,
    store_scale,
)
from app.ingestion.pipeline import course_label


class CourseInput(BaseModel):
    course_code: str = Field(description="The course code, e.g. 'CS 429'.")
    term: str | None = Field(
        default=None,
        description="The course's term, e.g. 'Fall 2026', only when the user has several "
        "courses with that code.",
    )


async def one_course(ctx: ToolContext, args: CourseInput, unchanged: str = "") -> Course:
    """The owner's one Course with the code (and term, if given)."""
    courses = await courses_with_code(ctx, args.course_code, args.term)
    if len(courses) > 1:
        labels = ", ".join(course_label(c) for c in courses)
        raise ToolError(
            f"The user has several {args.course_code} courses: {labels}. Ask which one they "
            f"mean and pass its term.{unchanged}"
        )
    return courses[0]


def _described(course: Course, scheme: StoredScheme) -> dict[str, Any]:
    """The scheme as the model is given it."""
    result: dict[str, Any] = {
        "course": course_label(course),
        "components": [
            {"name": c.name, "weight": percent(c.weight * 100)} for c in scheme.components
        ],
    }
    if scheme.components:
        result["weights_add_up"] = weights_add_up(scheme.components)
        note = weights_note(scheme.components)
        if note:
            result["weights_note"] = note
    result["rules"] = [{"kind": r.kind, "rule": describe_rule(r)} for r in scheme.rules]
    result["scale"] = [
        {"letter": s.letter, "min_percent": percent(s.min_percent)} for s in scheme.scale
    ]
    if not (scheme.components or scheme.rules or scheme.scale):
        result["message"] = (
            f"No grading scheme is stored for {course_label(course)}. Its syllabus did not "
            "state one; the user can give it (set_grading_scheme, set_grading_scale)."
        )
    return result


async def get_grading_scheme(ctx: ToolContext, args: CourseInput) -> dict[str, Any]:
    course = await one_course(ctx, args)
    return _described(course, await load_scheme(ctx.session, ctx.user_id, course.id))


GET_GRADING_SCHEME = Tool(
    name="get_grading_scheme",
    description=(
        'A course\'s grading scheme: "how is CS 429 graded?". Its components with their '
        "weights, its grading rules in plain English, and its letter scale. An uncomputed rule "
        "is quoted from the syllabus: give it to the user word for word. Say so when "
        "weights_add_up is false. A part that is empty is not stored."
    ),
    input_model=CourseInput,
    handler=get_grading_scheme,
    changes_state=False,
)


UNCHANGED = " Nothing was changed."


class SetGradingSchemeInput(CourseInput):
    components: list[Component] = Field(
        min_length=1,
        description="Every component of the course with its weight as a fraction (30% is 0.3); "
        "replaces the stored ones.",
    )
    rules: list[GradingRule] | None = Field(
        default=None,
        description=(
            "Every grading rule of the course; replaces the stored ones. Leave out to keep the "
            "stored rules; [] removes them. A rule is one of the kinds drop_lowest, keep_best, "
            "replace_lowest, cap, bonus or minimum, naming components as in components, or "
            "uncomputed with the rule's words."
        ),
    )

    @model_validator(mode="after")
    def _consistent(self) -> "SetGradingSchemeInput":
        check_components(self.components)
        if self.rules is not None:
            self.rules = link_rules(self.rules, self.components)
        return self


async def set_grading_scheme(ctx: ToolContext, args: SetGradingSchemeInput) -> dict[str, Any]:
    course = await one_course(ctx, args, UNCHANGED)
    rules = args.rules
    if rules is None:
        stored = (await load_scheme(ctx.session, ctx.user_id, course.id)).rules
        try:
            rules = link_rules(stored, args.components)
        except ValueError as exc:
            raise ToolError(
                f"The stored rules no longer fit: {exc}. Pass the rules too (or [] to drop "
                f"them).{UNCHANGED}"
            ) from None
    await store_components(ctx.session, ctx.user_id, course.id, args.components)
    await store_rules(ctx.session, ctx.user_id, course.id, rules)
    await ctx.session.commit()
    scheme = await load_scheme(ctx.session, ctx.user_id, course.id)
    return {"updated": True, **_described(course, scheme)}


SET_GRADING_SCHEME = Tool(
    name="set_grading_scheme",
    description=(
        "Correct or replace a course's grading components and weights (and its grading rules, "
        "when given), as the user states them. Pass every component, not only the changed "
        "ones. Read the stored scheme back to the user from the result, and say so when "
        "weights_add_up is false."
    ),
    input_model=SetGradingSchemeInput,
    handler=set_grading_scheme,
    changes_state=True,
)


class SetGradingScaleInput(CourseInput):
    letters: list[ScaleLetter] = Field(
        min_length=1,
        description="Every letter with its minimum percent, as the user gives them; replaces "
        "the stored scale.",
    )

    @model_validator(mode="after")
    def _unique(self) -> "SetGradingScaleInput":
        check_scale(self.letters)
        return self


async def set_grading_scale(ctx: ToolContext, args: SetGradingScaleInput) -> dict[str, Any]:
    course = await one_course(ctx, args, UNCHANGED)
    await store_scale(ctx.session, ctx.user_id, course.id, args.letters)
    await ctx.session.commit()
    scheme = await load_scheme(ctx.session, ctx.user_id, course.id)
    return {"updated": True, **_described(course, scheme)}


SET_GRADING_SCALE = Tool(
    name="set_grading_scale",
    description=(
        "Store or correct a course's letter scale: each letter exactly as the user writes it "
        "('A-') with its minimum percent. Pass every letter; it replaces the stored scale. "
        "Read the stored scale back to the user from the result."
    ),
    input_model=SetGradingScaleInput,
    handler=set_grading_scale,
    changes_state=True,
)
