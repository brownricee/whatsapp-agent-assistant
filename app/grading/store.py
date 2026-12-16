"""A Course's grading scheme in the database: read it, replace its parts, and adopt one a
Syllabus states.

A Course has one grading scheme. The first Syllabus with weights sets it (with its rules); a
later one with different weights is reported ("Ignored a different grading scheme in this
file") and not stored. The Grading Scale is taken the same way: the first Syllabus that lists one
sets it. The owner corrects or replaces any part by text (``set_grading_scheme``,
``set_grading_scale``). The owner's Grades are kept against the components: one per component and
label, so reporting a label again corrects it. Every query is scoped by ``user_id``.
"""

import math
import uuid
from dataclasses import dataclass

from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import GradeRow, GradingComponent, GradingRuleRow, GradingScaleLetter
from app.grading.calculator import Grade
from app.grading.scheme import (
    Component,
    GradingRule,
    ScaleLetter,
    UnknownComponent,
    same_name,
    scheme_lines,
)

IGNORED_SCHEME = "Ignored a different grading scheme in this file."
IGNORED_SCALE = "Ignored a different grading scale in this file."


class _StoredRule(BaseModel):
    """A stored rule row read back as its primitive."""

    rule: GradingRule


@dataclass(frozen=True)
class StoredScheme:
    """A Course's stored grading scheme: components and rules in order, the scale highest
    first. Each part is empty while unknown."""

    components: list[Component]
    rules: list[GradingRule]
    scale: list[ScaleLetter]


async def load_scheme(
    session: AsyncSession, user_id: uuid.UUID, course_id: uuid.UUID
) -> StoredScheme:
    components = (
        await session.execute(
            select(GradingComponent)
            .where(GradingComponent.user_id == user_id, GradingComponent.course_id == course_id)
            .order_by(GradingComponent.position)
        )
    ).scalars()
    rules = (
        await session.execute(
            select(GradingRuleRow)
            .where(GradingRuleRow.user_id == user_id, GradingRuleRow.course_id == course_id)
            .order_by(GradingRuleRow.position)
        )
    ).scalars()
    scale = (
        await session.execute(
            select(GradingScaleLetter)
            .where(GradingScaleLetter.user_id == user_id, GradingScaleLetter.course_id == course_id)
            .order_by(GradingScaleLetter.min_percent.desc())
        )
    ).scalars()
    return StoredScheme(
        components=[Component(name=c.name, weight=c.weight) for c in components],
        rules=[
            _StoredRule(rule={**r.params, "kind": r.kind, "source_text": r.source_text}).rule
            for r in rules
        ],
        scale=[ScaleLetter(letter=s.letter, min_percent=s.min_percent) for s in scale],
    )


async def store_components(
    session: AsyncSession, user_id: uuid.UUID, course_id: uuid.UUID, components: list[Component]
) -> None:
    """Make ``components`` the Course's, in order. A component whose name it keeps (however
    cased or spaced) keeps its row, so what is stored against it stays; the others go."""
    rows = list(
        (
            await session.execute(
                select(GradingComponent).where(
                    GradingComponent.user_id == user_id, GradingComponent.course_id == course_id
                )
            )
        ).scalars()
    )
    kept = {
        id(row): component
        for row in rows
        for component in components
        if same_name(row.name, component.name)
    }
    for row in rows:
        if id(row) not in kept:
            await session.delete(row)
    await session.flush()
    for position, component in enumerate(components):
        existing = next((r for r in rows if kept.get(id(r)) is component), None)
        row = existing or GradingComponent(user_id=user_id, course_id=course_id)
        if existing is None:
            session.add(row)
        row.position, row.name, row.weight = position, component.name, component.weight
    await session.flush()


async def store_rules(
    session: AsyncSession, user_id: uuid.UUID, course_id: uuid.UUID, rules: list[GradingRule]
) -> None:
    """Make ``rules`` the Course's Grading Rules, in order."""
    await session.execute(
        delete(GradingRuleRow).where(
            GradingRuleRow.user_id == user_id, GradingRuleRow.course_id == course_id
        )
    )
    session.add_all(
        GradingRuleRow(
            user_id=user_id,
            course_id=course_id,
            position=position,
            kind=rule.kind,
            params=rule.model_dump(mode="json", exclude={"kind", "source_text"}),
            source_text=rule.source_text,
        )
        for position, rule in enumerate(rules)
    )
    await session.flush()


async def store_scale(
    session: AsyncSession, user_id: uuid.UUID, course_id: uuid.UUID, scale: list[ScaleLetter]
) -> None:
    """Make ``scale`` the Course's Grading Scale."""
    await session.execute(
        delete(GradingScaleLetter).where(
            GradingScaleLetter.user_id == user_id, GradingScaleLetter.course_id == course_id
        )
    )
    session.add_all(
        GradingScaleLetter(
            user_id=user_id, course_id=course_id, letter=s.letter, min_percent=s.min_percent
        )
        for s in scale
    )
    await session.flush()


async def adopt_syllabus_scheme(
    session: AsyncSession,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
    components: list[Component],
    rules: list[GradingRule],
    scale: list[ScaleLetter],
) -> list[str]:
    """Store the grading scheme a Syllabus of the Course states, unless the Course has one: the
    components with their rules, and the scale, each only if the Course has none yet. The
    lines of the reply that report it: what was stored in plain English (``scheme_lines``), and
    a note for a part that differs from the stored one and was ignored. A Syllabus whose
    weights differ from the Course's stores none of its scheme, not even a scale the Course
    lacks."""
    stored = await load_scheme(session, user_id, course_id)
    if components and stored.components and not _same_components(components, stored.components):
        return [IGNORED_SCHEME]
    adopted = StoredScheme([], [], [])
    ignored = []
    if components and not stored.components:
        await store_components(session, user_id, course_id, components)
        await store_rules(session, user_id, course_id, rules)
        adopted = StoredScheme(components, rules, [])
    if scale:
        if not stored.scale:
            await store_scale(session, user_id, course_id, scale)
            adopted = StoredScheme(adopted.components, adopted.rules, scale)
        elif not _same_scale(scale, stored.scale):
            ignored.append(IGNORED_SCALE)
    return scheme_lines(adopted.components, adopted.rules, adopted.scale) + ignored


def _same_components(a: list[Component], b: list[Component]) -> bool:
    return len(a) == len(b) and all(
        any(same_name(x.name, y.name) and math.isclose(x.weight, y.weight) for y in b) for x in a
    )


def _same_scale(a: list[ScaleLetter], b: list[ScaleLetter]) -> bool:
    return len(a) == len(b) and all(
        any(same_name(x.letter, y.letter) and math.isclose(x.min_percent, y.min_percent) for y in b)
        for x in a
    )


async def load_grades(
    session: AsyncSession, user_id: uuid.UUID, course_id: uuid.UUID
) -> list[Grade]:
    """The Course's Grades, each named by its component's name."""
    rows = await session.execute(
        select(GradeRow, GradingComponent.name)
        .join(GradingComponent, GradingComponent.id == GradeRow.component_id)
        .where(GradeRow.user_id == user_id, GradeRow.course_id == course_id)
        .order_by(GradingComponent.position, GradeRow.created_at)
    )
    return [_grade(row, name) for row, name in rows]


def _grade(row: GradeRow, component: str) -> Grade:
    return Grade(component=component, label=row.label, score=row.score, max_score=row.max_score)


async def _component(
    session: AsyncSession, user_id: uuid.UUID, course_id: uuid.UUID, name: str
) -> GradingComponent | None:
    rows = (
        await session.execute(
            select(GradingComponent).where(
                GradingComponent.user_id == user_id, GradingComponent.course_id == course_id
            )
        )
    ).scalars()
    return next((row for row in rows if same_name(row.name, name)), None)


async def _grade_row(
    session: AsyncSession, user_id: uuid.UUID, component: GradingComponent, label: str
) -> GradeRow | None:
    rows = (
        await session.execute(
            select(GradeRow).where(
                GradeRow.user_id == user_id, GradeRow.component_id == component.id
            )
        )
    ).scalars()
    return next((row for row in rows if same_name(row.label, label)), None)


async def store_grade(
    session: AsyncSession, user_id: uuid.UUID, course_id: uuid.UUID, grade: Grade
) -> tuple[Grade, Grade | None]:
    """Store ``grade``, in place of the component's Grade with that label (however cased or
    spaced) if it has one: the Grade as stored, and the one it replaced.
    ``UnknownComponent`` when the Course has no such component."""
    component = await _component(session, user_id, course_id, grade.component)
    if component is None:
        raise UnknownComponent(grade.component)
    row = await _grade_row(session, user_id, component, grade.label)
    replaced = None if row is None else _grade(row, component.name)
    if row is None:
        row = GradeRow(user_id=user_id, course_id=course_id, component_id=component.id)
        session.add(row)
    row.label, row.score, row.max_score = grade.label, grade.score, grade.max_score
    await session.flush()
    return _grade(row, component.name), replaced


async def delete_grade(
    session: AsyncSession,
    user_id: uuid.UUID,
    course_id: uuid.UUID,
    component_name: str,
    label: str,
) -> Grade | None:
    """Delete the component's Grade with that label: the Grade deleted, or None when there is
    none. ``UnknownComponent`` when the Course has no such component."""
    component = await _component(session, user_id, course_id, component_name)
    if component is None:
        raise UnknownComponent(component_name)
    row = await _grade_row(session, user_id, component, label)
    if row is None:
        return None
    await session.delete(row)
    await session.flush()
    return _grade(row, component.name)
