"""What an item's run left stored: the owner's Courses (with their Purge date, ``purge_after``),
Deadlines, Grades, grading schemes (Grading Components and Grading Rules), Grading Scales and
Pending Actions, and the fake calendar's events, as plain JSON rows for the outcome comparison
(see ``scoring``).

An item's ``expected_state`` lists rows of any of these kinds with any of the fields below; the
scorer matches each listed kind as a whole list. Ids are strings, so a ``{deadline:…}``,
``{course:…}`` or ``{syllabus:…}`` reference resolves to one; datetimes and dates are ISO.
"""

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Course,
    Deadline,
    GradeRow,
    GradingComponent,
    GradingRuleRow,
    GradingScaleLetter,
    PendingAction,
)
from evals.fake_calendar import FakeCalendar

# Every field each kind of row has: an expected end state may name only these.
FIELDS: dict[str, frozenset[str]] = {
    "courses": frozenset(
        {
            "id",
            "code",
            "name",
            "term",
            "instructor",
            "term_start_date",
            "term_end_date",
            "purge_after",
        }
    ),
    "deadlines": frozenset(
        {
            "id",
            "course",
            "course_id",
            "document_id",
            "title",
            "type",
            "due_at",
            "time_assumed",
            "week_number",
            "weekday",
            "calendar_event_id",
        }
    ),
    "grades": frozenset({"id", "course", "course_id", "component", "label", "score", "max_score"}),
    "grading_components": frozenset({"id", "course", "course_id", "name", "weight"}),
    "grading_rules": frozenset({"id", "course", "course_id", "kind", "params", "source_text"}),
    "grading_scale": frozenset({"id", "course", "course_id", "letter", "min_percent"}),
    "pending_actions": frozenset({"id", "action_type", "payload", "summary", "status"}),
    "calendar_events": frozenset({"id", "summary", "start", "end", "description", "location"}),
}


def _plain(value: Any) -> Any:
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    return value


def _row(**fields: Any) -> dict[str, Any]:
    return {name: _plain(value) for name, value in fields.items()}


def _event_time(value: dict[str, Any] | None) -> str | None:
    if not value:
        return None
    found = value.get("dateTime") or value.get("date")
    return str(found) if found is not None else None


def calendar_events(calendar: FakeCalendar) -> list[dict[str, Any]]:
    return [
        _row(
            id=event["id"],
            summary=event.get("summary"),
            start=_event_time(event.get("start")),
            end=_event_time(event.get("end")),
            description=event.get("description"),
            location=event.get("location"),
        )
        for event in calendar.events
    ]


async def read_end_state(
    session: AsyncSession, user_id: uuid.UUID, calendar: FakeCalendar
) -> dict[str, list[dict[str, Any]]]:
    """The owner's stored rows of every kind, oldest first (grading components and rules in
    their Course's order), and the calendar's events."""
    courses = (
        await session.execute(
            select(Course).where(Course.user_id == user_id).order_by(Course.created_at)
        )
    ).scalars()
    codes: dict[uuid.UUID, str] = {}
    course_rows = []
    for c in courses:
        codes[c.id] = c.code
        course_rows.append(
            _row(
                id=c.id,
                code=c.code,
                name=c.name,
                term=c.term,
                instructor=c.instructor,
                term_start_date=c.term_start_date,
                term_end_date=c.term_end_date,
                purge_after=c.purge_after,
            )
        )
    deadlines = (
        await session.execute(
            select(Deadline).where(Deadline.user_id == user_id).order_by(Deadline.created_at)
        )
    ).scalars()
    grades = (
        await session.execute(
            select(GradeRow, GradingComponent.name)
            .join(GradingComponent, GradingComponent.id == GradeRow.component_id)
            .where(GradeRow.user_id == user_id)
            .order_by(GradeRow.created_at)
        )
    ).all()
    components = (
        await session.execute(
            select(GradingComponent)
            .where(GradingComponent.user_id == user_id)
            .order_by(GradingComponent.course_id, GradingComponent.position)
        )
    ).scalars()
    rules = (
        await session.execute(
            select(GradingRuleRow)
            .where(GradingRuleRow.user_id == user_id)
            .order_by(GradingRuleRow.course_id, GradingRuleRow.position)
        )
    ).scalars()
    scale = (
        await session.execute(
            select(GradingScaleLetter)
            .where(GradingScaleLetter.user_id == user_id)
            .order_by(GradingScaleLetter.created_at)
        )
    ).scalars()
    pending = (
        await session.execute(
            select(PendingAction)
            .where(PendingAction.user_id == user_id)
            .order_by(PendingAction.created_at)
        )
    ).scalars()
    return {
        "courses": course_rows,
        "deadlines": [
            _row(
                id=d.id,
                course=codes.get(d.course_id),
                course_id=d.course_id,
                document_id=d.document_id,
                title=d.title,
                type=d.type,
                due_at=d.due_at,
                time_assumed=d.time_assumed,
                week_number=d.week_number,
                weekday=d.weekday,
                calendar_event_id=d.calendar_event_id,
            )
            for d in deadlines
        ],
        "grades": [
            _row(
                id=g.id,
                course=codes.get(g.course_id),
                course_id=g.course_id,
                component=component,
                label=g.label,
                score=g.score,
                max_score=g.max_score,
            )
            for g, component in grades
        ],
        "grading_components": [
            _row(
                id=c.id,
                course=codes.get(c.course_id),
                course_id=c.course_id,
                name=c.name,
                weight=c.weight,
            )
            for c in components
        ],
        "grading_rules": [
            _row(
                id=r.id,
                course=codes.get(r.course_id),
                course_id=r.course_id,
                kind=r.kind,
                params=r.params,
                source_text=r.source_text,
            )
            for r in rules
        ],
        "grading_scale": [
            _row(
                id=x.id,
                course=codes.get(x.course_id),
                course_id=x.course_id,
                letter=x.letter,
                min_percent=x.min_percent,
            )
            for x in scale
        ],
        "pending_actions": [
            _row(
                id=p.id,
                action_type=p.action_type,
                payload=p.payload,
                summary=p.summary,
                status=p.status,
            )
            for p in pending
        ],
        "calendar_events": calendar_events(calendar),
    }
