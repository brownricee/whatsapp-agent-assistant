"""Deadlines onto the calendar: the projection rule and the ``add_deadlines_to_calendar`` action.

The projection rule (one Deadline, one Bot-created Event):

- assignments, quizzes, projects and other: a zero-length Free (transparent) event at the due
  time, titled "CS 429: HW3 due";
- an exam with a stated time: a Busy event from its start to its stated end, or 1 hour when only
  a start is stated (such an exam needs checking);
- an exam with no stated time: an all-day Free event on its day.

``add_deadline`` with ``on_calendar`` creates its event at once (``insert_projected``), with no
Pending Action. ``add_deadlines_to_calendar`` takes 1 to N Deadline ids. ``plan_deadline_events``
snapshots the events they become; ingestion uses it directly to propose the confident Deadlines
of a Syllabus, and the agent through ``propose_action`` ("add those too"). A Deadline already on
the calendar, or still waiting for its date, is skipped. On the yes, each event is inserted and
its id written back to the Deadline at once; a failed insert does not stop the rest, as for
``bulk_create_events``. A Deadline gone since the proposal (removed, or Purged with its Course)
is listed under ``failed`` as no longer existing.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.action_types import ActionType, Outcome, Prepared, Refused
from app.agent.event_text import clock_label, day_label, describe_event, moment_label
from app.agent.tools import ToolContext, ToolError
from app.core.dates import add_duration, localize
from app.db.models import Course, Deadline, DeadlineType
from app.ingestion.deadlines import deadlines_count
from app.integrations.google_calendar import CalendarError, GoogleAccessLost
from app.user_calendar import Event, UserCalendar

MAX_DEADLINES = 100
EXAM_WITH_ONLY_A_START = timedelta(hours=1)
LISTED_UP_TO = 5  # a proposal of more Deadlines than this gives only their count


class PlannedDeadlineEvent(BaseModel):
    """The event one Deadline becomes. An all-day event runs from midnight (User Timezone) of its
    day to the next midnight."""

    deadline_id: uuid.UUID
    title: str
    start: datetime
    end: datetime
    all_day: bool
    free: bool  # shown as Free (transparent), so never a Conflict


def project_deadline(deadline: Deadline, code: str, tz: ZoneInfo) -> PlannedDeadlineEvent:
    """The event ``deadline`` (dated) of the Course ``code`` becomes, by the projection rule."""
    if deadline.due_at is None:
        raise ValueError("only a dated Deadline goes on the calendar")
    due = deadline.due_at.astimezone(tz)
    if deadline.type != DeadlineType.EXAM:
        return PlannedDeadlineEvent(
            deadline_id=deadline.id,
            title=f"{code}: {deadline.title} due",
            start=due,
            end=due,
            all_day=False,
            free=True,
        )
    title = f"{code}: {deadline.title}"
    if deadline.time_assumed:
        day = due.date()
        return PlannedDeadlineEvent(
            deadline_id=deadline.id,
            title=title,
            start=localize(datetime.combine(day, time(0)), tz),
            end=localize(datetime.combine(day + timedelta(days=1), time(0)), tz),
            all_day=True,
            free=True,
        )
    if deadline.due_end_time is not None:
        end = localize(datetime.combine(due.date(), deadline.due_end_time), tz)
    else:
        end = add_duration(due, EXAM_WITH_ONLY_A_START)
    return PlannedDeadlineEvent(
        deadline_id=deadline.id, title=title, start=due, end=end, all_day=False, free=False
    )


async def insert_projected(calendar: UserCalendar, planned: PlannedDeadlineEvent) -> Event:
    """Create the Bot-created Event ``planned``; writing its id back to the Deadline is the
    caller's."""
    start: datetime | date = planned.start
    end: datetime | date = planned.end
    if planned.all_day:
        start, end = planned.start.date(), planned.end.date()
    return await calendar.insert(
        title=planned.title, start=start, end=end, transparent=planned.free
    )


def _when(event: PlannedDeadlineEvent) -> str:
    if event.all_day:
        return f"{day_label(event.start.date())} (all day)"
    if event.start == event.end:
        return moment_label(event.start)
    return f"{moment_label(event.start)} - {clock_label(event.end)}"


class AddDeadlinesPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deadline_ids: list[str] = Field(min_length=1, max_length=MAX_DEADLINES)


class AddDeadlinesSnapshot(BaseModel):
    events: list[PlannedDeadlineEvent]
    skipped: list[str]  # titles of those left out: already on the calendar, or not dated yet


@dataclass(frozen=True)
class PlannedDeadlines:
    prepared: Prepared
    count: int  # Deadlines that will go on the calendar


async def plan_deadline_events(
    session: AsyncSession, user_id: uuid.UUID, tz: ZoneInfo, deadline_ids: Sequence[uuid.UUID]
) -> PlannedDeadlines:
    """The events the owner's Deadlines ``deadline_ids`` become, as the snapshot and summary of
    an ``add_deadlines_to_calendar`` proposal. ``ToolError`` for an id that is not one of theirs;
    ``Refused`` when none of them can be added (all on the calendar already, or undated)."""
    wanted = set(deadline_ids)
    rows = (
        await session.execute(
            select(Deadline, Course.code)
            .join(Course, Course.id == Deadline.course_id)
            .where(
                Deadline.user_id == user_id,
                Course.user_id == user_id,
                Deadline.id.in_(wanted),
            )
        )
    ).all()
    if len(rows) != len(wanted):
        raise ToolError(
            "Some of those are not the user's deadlines. Use ids from get_deadlines. Nothing was "
            "proposed."
        )
    on_calendar = sorted(d.title for d, _ in rows if d.calendar_event_id is not None)
    undated = sorted(d.title for d, _ in rows if d.calendar_event_id is None and d.due_at is None)
    events = sorted(
        (
            project_deadline(d, code, tz)
            for d, code in rows
            if d.calendar_event_id is None and d.due_at is not None
        ),
        key=lambda e: (e.start, e.title),
    )
    if not events:
        raise Refused(
            {
                "proposed": False,
                "already_on_calendar": on_calendar,
                "not_dated_yet": undated,
                "note": (
                    "Nothing was proposed: those deadlines are already on the calendar or have "
                    "no date yet. Tell the user."
                ),
            }
        )
    summary = f"Add {deadlines_count(len(events))} to your calendar"
    if len(events) <= LISTED_UP_TO:
        summary += ": " + "; ".join(f"{e.title}, {_when(e)}" for e in events)
    if on_calendar:
        summary += f" (already on it, skipped: {', '.join(on_calendar)})"
    if undated:
        summary += f" (no date yet, skipped: {', '.join(undated)})"
    snapshot = AddDeadlinesSnapshot(events=events, skipped=on_calendar + undated)
    return PlannedDeadlines(Prepared(snapshot.model_dump(mode="json"), summary), len(events))


def _ids(given: list[str]) -> list[uuid.UUID]:
    try:
        return [uuid.UUID(each) for each in given]
    except ValueError:
        raise ToolError(
            "Those are not deadline ids. Use ids from get_deadlines. Nothing was proposed."
        ) from None


async def _prepare(ctx: ToolContext, payload: AddDeadlinesPayload) -> Prepared:
    planned = await plan_deadline_events(
        ctx.session, ctx.user_id, ctx.tz, _ids(payload.deadline_ids)
    )
    return planned.prepared


async def _execute(ctx: ToolContext, payload: dict[str, Any]) -> Outcome:
    snapshot = AddDeadlinesSnapshot.model_validate(payload)
    ids = [e.deadline_id for e in snapshot.events]
    deadlines = {
        d.id: d
        for d in (
            await ctx.session.execute(
                select(Deadline).where(Deadline.user_id == ctx.user_id, Deadline.id.in_(ids))
            )
        ).scalars()
    }
    created: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    access_lost = False
    for planned in snapshot.events:
        deadline = deadlines.get(planned.deadline_id)
        not_created = {"title": planned.title, "when": _when(planned)}
        if deadline is None:  # removed, or Purged with its Course, since the proposal
            failed.append({**not_created, "reason": "the deadline no longer exists"})
            continue
        if deadline.calendar_event_id is not None:
            skipped.append({"title": planned.title, "reason": "already on the calendar"})
            continue
        if access_lost:
            failed.append({**not_created, "reason": "not tried: Google access was lost"})
            continue
        try:
            event = await insert_projected(ctx.calendar, planned)
        except CalendarError as exc:
            failed.append({**not_created, "reason": f"Google Calendar error ({exc.reason})"})
            continue
        except GoogleAccessLost:
            access_lost = True
            failed.append({**not_created, "reason": "Google access was lost"})
            continue
        # Written back at once, so whatever happens next this event is never made twice.
        deadline.calendar_event_id = event.id
        await ctx.session.commit()
        created.append(describe_event(event))
    result: dict[str, Any] = {"created": created, "failed": failed}
    if skipped:
        result["skipped"] = skipped
    if failed:
        result["partial"] = bool(created)
        result["note"] = (
            f"{len(failed)} of {len(snapshot.events)} deadlines were not added (listed under "
            "failed); the rest were. Tell the user exactly which were and were not added."
        )
        if access_lost:
            result["note"] += " Google access was lost: the user needs to link Google again."
    return Outcome(bool(created) or not failed, result)


ADD_DEADLINES_TO_CALENDAR = ActionType(
    name="add_deadlines_to_calendar",
    payload_model=AddDeadlinesPayload,
    prepare=_prepare,
    execute=_execute,
)
