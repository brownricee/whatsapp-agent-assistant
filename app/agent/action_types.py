"""The Pending Action types: what each kind of change needing the user's yes does.

Each has a payload model (what the model passes to ``propose_action``), a ``prepare`` step (reads
Calendar, returns the stored snapshot and the summary the user says yes to) and an ``execute``
step (runs on the yes, from the snapshot alone). ``prepare`` raises ``ToolError`` for a request
that cannot be done, or ``Refused`` when nothing should be proposed but the model gets an ordinary
result (a Conflict in the way).

- ``delete_event``: delete one event. There is deliberately no direct delete tool.
- ``update_event``: move or edit a user-owned event (Bot-created ones go through
  ``update_event`` the tool). Same fields, length rule and Conflict check as the tool; the
  Conflict check runs again on the yes.
- ``bulk_create_events``: add more than 3 events at once, each a Bot-created Event. A failed insert
  does not stop the rest; the result says which were and were not created.

``add_deadlines_to_calendar`` is in ``deadline_events``; the registry of all of them is
``pending_actions.ACTION_TYPES``.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agent.create_tools import DEFAULT_DURATION, ENDS_BEFORE_START, conflict_refusal
from app.agent.event_text import clock_label, day_label, describe_event
from app.agent.tools import ToolContext, ToolError
from app.agent.update_tools import (
    NO_SUCH_EVENT,
    ONLY_THIS_OCCURRENCE,
    PlannedUpdate,
    UpdateEventInput,
    apply_update,
    move_conflicts,
    plan_update,
)
from app.core.dates import DateResolutionError, add_duration, resolve_datetime
from app.integrations.google_calendar import CalendarError, GoogleAccessLost
from app.user_calendar import Event

MAX_BULK_EVENTS = 50
MAX_WEEKS = 26  # how far one bulk item may repeat weekly


@dataclass(frozen=True)
class Prepared:
    payload: dict[str, Any]  # stored on the row: what execute needs, plus a snapshot
    summary: str  # what will happen, for the user, e.g. "Delete Dentist on Friday, ..."


@dataclass(frozen=True)
class Outcome:
    ok: bool  # executed; False: failed for good (the row ends ``failed``)
    result: dict[str, Any]  # stored on the row and shown to the model


class Refused(Exception):  # noqa: N818 - an answer, not a failure
    """Nothing is proposed; ``result`` goes back to the model as an ordinary tool result."""

    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        super().__init__("refused")


@dataclass(frozen=True)
class ActionType[P: BaseModel]:
    name: str
    payload_model: type[P]
    prepare: Callable[[ToolContext, P], Awaitable[Prepared]]
    execute: Callable[[ToolContext, dict[str, Any]], Awaitable[Outcome]]


def _when(start: datetime, end: datetime, all_day: bool) -> str:
    """ "Friday, Nov 20, 2026, 3:00 PM - 4:00 PM", or "... (all day)"."""
    day = day_label(start.date())
    if all_day:
        return f"{day} (all day)"
    return f"{day}, {clock_label(start)} - {clock_label(end)}"


def _kind_and_owner(event: Event) -> str:
    """ "event, the user's own", "recurring event occurrence, added by you" and the like."""
    kind = "recurring event occurrence" if event.recurring else "event"
    owner = "added by you" if event.bot_created else "the user's own"
    return f"{kind}, {owner}"


def _gone(title: str, what: str) -> Outcome:
    return Outcome(
        False,
        {
            "error": "event_gone",
            "note": (
                f"{title} was already gone from the calendar (deleted or moved elsewhere), so "
                f"nothing was {what}. Tell the user."
            ),
        },
    )


# --- delete_event -------------------------------------------------------------------------------


class DeleteEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)


class DeleteEventSnapshot(BaseModel):
    event_id: str
    title: str
    start: datetime
    end: datetime
    all_day: bool


async def _prepare_delete(ctx: ToolContext, payload: DeleteEventPayload) -> Prepared:
    event = await ctx.calendar.event(payload.event_id)
    if event is None:
        raise ToolError(NO_SUCH_EVENT)
    snapshot = DeleteEventSnapshot(
        event_id=event.id,
        title=event.title,
        start=event.start,
        end=event.end,
        all_day=event.all_day,
    )
    return Prepared(
        payload=snapshot.model_dump(mode="json"),
        summary=(
            f"Delete {event.title} on {_when(event.start, event.end, event.all_day)} "
            f"({_kind_and_owner(event)})"
        ),
    )


async def _execute_delete(ctx: ToolContext, payload: dict[str, Any]) -> Outcome:
    snapshot = DeleteEventSnapshot.model_validate(payload)
    if await ctx.calendar.delete(snapshot.event_id):
        return Outcome(True, {"deleted": snapshot.title})
    return _gone(snapshot.title, "deleted")


DELETE_EVENT = ActionType(
    name="delete_event",
    payload_model=DeleteEventPayload,
    prepare=_prepare_delete,
    execute=_execute_delete,
)


# --- update_event -------------------------------------------------------------------------------


class UpdateEventPayload(UpdateEventInput):
    """The ``update_event`` tool's fields, strictly: an unknown field is refused."""

    model_config = ConfigDict(extra="forbid")


class UpdateEventSnapshot(BaseModel):
    event_id: str
    title: str  # as it was when proposed
    start: datetime
    end: datetime
    all_day: bool
    recurring: bool
    new_title: str | None
    new_start: datetime | None
    new_end: datetime | None
    location: str | None
    description: str | None
    allow_conflicts: bool


def _update_summary(planned: PlannedUpdate) -> str:
    event = planned.event
    was = _when(event.start, event.end, event.all_day)
    changes = []
    if planned.title is not None:
        changes.append(f'rename it to "{planned.title}"')
    if planned.location is not None:
        changes.append(f"set its place to {planned.location}")
    if planned.description is not None:
        changes.append("replace its notes")
    if planned.start is not None and planned.end is not None:
        head = (
            f"Move {event.title} ({_kind_and_owner(event)}) from {was} to "
            f"{_when(planned.start, planned.end, False)}"
        )
        return "; ".join([head, *changes])
    return f"Change {event.title} on {was} ({_kind_and_owner(event)}): " + "; ".join(changes)


async def _prepare_update(ctx: ToolContext, payload: UpdateEventPayload) -> Prepared:
    planned = await plan_update(ctx, payload)
    event = planned.event
    if planned.start is not None and planned.end is not None and not payload.allow_conflicts:
        found = await move_conflicts(ctx, event.id, planned.start, planned.end)
        refused = conflict_refusal(found, key="proposed", done="proposed", verb="move")
        if refused is not None:
            raise Refused(refused)
    snapshot = UpdateEventSnapshot(
        event_id=event.id,
        title=event.title,
        start=event.start,
        end=event.end,
        all_day=event.all_day,
        recurring=event.recurring,
        new_title=planned.title,
        new_start=planned.start,
        new_end=planned.end,
        location=planned.location,
        description=planned.description,
        allow_conflicts=payload.allow_conflicts,
    )
    return Prepared(payload=snapshot.model_dump(mode="json"), summary=_update_summary(planned))


async def _execute_update(ctx: ToolContext, payload: dict[str, Any]) -> Outcome:
    snapshot = UpdateEventSnapshot.model_validate(payload)
    event = await ctx.calendar.event(snapshot.event_id)
    if event is None:
        return _gone(snapshot.title, "changed")
    if (event.start, event.end, event.all_day) != (snapshot.start, snapshot.end, snapshot.all_day):
        # Moved or changed in Google since the proposal: the new times were worked out from the
        # old ones, so carrying them out now could be wrong.
        return Outcome(
            False,
            {
                "error": "event_changed",
                "now": describe_event(event),
                "note": (
                    f"{snapshot.title} was changed in the calendar since this was proposed, so "
                    "nothing was changed. Tell the user its current time and, if they still want "
                    "it changed, propose it again."
                ),
            },
        )
    start, end = snapshot.new_start, snapshot.new_end
    if start is not None and end is not None and not snapshot.allow_conflicts:
        # The calendar may have filled up since the proposal: check again before moving.
        found = await move_conflicts(ctx, event.id, start, end)
        refused = conflict_refusal(found, key="updated", done="changed", verb="move")
        if refused is not None:
            error = "conflict_check_incomplete" if refused.get("truncated") else "conflicts"
            return Outcome(False, {"error": error, **refused})
    planned = PlannedUpdate(
        event, snapshot.new_title, start, end, snapshot.location, snapshot.description
    )
    patched = await apply_update(ctx, planned)
    result: dict[str, Any] = {"updated": describe_event(patched)}
    if event.recurring:
        result["note"] = ONLY_THIS_OCCURRENCE
    return Outcome(True, result)


UPDATE_EVENT = ActionType(
    name="update_event",
    payload_model=UpdateEventPayload,
    prepare=_prepare_update,
    execute=_execute_update,
)


# --- bulk_create_events -------------------------------------------------------------------------


class BulkEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    start: str = Field(min_length=1)
    end: str | None = None
    description: str | None = None
    location: str | None = None
    repeat_weekly: int = Field(default=1, ge=1, le=MAX_WEEKS)  # this many weeks in a row


class BulkCreateEventsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[BulkEvent] = Field(min_length=1, max_length=MAX_BULK_EVENTS)


class PlannedEvent(BaseModel):
    title: str
    start: datetime
    end: datetime
    description: str | None
    location: str | None


class BulkCreateSnapshot(BaseModel):
    events: list[PlannedEvent]


def _plan_bulk_event(ctx: ToolContext, n: int, given: BulkEvent) -> tuple[list[PlannedEvent], bool]:
    """Item ``n`` (1-based) with its times resolved, once per week it repeats (same wall-clock
    time each week); True when its end was assumed."""
    title = given.title.strip()
    if not title:
        raise ToolError(f"Event {n} has no title. Ask the user what to call it.")
    try:
        start = resolve_datetime(given.start, now=ctx.now, tz=ctx.tz)
        end = resolve_datetime(given.end, now=ctx.now, tz=ctx.tz) if given.end else None
    except DateResolutionError as exc:
        raise ToolError(f"Event {n}: {exc}. Ask the user when they mean; do not guess.") from None
    assumed = end is None
    end = end or add_duration(start, DEFAULT_DURATION)
    if end <= start:
        raise ToolError(f"Event {n}: {ENDS_BEFORE_START}")
    weekly = [
        PlannedEvent(
            title=title,
            start=add_duration(start, timedelta(weeks=week)),
            end=add_duration(end, timedelta(weeks=week)),
            description=given.description,
            location=given.location,
        )
        for week in range(given.repeat_weekly)
    ]
    return weekly, assumed


async def _prepare_bulk(ctx: ToolContext, payload: BulkCreateEventsPayload) -> Prepared:
    planned = [_plan_bulk_event(ctx, n, e) for n, e in enumerate(payload.events, start=1)]
    events = sorted((e for weekly, _ in planned for e in weekly), key=lambda e: e.start)
    if not 2 <= len(events) <= MAX_BULK_EVENTS:
        raise ToolError(
            f"bulk_create_events takes 2 to {MAX_BULK_EVENTS} events in all, repeats included; "
            f"this is {len(events)}. For one event use create_event; for more, split the request."
        )
    listed = "; ".join(f"{e.title}, {_when(e.start, e.end, False)}" for e in events)
    summary = f"Add {len(events)} events: {listed}"
    if any(assumed for _, assumed in planned):
        summary += " (1 hour long where no end was given)"
    return Prepared(BulkCreateSnapshot(events=events).model_dump(mode="json"), summary)


async def _execute_bulk(ctx: ToolContext, payload: dict[str, Any]) -> Outcome:
    snapshot = BulkCreateSnapshot.model_validate(payload)
    created: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    access_lost = False
    for planned in snapshot.events:
        not_created = {
            "title": planned.title,
            "date": day_label(planned.start.date()),
            "time": f"{clock_label(planned.start)} - {clock_label(planned.end)}",
        }
        if access_lost:
            failed.append({**not_created, "reason": "not tried: Google access was lost"})
            continue
        try:
            event = await ctx.calendar.insert(
                title=planned.title,
                start=planned.start,
                end=planned.end,
                description=planned.description,
                location=planned.location,
            )
        except CalendarError as exc:
            failed.append({**not_created, "reason": f"Google Calendar error ({exc.reason})"})
            continue
        except GoogleAccessLost:
            # Settle the action with what was done, so a later yes cannot create duplicates.
            access_lost = True
            failed.append({**not_created, "reason": "Google access was lost"})
            continue
        created.append(describe_event(event))
    result: dict[str, Any] = {"created": created, "failed": failed}
    if failed:
        result["partial"] = bool(created)
        result["note"] = (
            f"{len(failed)} of {len(snapshot.events)} events were not created (listed under "
            "failed); the rest were. Tell the user exactly which were and were not added."
        )
        if access_lost:
            result["note"] += " Google access was lost: the user needs to link Google again."
    return Outcome(bool(created), result)


BULK_CREATE_EVENTS = ActionType(
    name="bulk_create_events",
    payload_model=BulkCreateEventsPayload,
    prepare=_prepare_bulk,
    execute=_execute_bulk,
)


EVENT_ACTION_TYPES: tuple[ActionType[Any], ...] = (DELETE_EVENT, UPDATE_EVENT, BULK_CREATE_EVENTS)
