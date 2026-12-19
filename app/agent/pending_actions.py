"""Pending Actions: changes that wait for the user's yes in a later message.

``propose_action`` validates the payload against its action type's model, snapshots what it will
change, supersedes any open action and stores an ``open`` row. ``confirm_action`` carries the
action out, but never in the run that proposed it, and never once it has expired or settled.
``cancel_action`` drops it. An open row is good for ``EXPIRY``; past that it is set to ``expired``
whenever it is read (``open_action``, confirm or cancel), and for every user by the worker's
expiry cron (``expire_all_stale``), which only tidies storage.

The action types (``delete_event``, ``update_event``, ``bulk_create_events``) are in
``action_types``, and ``add_deadlines_to_calendar`` in ``deadline_events``: each validates its
payload, prepares a snapshot and summary, and executes. Syllabus ingestion proposes its confident
Deadlines itself (``propose_new_deadlines``), with no agent run, through the same ``store_pending``.
"""

import uuid
from datetime import datetime, timedelta
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import CursorResult, Update, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.action_types import (
    EVENT_ACTION_TYPES,
    MAX_BULK_EVENTS,
    ActionType,
    Prepared,
    Refused,
)
from app.agent.deadline_events import (
    ADD_DEADLINES_TO_CALENDAR,
    MAX_DEADLINES,
    plan_deadline_events,
)
from app.agent.event_text import clock_label
from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import Deadline, PendingAction, PendingActionStatus
from app.ingestion.deadlines import deadlines_count

EXPIRY = timedelta(minutes=15)
EXPIRY_TEXT = f"{EXPIRY // timedelta(minutes=1)} minutes"

ACTION_TYPES: dict[str, ActionType[Any]] = {
    t.name: t for t in (*EVENT_ACTION_TYPES, ADD_DEADLINES_TO_CALENDAR)
}


# --- Reading ------------------------------------------------------------------------------------


def _expire_stale_statement(now: datetime, user_id: uuid.UUID | None = None) -> Update:
    """Set ``expired`` on ``open`` actions past their expiry: one user's, or (no ``user_id``)
    every user's."""
    statement = update(PendingAction).where(
        PendingAction.status == PendingActionStatus.OPEN,
        PendingAction.expires_at <= now,
    )
    if user_id is not None:
        statement = statement.where(PendingAction.user_id == user_id)
    return statement.values(status=PendingActionStatus.EXPIRED)


async def _expire_stale(session: AsyncSession, user_id: uuid.UUID, now: datetime) -> None:
    await session.execute(_expire_stale_statement(now, user_id))


async def expire_all_stale(session: AsyncSession, now: datetime) -> int:
    """Set ``expired`` on every user's ``open`` action past its expiry; how many were set.

    Housekeeping for the expiry cron: the check on read stays the source of truth, this only
    makes stored statuses match it. Deliberately not scoped by ``user_id`` (one global update,
    like the stranded sweep's scan); it touches only rows that are still ``open``, so running it
    again changes nothing. The caller commits.
    """
    result = cast(CursorResult[Any], await session.execute(_expire_stale_statement(now)))
    return result.rowcount


async def open_action(
    session: AsyncSession, user_id: uuid.UUID, now: datetime
) -> PendingAction | None:
    """The user's open Pending Action, if any; one past its expiry is set to ``expired`` first."""
    await _expire_stale(session, user_id, now)
    await session.commit()
    return (
        await session.execute(
            select(PendingAction).where(
                PendingAction.user_id == user_id, PendingAction.status == PendingActionStatus.OPEN
            )
        )
    ).scalar_one_or_none()


def describe_pending(action: PendingAction, tz: ZoneInfo) -> dict[str, str]:
    """An open Pending Action as the system prompt shows it."""
    expires = action.expires_at.astimezone(tz)
    return {"id": str(action.id), "summary": action.summary, "expires": clock_label(expires)}


async def _find(ctx: ToolContext, action_id: str | None) -> PendingAction:
    """The Pending Action the model named, else the user's latest one; expiry is applied
    first."""
    await _expire_stale(ctx.session, ctx.user_id, ctx.now)
    query = select(PendingAction).where(PendingAction.user_id == ctx.user_id)
    if action_id is not None:
        try:
            query = query.where(PendingAction.id == uuid.UUID(action_id))
        except ValueError:
            raise ToolError("That is not a pending action id. Leave it out.") from None
    else:
        query = query.order_by(PendingAction.created_at.desc()).limit(1)
    action = (await ctx.session.execute(query)).scalar_one_or_none()
    await ctx.session.commit()  # keep the expiry, whatever happens next
    if action is None:
        raise ToolError(
            "There is no pending action. Tell the user there is nothing waiting for a yes."
        )
    return action


SETTLED_NOTES = {
    PendingActionStatus.EXPIRED: (
        f"It expired: a pending action lasts {EXPIRY_TEXT}. Nothing was changed. Tell the user "
        "it expired and offer to set it up again."
    ),
    PendingActionStatus.SUPERSEDED: (
        "It was superseded by a newer pending action, so it can no longer be carried out. "
        "Nothing was changed by it."
    ),
    PendingActionStatus.EXECUTED: "It was already carried out.",
    PendingActionStatus.FAILED: "It was already tried and failed; it cannot be retried.",
    PendingActionStatus.CANCELLED: "It was cancelled. Nothing was changed.",
}

NOT_ANSWERED_NOTE = (
    "Not carried out: the user has not answered yet. A pending action needs their yes in a later "
    "message. Ask them yes or no."
)


def _not_done(action: PendingAction, flag: str, note: str | None = None) -> dict[str, Any]:
    """The result when the action was not carried out (or cancelled): ``flag`` is the result's
    success key ("executed", "cancelled"), set false; ``note`` defaults to why it is settled."""
    return {
        flag: False,
        "status": action.status,
        "summary": action.summary,
        "note": note or SETTLED_NOTES[PendingActionStatus(action.status)],
    }


# --- Tools --------------------------------------------------------------------------------------


class ProposeActionInput(BaseModel):
    action_type: Literal[
        "delete_event", "update_event", "bulk_create_events", "add_deadlines_to_calendar"
    ] = Field(
        description=(
            "What to do. delete_event deletes one event; update_event moves or edits one of the "
            "user's own events; bulk_create_events adds more than 3 events at once; "
            "add_deadlines_to_calendar puts stored Deadlines on the calendar."
        )
    )
    payload: dict[str, Any] = Field(
        description=(
            'The action\'s data. delete_event: {"event_id": "<id>"}. update_event: {"event_id": '
            '"<id>"} plus only what changes, with the update_event tool\'s fields (start, end, '
            'title, location, description, allow_conflicts). bulk_create_events: {"events": '
            '[{"title": ..., "start": ..., "end": ..., "repeat_weekly": n}, ...]}: start and end '
            "in the user's words with the day, as for create_event; repeat_weekly (default 1) "
            "repeats an item that many weeks in a row, so 'Tue and Thu 7-9pm for 3 weeks' is two "
            "items ('Tuesday 7pm' to 'Tuesday 9pm', and Thursday) with repeat_weekly 3. 2 to "
            f"{MAX_BULK_EVENTS} events in all; location and description optional. Ids come from "
            'search_events or list_events. add_deadlines_to_calendar: {"deadline_ids": '
            f'["<id>", ...]}}: 1 to {MAX_DEADLINES} ids from get_deadlines; any already on the '
            "calendar is skipped."
        )
    )


async def propose_action(ctx: ToolContext, args: ProposeActionInput) -> dict[str, Any]:
    action_type = ACTION_TYPES[args.action_type]
    try:
        payload = action_type.payload_model.model_validate(args.payload)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'payload'}: {e['msg']}" for e in exc.errors()
        )
        raise ToolError(f"Invalid payload for {action_type.name}: {problems}") from None
    try:
        prepared = await action_type.prepare(ctx, payload)
    except Refused as refused:
        return refused.result
    action, superseded = await store_pending(
        ctx.session,
        user_id=ctx.user_id,
        now=ctx.now,
        message_id=ctx.inbound_message_id,
        action_type=action_type.name,
        prepared=prepared,
    )
    result: dict[str, Any] = {
        "proposed": True,
        "pending_action_id": str(action.id),
        "summary": prepared.summary,
        "expires": clock_label(action.expires_at.astimezone(ctx.tz)),
        "ask_user": f"{prepared.summary}? Reply yes or no.",
        "note": (
            "Nothing has changed yet. Show the user the summary and ask yes or no; it is carried "
            f"out only when they say yes in their next message, within {EXPIRY_TEXT}."
        ),
    }
    if superseded:
        result["superseded_previous"] = True
    return result


async def store_pending(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    now: datetime,
    message_id: uuid.UUID,
    action_type: str,
    prepared: Prepared,
) -> tuple[PendingAction, bool]:
    """Store ``prepared`` as the user's open Pending Action, proposed by the message
    ``message_id`` (so it cannot be confirmed in that message's run), superseding any open one,
    and commit; the row, and whether one was superseded."""
    superseded = await session.execute(
        update(PendingAction)
        .where(PendingAction.user_id == user_id, PendingAction.status == PendingActionStatus.OPEN)
        .values(status=PendingActionStatus.SUPERSEDED)
    )
    action = PendingAction(
        user_id=user_id,
        action_type=action_type,
        payload=prepared.payload,
        summary=prepared.summary,
        status=PendingActionStatus.OPEN,
        expires_at=now + EXPIRY,
        created_by_message_id=message_id,
    )
    session.add(action)
    await session.commit()
    return action, bool(cast(CursorResult[Any], superseded).rowcount)


async def propose_new_deadlines(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    tz: ZoneInfo,
    now: datetime,
    message_id: uuid.UUID,
    deadlines: list[Deadline],
) -> str | None:
    """Propose putting the confident ones of a Syllabus's new ``deadlines`` on the calendar (dated,
    not needing checking, not on it yet) as an ``add_deadlines_to_calendar`` Pending Action; the
    question that ends ingestion's reply, or None when there are none."""
    confident = [
        d.id
        for d in deadlines
        if d.due_at is not None and not d.needs_check and d.calendar_event_id is None
    ]
    if not confident:
        return None
    planned = await plan_deadline_events(session, user_id, tz, confident)
    await store_pending(
        session,
        user_id=user_id,
        now=now,
        message_id=message_id,
        action_type=ADD_DEADLINES_TO_CALENDAR.name,
        prepared=planned.prepared,
    )
    return f"Add {deadlines_count(planned.count)} to your calendar? Reply yes or no."


class ConfirmActionInput(BaseModel):
    pending_action_id: str | None = Field(
        default=None,
        description=(
            "The id of the pending action shown in the system prompt. Leave out when none is "
            "shown: the user's latest pending action is used, and the result says why it cannot "
            "be carried out (e.g. it expired)."
        ),
    )


async def confirm_action(ctx: ToolContext, args: ConfirmActionInput) -> dict[str, Any]:
    action = await _find(ctx, args.pending_action_id)
    if action.status != PendingActionStatus.OPEN:
        return _not_done(action, "executed")
    if action.created_by_message_id == ctx.inbound_message_id:
        return _not_done(action, "executed", NOT_ANSWERED_NOTE)
    outcome = await ACTION_TYPES[action.action_type].execute(ctx, dict(action.payload))
    action.status = PendingActionStatus.EXECUTED if outcome.ok else PendingActionStatus.FAILED
    action.executed_at = ctx.now
    action.result = outcome.result
    await ctx.session.commit()
    return {
        "executed": outcome.ok,
        "status": action.status,
        "summary": action.summary,
        "result": outcome.result,
    }


class CancelActionInput(BaseModel):
    pending_action_id: str | None = Field(
        default=None,
        description=(
            "The id of the pending action shown in the system prompt. Leave out to cancel the "
            "user's latest pending action."
        ),
    )


async def cancel_action(ctx: ToolContext, args: CancelActionInput) -> dict[str, Any]:
    action = await _find(ctx, args.pending_action_id)
    if action.status != PendingActionStatus.OPEN:
        return _not_done(action, "cancelled")
    action.status = PendingActionStatus.CANCELLED
    await ctx.session.commit()
    return {"cancelled": True, "summary": action.summary, "note": "Nothing was changed."}


PROPOSE_ACTION = Tool(
    name="propose_action",
    description=(
        "Store a change that needs the user's yes first as the open pending action: the only way "
        "to delete an event (bot-created or not), to move or edit one of the user's own events, to "
        "add more than 3 events at once, or to put stored Deadlines on the calendar. A move onto a "
        "conflict is not stored: the conflicts come back with proposed false. Supersedes any other "
        "open one and returns a summary to show the user with a yes-or-no question. Nothing "
        "changes until confirm_action runs on the user's yes in a later message."
    ),
    input_model=ProposeActionInput,
    handler=propose_action,
    changes_state=True,
)

CONFIRM_ACTION = Tool(
    name="confirm_action",
    description=(
        "Carry out the open pending action, after the user said yes to it in this message. "
        f"Refused if it was stored in this same turn, has expired ({EXPIRY_TEXT}), was "
        "superseded by a newer pending action or was already settled; the result says which."
    ),
    input_model=ConfirmActionInput,
    handler=confirm_action,
    changes_state=True,
)

CANCEL_ACTION = Tool(
    name="cancel_action",
    description="Drop the open pending action when the user says no. Nothing is changed.",
    input_model=CancelActionInput,
    handler=cancel_action,
    changes_state=True,
)
