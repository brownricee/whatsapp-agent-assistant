"""Pending Actions: changes that wait for the user's yes in a later message.

``propose_action`` validates the payload against its action type's model, snapshots what it will
change, supersedes any open action and stores an ``open`` row. ``confirm_action`` carries the
action out, but never in the run that proposed it, and never once it has expired or settled.
``cancel_action`` drops it. An open row is good for ``EXPIRY``; past that it is set to ``expired``
whenever it is read (``open_action``, confirm or cancel).

Each action type has a payload model (what the model passes), a ``prepare`` step (the stored
snapshot and the summary shown to the user) and an ``execute`` step. The first is
``delete_event``: there is deliberately no direct delete tool.
"""

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import CursorResult, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.event_text import clock_label, day_label
from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import PendingAction, PendingActionStatus
from app.user_calendar import Event

EXPIRY = timedelta(minutes=15)
EXPIRY_TEXT = f"{EXPIRY // timedelta(minutes=1)} minutes"


# --- Action types -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Prepared:
    payload: dict[str, Any]  # stored on the row: what execute needs, plus a snapshot
    summary: str  # what will happen, for the user, e.g. "Delete Dentist on Friday, ..."


@dataclass(frozen=True)
class Outcome:
    ok: bool  # executed; False: failed for good (the row ends ``failed``)
    result: dict[str, Any]  # stored on the row and shown to the model


@dataclass(frozen=True)
class ActionType[P: BaseModel]:
    name: str
    payload_model: type[P]
    prepare: Callable[[ToolContext, P], Awaitable[Prepared]]
    execute: Callable[[ToolContext, dict[str, Any]], Awaitable[Outcome]]


class DeleteEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)


class DeleteEventSnapshot(BaseModel):
    event_id: str
    title: str
    start: datetime
    end: datetime
    all_day: bool


def _event_when(event: Event) -> str:
    day = day_label(event.start.date())
    if event.all_day:
        return f"{day} (all day)"
    return f"{day}, {clock_label(event.start)} - {clock_label(event.end)}"


async def _prepare_delete(ctx: ToolContext, payload: DeleteEventPayload) -> Prepared:
    event = await ctx.calendar.event(payload.event_id)
    if event is None:
        raise ToolError(
            "There is no event with that id. Find it with search_events or list_events and use "
            "the id they return; do not guess."
        )
    snapshot = DeleteEventSnapshot(
        event_id=event.id,
        title=event.title,
        start=event.start,
        end=event.end,
        all_day=event.all_day,
    )
    kind = "recurring event occurrence" if event.recurring else "event"
    owner = "added by you" if event.bot_created else "the user's own"
    return Prepared(
        payload=snapshot.model_dump(mode="json"),
        summary=f"Delete {event.title} on {_event_when(event)} ({kind}, {owner})",
    )


async def _execute_delete(ctx: ToolContext, payload: dict[str, Any]) -> Outcome:
    snapshot = DeleteEventSnapshot.model_validate(payload)
    if await ctx.calendar.delete(snapshot.event_id):
        return Outcome(True, {"deleted": snapshot.title})
    return Outcome(
        False,
        {
            "error": "event_gone",
            "note": (
                f"{snapshot.title} was already gone from the calendar (deleted or moved "
                "elsewhere), so nothing was deleted. Tell the user."
            ),
        },
    )


DELETE_EVENT = ActionType(
    name="delete_event",
    payload_model=DeleteEventPayload,
    prepare=_prepare_delete,
    execute=_execute_delete,
)

ACTION_TYPES: dict[str, ActionType[Any]] = {DELETE_EVENT.name: DELETE_EVENT}


# --- Reading ------------------------------------------------------------------------------------


async def _expire_stale(session: AsyncSession, user_id: uuid.UUID, now: datetime) -> None:
    await session.execute(
        update(PendingAction)
        .where(
            PendingAction.user_id == user_id,
            PendingAction.status == PendingActionStatus.OPEN,
            PendingAction.expires_at <= now,
        )
        .values(status=PendingActionStatus.EXPIRED)
    )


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
    action_type: Literal["delete_event"] = Field(
        description="What to do. delete_event deletes one calendar event."
    )
    payload: dict[str, Any] = Field(
        description=(
            'The action\'s data. delete_event: {"event_id": "<id>"} with the id search_events or '
            "list_events returned for the event."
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
    prepared = await action_type.prepare(ctx, payload)
    superseded = await ctx.session.execute(
        update(PendingAction)
        .where(
            PendingAction.user_id == ctx.user_id, PendingAction.status == PendingActionStatus.OPEN
        )
        .values(status=PendingActionStatus.SUPERSEDED)
    )
    action = PendingAction(
        user_id=ctx.user_id,
        action_type=action_type.name,
        payload=prepared.payload,
        summary=prepared.summary,
        status=PendingActionStatus.OPEN,
        expires_at=ctx.now + EXPIRY,
        created_by_message_id=ctx.inbound_message_id,
    )
    ctx.session.add(action)
    await ctx.session.commit()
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
    if cast(CursorResult[Any], superseded).rowcount:
        result["superseded_previous"] = True
    return result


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
        "Store a change that needs the user's yes first as the open pending action; the only way "
        "to delete an event (bot-created or not). Supersedes any other open one and "
        "returns a summary to show the user with a yes-or-no question. Nothing changes until "
        "confirm_action runs on the user's yes in a later message."
    ),
    input_model=ProposeActionInput,
    handler=propose_action,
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
)

CANCEL_ACTION = Tool(
    name="cancel_action",
    description="Drop the open pending action when the user says no. Nothing is changed.",
    input_model=CancelActionInput,
    handler=cancel_action,
)
