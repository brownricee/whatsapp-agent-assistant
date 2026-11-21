"""The worker's entry point to the agent: one text message in, the reply text out.

Around the loop it reads the User Timezone from Google Calendar, and adds the conversation history
(the user's last ``HISTORY_LIMIT`` messages: inbound text and delivered replies, never undelivered
intents or notices), the ``agent_runs`` row and the one info log line per run.
"""

import logging
import uuid
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import anthropic
import httpx
from sqlalchemy import select, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.calendar_tools import todays_events
from app.agent.loop import ERROR_ACCESS_LOST, AgentResult, run_agent
from app.agent.prompt import build_system_prompt
from app.agent.registry import default_registry
from app.agent.tools import ToolContext
from app.core.config import get_settings
from app.core.token_cipher import TokenCipher
from app.db.models import AgentRun, Direction, Message, MessageStatus, User
from app.google_access import StoredGoogleToken
from app.integrations.google_calendar import CalendarClient, CalendarError, GoogleAccessLost

logger = logging.getLogger(__name__)

HISTORY_LIMIT = 20

# WhatsApp's limit for the body of a text message.
WHATSAPP_TEXT_LIMIT = 4096


def cap_reply(text: str) -> str:
    """Trim a reply to WhatsApp's text length, marking the cut."""
    if len(text) <= WHATSAPP_TEXT_LIMIT:
        return text
    return text[: WHATSAPP_TEXT_LIMIT - 1].rstrip() + "…"


def _zone(name: str | None) -> ZoneInfo | None:
    """The zone for an IANA name, or None when it is not one (unknown, or another spelling of a
    real zone file, which ``ZoneInfo`` can accept on a case-insensitive filesystem)."""
    if not name:
        return None
    try:
        zone = ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return None
    return zone if zone.key == name else None


async def _user_timezone(
    session: AsyncSession, user_id: uuid.UUID, calendar: CalendarClient
) -> ZoneInfo:
    """The User Timezone: the primary Google Calendar's, stored on ``users.timezone``.

    When Google cannot be reached, or gives a name that is not a usable IANA zone, the stored
    copy is used, then ``DEFAULT_TIMEZONE``. ``GoogleAccessLost`` is not handled here.
    """
    try:
        from_google = _zone(await calendar.primary_timezone())
    except CalendarError:
        from_google = None
    if from_google is not None:
        await session.execute(
            update(User)
            .where(User.id == user_id, User.timezone != from_google.key)
            .values(timezone=from_google.key)
        )
        await session.commit()  # kept even if the rest of the run fails
        return from_google
    stored = (await session.execute(select(User.timezone).where(User.id == user_id))).scalar_one()
    return _zone(stored) or ZoneInfo(get_settings().default_timezone)


async def load_history(
    session: AsyncSession, user_id: uuid.UUID, inbound_message_id: uuid.UUID
) -> list[dict[str, Any]]:
    """The user's last ``HISTORY_LIMIT`` messages before this one, oldest first, as API turns.

    Inbound text, and outbound replies that were delivered (``sent``). A send intent that never
    got confirmed, a notice and non-text messages are left out, as are tool calls from earlier
    runs. The API wants the first turn to be the user's, so a leading reply is dropped.
    """
    this = (
        select(Message.created_at, Message.id)
        .where(Message.id == inbound_message_id, Message.user_id == user_id)
        .subquery()
    )
    delivered_reply = (
        (Message.direction == Direction.OUT)
        & (Message.status == MessageStatus.SENT)
        & Message.reply_to_message_id.is_not(None)
    )
    rows = (
        await session.execute(
            select(Message.direction, Message.body)
            .join(
                this,
                tuple_(Message.created_at, Message.id) < tuple_(this.c.created_at, this.c.id),
            )
            .where(
                Message.user_id == user_id,
                Message.type == "text",
                Message.body.is_not(None),
                (Message.direction == Direction.IN) | delivered_reply,
            )
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(HISTORY_LIMIT)
        )
    ).all()
    turns: list[dict[str, Any]] = [
        {"role": "user" if direction == Direction.IN else "assistant", "content": body}
        for direction, body in reversed(rows)
    ]
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    return turns


def _record_run(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    inbound_message_id: uuid.UUID,
    model: str,
    result: AgentResult,
) -> None:
    session.add(
        AgentRun(
            user_id=user_id,
            message_id=inbound_message_id,
            model=model,
            iterations=result.iterations,
            tool_calls=result.tool_calls,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=result.latency_ms,
            error=result.error,
        )
    )
    # Ids, names and counts only: never the message, tool inputs or results, or the reply. The
    # usage keys avoid the word "token", which the redactor masks.
    logger.info(
        "agent run",
        extra={
            "message_id": str(inbound_message_id),
            "user_id": str(user_id),
            "model": model,
            "iterations": result.iterations,
            "tools": [c["name"] for c in result.tool_calls],
            "latency_ms": result.latency_ms,
            "input_usage": result.input_tokens,
            "output_usage": result.output_tokens,
            "error": result.error,
        },
    )


async def agent_reply(
    *,
    sessions: async_sessionmaker[AsyncSession],
    http: httpx.AsyncClient,
    llm: anthropic.AsyncAnthropic,
    cipher: TokenCipher,
    user_id: uuid.UUID,
    inbound_message_id: uuid.UUID,
    text: str,
    now: datetime,
) -> str:
    """Run the agent for a linked user's text message; the reply, capped to WhatsApp's length.

    Raises ``GoogleAccessLost`` when Google no longer honours the user's grant (the credentials
    are already deleted); the run ends there, after its ``agent_runs`` row (error
    ``google_access_lost``) is written.
    """
    async with sessions() as session:
        settings = get_settings()
        calendar = CalendarClient(
            http,
            StoredGoogleToken(
                sessions=sessions,
                http=http,
                cipher=cipher,
                user_id=user_id,
                client_id=settings.google_client_id,
                client_secret=settings.google_client_secret,
                now=now,
            ),
        )
        model = settings.llm_model
        try:
            tz = await _user_timezone(session, user_id, calendar)
            local_now = now.astimezone(tz)
            todays = await todays_events(calendar, now=local_now, tz=tz)
        except GoogleAccessLost:
            _record_run(
                session,
                user_id=user_id,
                inbound_message_id=inbound_message_id,
                model=model,
                result=AgentResult(error=ERROR_ACCESS_LOST),
            )
            await session.commit()
            raise
        ctx = ToolContext(
            user_id=user_id,
            session=session,
            calendar=calendar,
            now=local_now,
            tz=tz,
            inbound_message_id=inbound_message_id,
        )
        system = build_system_prompt(now=local_now, tz=tz, todays_events=todays)
        result = await run_agent(
            client=llm,
            model=model,
            system=system,
            history=await load_history(session, user_id, inbound_message_id),
            user_text=text,
            registry=default_registry(),
            ctx=ctx,
        )
        _record_run(
            session,
            user_id=user_id,
            inbound_message_id=inbound_message_id,
            model=model,
            result=result,
        )
        await session.commit()
    if result.error == ERROR_ACCESS_LOST:
        raise GoogleAccessLost
    return cap_reply(result.reply)
