"""The worker's entry point to the agent: one text message in, the reply text out.

Around the loop it opens the user's calendar (which reads the User Timezone from Google) and stores
that timezone, and adds the conversation history (the user's last ``HISTORY_LIMIT`` messages:
inbound text and delivered replies, never undelivered intents or notices), the ``agent_runs`` row
and the one info log line per run.
"""

import logging
import uuid
from datetime import datetime
from typing import Any

import anthropic
import httpx
from sqlalchemy import select, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.event_text import describe_events
from app.agent.loop import ERROR_ACCESS_LOST, AgentResult, run_agent
from app.agent.pending_actions import describe_pending, open_action
from app.agent.prompt import build_system_prompt
from app.agent.registry import default_registry
from app.agent.syllabus_tools import awaiting_syllabi, awaiting_term_start
from app.agent.tools import ToolContext
from app.core.config import get_settings
from app.core.dates import resolve_range
from app.core.token_cipher import TokenCipher
from app.db.models import AgentRun, Direction, Message, MessageStatus, User
from app.google_access import StoredGoogleToken
from app.ingestion.forced_call import IngestionLLM
from app.integrations.google_calendar import CalendarClient, CalendarError, GoogleAccessLost
from app.integrations.voyage import VoyageClient
from app.user_calendar import UserCalendar, zone_or_default

logger = logging.getLogger(__name__)

HISTORY_LIMIT = 20

# WhatsApp's limit for the body of a text message.
WHATSAPP_TEXT_LIMIT = 4096


def cap_reply(text: str, limit: int = WHATSAPP_TEXT_LIMIT) -> str:
    """Trim a reply to ``limit`` characters (WhatsApp's text length by default), marking the
    cut."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


async def _open_calendar(
    session: AsyncSession, user_id: uuid.UUID, client: CalendarClient
) -> UserCalendar:
    """The user's calendar, in the User Timezone it settled on, which is stored on
    ``users.timezone``. The stored copy (then ``DEFAULT_TIMEZONE``) is the fallback for when Google
    cannot give a usable one. ``GoogleAccessLost`` is not handled here."""
    stored = (await session.execute(select(User.timezone).where(User.id == user_id))).scalar_one()
    fallback = zone_or_default(stored)
    calendar = await UserCalendar.open(client, fallback=fallback)
    if calendar.tz.key != stored:
        await session.execute(
            update(User).where(User.id == user_id).values(timezone=calendar.tz.key)
        )
        await session.commit()  # kept even if the rest of the run fails
    return calendar


async def _todays_events(calendar: UserCalendar, now: datetime) -> list[dict[str, Any]] | None:
    """Today's events described for the prompt; None when Calendar cannot be read."""
    try:
        found = await calendar.events(resolve_range("today", now=now, tz=calendar.tz))
    except CalendarError:
        return None
    return describe_events(found.events)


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
            cache_read_tokens=result.cache_read_tokens,
            cache_write_tokens=result.cache_write_tokens,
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
            "cache_read_usage": result.cache_read_tokens,
            "cache_write_usage": result.cache_write_tokens,
            "output_usage": result.output_tokens,
            "error": result.error,
        },
    )


async def agent_reply(
    *,
    sessions: async_sessionmaker[AsyncSession],
    http: httpx.AsyncClient,
    llm: anthropic.AsyncAnthropic,
    voyage: VoyageClient | None,
    cipher: TokenCipher,
    user_id: uuid.UUID,
    inbound_message_id: uuid.UUID,
    text: str,
    now: datetime,
    model_override: str | None = None,
    include_rules: bool = True,
) -> str:
    """Run the agent for a linked user's text message; the reply, capped to WhatsApp's length.

    Raises ``GoogleAccessLost`` when Google no longer honours the user's grant (the credentials
    are already deleted); the run ends there, after its ``agent_runs`` row (error
    ``google_access_lost``) is written.
    """
    async with sessions() as session:
        settings = get_settings()
        client = CalendarClient(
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
        model = model_override or settings.llm_model
        try:
            calendar = await _open_calendar(session, user_id, client)
            tz = calendar.tz
            user_now = now.astimezone(tz)
            todays = await _todays_events(calendar, user_now)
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
            now=user_now,
            inbound_message_id=inbound_message_id,
            ingestion=IngestionLLM(
                client=llm, model=model, sessions=sessions, message_id=inbound_message_id
            ),
            sessions=sessions,
            voyage=voyage,
        )
        pending = await open_action(session, user_id, user_now)
        system = build_system_prompt(
            now=user_now,
            tz=tz,
            todays_events=todays,
            pending_action=describe_pending(pending, tz) if pending else None,
            awaiting_syllabi=await awaiting_syllabi(session, user_id),
            awaiting_term_start=await awaiting_term_start(session, user_id),
        )
        result = await run_agent(
            client=llm,
            model=model,
            system=system if include_rules else system[1:],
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
