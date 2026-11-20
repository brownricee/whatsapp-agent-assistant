"""The worker's entry point to the agent: one text message in, the reply text out."""

import uuid
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import anthropic
import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.calendar_tools import default_registry, todays_events
from app.agent.loop import FALLBACK_REPLY, run_agent
from app.agent.prompt import build_system_prompt
from app.agent.tools import ToolContext
from app.core.config import get_settings
from app.core.token_cipher import TokenCipher, TokenDecryptError
from app.db.models import GoogleCredential, User
from app.integrations.google_calendar import CalendarClient

# WhatsApp's limit for the body of a text message.
WHATSAPP_TEXT_LIMIT = 4096


def cap_reply(text: str) -> str:
    """Trim a reply to WhatsApp's text length, marking the cut."""
    if len(text) <= WHATSAPP_TEXT_LIMIT:
        return text
    return text[: WHATSAPP_TEXT_LIMIT - 1].rstrip() + "…"


async def _user_timezone(session: AsyncSession, user_id: uuid.UUID) -> ZoneInfo:
    name = (await session.execute(select(User.timezone).where(User.id == user_id))).scalar_one()
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo(get_settings().default_timezone)


async def _access_token(
    session: AsyncSession, user_id: uuid.UUID, cipher: TokenCipher
) -> str | None:
    encrypted = (
        await session.execute(
            select(GoogleCredential.access_token_enc).where(GoogleCredential.user_id == user_id)
        )
    ).scalar_one_or_none()
    if encrypted is None:
        return None
    try:
        return cipher.decrypt(encrypted)
    except TokenDecryptError:
        return None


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
    """Run the agent for a linked user's text message; the reply, capped to WhatsApp's length."""
    async with sessions() as session:
        tz = await _user_timezone(session, user_id)
        calendar = CalendarClient(http, await _access_token(session, user_id, cipher) or "")
        local_now = now.astimezone(tz)
        ctx = ToolContext(
            user_id=user_id,
            session=session,
            calendar=calendar,
            now=local_now,
            tz=tz,
            inbound_message_id=inbound_message_id,
        )
        system = build_system_prompt(
            now=local_now,
            tz=tz,
            todays_events=await todays_events(calendar, now=local_now, tz=tz),
        )
        reply = await run_agent(
            client=llm,
            model=get_settings().llm_model,
            system=system,
            user_text=text,
            registry=default_registry(),
            ctx=ctx,
        )
    return cap_reply(reply or FALLBACK_REPLY)
