"""The arq worker: consumes ``process_message`` (contract in ``app/queue.py``).

Run as its own process from the same image:  ``arq app.worker.WorkerSettings``

For now the job echoes a text message back. The job argument is only the internal message ID;
everything else is reloaded from Postgres. Idempotency comes from ``messages.status``
(received -> processing -> replied, or failed) and from the outbound row's
``reply_to_message_id``, so a retry never double-replies.
"""

import logging
import os
import uuid
from typing import Any

import httpx
from arq.connections import RedisSettings
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.models import Message, User
from app.integrations.whatsapp_client import WhatsAppClient, WhatsAppSendError

logger = logging.getLogger(__name__)


async def startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    ctx["engine"] = create_async_engine(settings.database_url, pool_pre_ping=True)
    ctx["sessions"] = async_sessionmaker(ctx["engine"], expire_on_commit=False)
    ctx["http"] = httpx.AsyncClient(timeout=10.0)
    ctx["whatsapp"] = WhatsAppClient(
        ctx["http"],
        phone_number_id=settings.whatsapp_phone_number_id,
        access_token=settings.whatsapp_access_token,
    )


async def shutdown(ctx: dict[str, Any]) -> None:
    await ctx["http"].aclose()
    await ctx["engine"].dispose()


async def process_message(ctx: dict[str, Any], message_id: str) -> None:
    sessions: async_sessionmaker[AsyncSession] = ctx["sessions"]
    whatsapp: WhatsAppClient = ctx["whatsapp"]
    inbound_id = uuid.UUID(message_id)

    claimed = await _claim(sessions, inbound_id)
    if claimed is None:
        logger.info(
            "message already replied or unknown; nothing to do", extra={"message_id": message_id}
        )
        return
    user_id, wa_phone, msg_type, body = claimed

    if msg_type != "text" or body is None:
        # Documents and unsupported types are handled by later tickets.
        logger.info(
            "message type not handled yet", extra={"message_id": message_id, "type": msg_type}
        )
        return

    try:
        wa_message_id = await whatsapp.send_text(wa_phone, body)
    except WhatsAppSendError as exc:
        await _set_status(sessions, user_id, inbound_id, "failed")
        logger.error("reply send failed", extra={"message_id": message_id, "error": str(exc)})
        return

    async with sessions() as session, session.begin():
        session.add(
            Message(
                user_id=user_id,
                wa_message_id=wa_message_id,
                direction="out",
                type="text",
                body=body,
                status="replied",
                reply_to_message_id=inbound_id,
            )
        )
        await session.execute(
            update(Message)
            .where(Message.id == inbound_id, Message.user_id == user_id)
            .values(status="replied")
        )
    logger.info("reply sent", extra={"message_id": message_id})


async def _claim(
    sessions: async_sessionmaker[AsyncSession], inbound_id: uuid.UUID
) -> tuple[uuid.UUID, str, str, str | None] | None:
    """Atomically move an inbound message to ``processing``; None when there is nothing to do.

    Nothing to do means: unknown id, not an inbound message, already ``replied``, or a reply row
    already exists (a crash between sending and recording the status), which is healed to
    ``replied`` without sending.
    """
    async with sessions() as session, session.begin():
        row = (
            await session.execute(
                update(Message)
                .where(
                    Message.id == inbound_id,
                    Message.direction == "in",
                    Message.status != "replied",
                )
                .values(status="processing")
                .returning(Message.user_id, Message.type, Message.body)
            )
        ).one_or_none()
        if row is None:
            return None
        user_id, msg_type, body = row
        already_sent = (
            await session.execute(
                select(Message.id).where(
                    Message.reply_to_message_id == inbound_id, Message.user_id == user_id
                )
            )
        ).first()
        if already_sent is not None:
            await session.execute(
                update(Message).where(Message.id == inbound_id).values(status="replied")
            )
            return None
        wa_phone = (
            await session.execute(select(User.wa_phone).where(User.id == user_id))
        ).scalar_one()
    return user_id, wa_phone, msg_type, body


async def _set_status(
    sessions: async_sessionmaker[AsyncSession],
    user_id: uuid.UUID,
    message_id: uuid.UUID,
    status: str,
) -> None:
    async with sessions() as session, session.begin():
        await session.execute(
            update(Message)
            .where(Message.id == message_id, Message.user_id == user_id)
            .values(status=status)
        )


class WorkerSettings:
    functions = [process_message]
    on_startup = startup
    on_shutdown = shutdown
    # Read straight from the environment at import: arq needs this before ``startup`` runs.
    redis_settings = RedisSettings.from_dsn(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
