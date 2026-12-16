"""Inbound intake: dedupe, durably record, enqueue.

Two dedupe layers (docs/SPEC.md): a Redis key per WhatsApp message ID (fast path), and the
UNIQUE constraint on ``messages.wa_message_id`` with ``ON CONFLICT DO NOTHING`` (durable backstop).
A job is enqueued only when a row was actually inserted.
"""

import uuid
from dataclasses import dataclass

from arq.connections import ArqRedis
from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Direction, Message, User
from app.integrations.whatsapp_payload import InboundMessage, normalize_phone
from app.queue import enqueue_process_message

DEDUPE_TTL_SECONDS = 7 * 24 * 60 * 60


def dedupe_key(wa_message_id: str) -> str:
    return f"wa:msg:{wa_message_id}"


@dataclass(frozen=True)
class IntakeResult:
    wa_message_id: str
    duplicate: bool
    user_id: uuid.UUID | None  # None when Redis short-circuited before any database work


async def accept_message(
    message: InboundMessage,
    *,
    sessions: async_sessionmaker[AsyncSession],
    queue: ArqRedis,
) -> IntakeResult:
    """Record one owner message exactly once and enqueue it. Duplicates are not an error.

    If anything fails after the Redis key is set, the key is removed so Meta's retry is not
    mistaken for a duplicate and lost.
    """
    key = dedupe_key(message.wa_message_id)
    first_seen = await queue.set(key, 1, nx=True, ex=DEDUPE_TTL_SECONDS)
    if not first_seen:
        return IntakeResult(message.wa_message_id, duplicate=True, user_id=None)

    try:
        stored = await _store(message, sessions)
        if stored.message_id is None:
            return IntakeResult(message.wa_message_id, duplicate=True, user_id=stored.user_id)
        try:
            await enqueue_process_message(queue, stored.message_id)
        except Exception:
            # Without a job the row would be a dead duplicate for every retry: take it back.
            await _discard(stored.user_id, stored.message_id, sessions)
            raise
    except Exception:
        await queue.delete(key)
        raise
    return IntakeResult(message.wa_message_id, duplicate=False, user_id=stored.user_id)


@dataclass(frozen=True)
class _Stored:
    user_id: uuid.UUID
    message_id: uuid.UUID | None  # None: the Postgres constraint reported a duplicate


async def _store(message: InboundMessage, sessions: async_sessionmaker[AsyncSession]) -> _Stored:
    wa_phone = normalize_phone(message.from_phone)
    async with sessions() as session, session.begin():
        await session.execute(
            insert(User)
            .values(wa_phone=wa_phone)
            .on_conflict_do_nothing(index_elements=["wa_phone"])
        )
        user_id = (
            await session.execute(select(User.id).where(User.wa_phone == wa_phone))
        ).scalar_one()
        message_id = (
            await session.execute(
                insert(Message)
                .values(
                    user_id=user_id,
                    wa_message_id=message.wa_message_id,
                    direction=Direction.IN,
                    type=message.type,
                    body=message.body,
                    media_id=message.media_id,
                    filename=message.filename,
                )
                .on_conflict_do_nothing(index_elements=["wa_message_id"])
                .returning(Message.id)
            )
        ).scalar_one_or_none()
        if message_id is not None:
            await session.execute(
                update(User).where(User.id == user_id).values(last_inbound_at=func.now())
            )
        return _Stored(user_id, message_id)


async def _discard(
    user_id: uuid.UUID, message_id: uuid.UUID, sessions: async_sessionmaker[AsyncSession]
) -> None:
    async with sessions() as session, session.begin():
        await session.execute(
            delete(Message).where(Message.id == message_id, Message.user_id == user_id)
        )
