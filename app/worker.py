"""The arq worker: consumes ``process_message`` (contract in ``app/queue.py``).

Run as its own process from the same image:  ``arq app.worker.WorkerSettings``

The job echoes a text message back, acknowledges a PDF (parsing comes later), and answers other
types with what it can handle. While the user has no Google credentials, a reply also carries a
signed link to connect Google Calendar, at most once per ``LINK_PROMPT_WINDOW_SECONDS`` (a Redis
key, released if the send fails). The job argument is only the internal message ID; everything else
is reloaded from Postgres. Idempotency comes from ``messages.status``
(received -> processing -> replied, or failed) and from the outbound row's
``reply_to_message_id``, so a retry never double-replies.

Messages from one user are processed one at a time and in the order received: the job takes a
per-user Redis lock (``LOCK_TTL_SECONDS`` expiry); when the lock is held, or an earlier message
from the same user is still waiting, the job is re-enqueued with a short delay instead of running.
While a job holds the lock, a background task renews its expiry every ``LOCK_TTL_SECONDS / 3``
(only while this job still owns it), so a slow job keeps the lock; renewal stops when the job ends.
"""

import asyncio
import logging
import os
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
from arq.connections import ArqRedis, RedisSettings
from arq.worker import Retry
from redis.exceptions import RedisError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.core.link_token import sign_token
from app.core.logging import configure_logging
from app.db.models import Direction, GoogleCredential, Message, MessageStatus, User
from app.integrations.whatsapp_client import WhatsAppClient, WhatsAppSendError

logger = logging.getLogger(__name__)

PDF_ACK = "Got your PDF. I can't read PDFs yet."
UNSUPPORTED_REPLY = "I can handle text and PDFs"

# While a user has no Google credentials, a reply carries a link at most once per this window.
LINK_PROMPT_WINDOW_SECONDS = 3600
LINK_PROMPT = "Link your Google Calendar (this link works for 15 minutes): {url}"

LOCK_TTL_SECONDS = 120
RETRY_DELAY_SECONDS = 2
# Each wait for the lock or an earlier message is one arq try, so this bounds the wait to roughly
# MAX_TRIES * RETRY_DELAY_SECONDS (arq's default of 5 would give up after ~10 s). Past that the
# job is dropped and the message stays ``received``.
MAX_TRIES = 60

# Delete the lock only if we still own it (it may have expired and been taken by another job).
_RELEASE_LOCK = """
if redis.call("get", KEYS[1]) == ARGV[1] then return redis.call("del", KEYS[1]) end
return 0
"""

# Extend the lock's expiry (ARGV[2], in ms) only if we still own it.
_RENEW_LOCK = """
if redis.call("get", KEYS[1]) == ARGV[1] then return redis.call("pexpire", KEYS[1], ARGV[2]) end
return 0
"""


async def startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    ctx["engine"] = create_async_engine(
        settings.database_url, pool_pre_ping=True, connect_args={"connect_timeout": 5}
    )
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
    redis: ArqRedis = ctx["redis"]
    inbound_id = uuid.UUID(message_id)

    owner_id = await _owner_of(sessions, inbound_id)
    if owner_id is None:
        logger.info("message unknown; nothing to do", extra={"message_id": message_id})
        return

    lock_key, token = f"lock:user:{owner_id}", uuid.uuid4().hex
    if not await redis.set(lock_key, token, nx=True, ex=LOCK_TTL_SECONDS):
        logger.info("user is being processed; retrying later", extra={"message_id": message_id})
        raise Retry(defer=RETRY_DELAY_SECONDS)
    renewer = asyncio.create_task(_renew_lock(redis, lock_key, token))
    try:
        if await _has_earlier_waiting(sessions, owner_id, inbound_id):
            logger.info("earlier message pending; retrying later", extra={"message_id": message_id})
            raise Retry(defer=RETRY_DELAY_SECONDS)
        await _process(ctx, inbound_id)
    finally:
        renewer.cancel()
        await asyncio.wait([renewer])  # let it stop; does not raise the task's cancellation
        await redis.eval(_RELEASE_LOCK, 1, lock_key, token)  # type: ignore[misc]


async def _renew_lock(redis: ArqRedis, lock_key: str, token: str) -> None:
    """Every ``LOCK_TTL_SECONDS / 3``, reset the lock's expiry if this job still owns it.

    A lost lock (it expired and another job took it) is logged and renewal stops; the job carries
    on, as it did before renewal existed. A Redis error is logged and the next renewal is tried.
    """
    while True:
        await asyncio.sleep(LOCK_TTL_SECONDS / 3)
        try:
            renewed = await redis.eval(  # type: ignore[misc]
                _RENEW_LOCK, 1, lock_key, token, str(int(LOCK_TTL_SECONDS * 1000))
            )
        except RedisError as exc:
            logger.warning(
                "per-user lock renewal failed",
                extra={"lock_key": lock_key, "error": type(exc).__name__},
            )
            continue
        if not renewed:
            logger.warning("per-user lock lost while processing", extra={"lock_key": lock_key})
            return


async def _owner_of(
    sessions: async_sessionmaker[AsyncSession], inbound_id: uuid.UUID
) -> uuid.UUID | None:
    """The user an inbound message belongs to; the job carries only the message ID.

    Like the claim UPDATE, this is deliberately not scoped by ``user_id``: it is how the owner
    is learned. Every query after it is scoped.
    """
    async with sessions() as session:
        return (
            await session.execute(
                select(Message.user_id).where(
                    Message.id == inbound_id, Message.direction == Direction.IN
                )
            )
        ).scalar_one_or_none()


async def _has_earlier_waiting(
    sessions: async_sessionmaker[AsyncSession], user_id: uuid.UUID, inbound_id: uuid.UUID
) -> bool:
    """True when this user has an older inbound message still ``received`` (not yet picked up)."""
    this_created_at = (
        select(Message.created_at)
        .where(Message.id == inbound_id, Message.user_id == user_id)
        .scalar_subquery()
    )
    async with sessions() as session:
        return (
            await session.execute(
                select(Message.id)
                .where(
                    Message.user_id == user_id,
                    Message.direction == Direction.IN,
                    Message.status == MessageStatus.RECEIVED,
                    Message.created_at < this_created_at,
                )
                .limit(1)
            )
        ).first() is not None


async def _process(ctx: dict[str, Any], inbound_id: uuid.UUID) -> None:
    sessions: async_sessionmaker[AsyncSession] = ctx["sessions"]
    whatsapp: WhatsAppClient = ctx["whatsapp"]
    message_id = str(inbound_id)

    claimed = await _claim(sessions, inbound_id)
    if claimed is None:
        logger.info("message already replied; nothing to do", extra={"message_id": message_id})
        return
    user_id = claimed.user_id
    body = _reply_text(claimed)
    redis: ArqRedis = ctx["redis"]
    prompt_key = f"link_prompt:user:{user_id}"
    if await _should_prompt_link(sessions, redis, user_id, prompt_key):
        body = f"{body}\n\n{_link_prompt(user_id)}"

    try:
        wa_message_id = await whatsapp.send_text(claimed.wa_phone, body)
    except WhatsAppSendError as exc:
        await redis.delete(prompt_key)  # the user never saw the link; do not use up the window
        await _set_status(sessions, user_id, inbound_id, MessageStatus.FAILED)
        logger.error("reply send failed", extra={"message_id": message_id, "error": str(exc)})
        return

    async with sessions() as session, session.begin():
        session.add(
            Message(
                user_id=user_id,
                wa_message_id=wa_message_id,
                direction=Direction.OUT,
                type="text",
                body=body,
                status=MessageStatus.REPLIED,
                reply_to_message_id=inbound_id,
            )
        )
        await _update_status(session, user_id, inbound_id, MessageStatus.REPLIED)
    logger.info("reply sent", extra={"message_id": message_id})


async def _should_prompt_link(
    sessions: async_sessionmaker[AsyncSession],
    redis: ArqRedis,
    user_id: uuid.UUID,
    prompt_key: str,
) -> bool:
    """True when the user has no Google credentials and has not been sent a link recently.

    Taking the rate-limit slot is atomic (SET NX EX), so concurrent jobs cannot both prompt.
    """
    async with sessions() as session:
        linked = (
            await session.execute(
                select(GoogleCredential.id).where(GoogleCredential.user_id == user_id)
            )
        ).first()
    if linked is not None:
        return False
    return bool(await redis.set(prompt_key, "1", nx=True, ex=LINK_PROMPT_WINDOW_SECONDS))


def _link_prompt(user_id: uuid.UUID) -> str:
    settings = get_settings()
    token = sign_token(user_id, "link", settings.link_signing_secret.get_secret_value())
    base = settings.public_base_url.rstrip("/")
    return LINK_PROMPT.format(url=f"{base}/auth/google/start?token={token}")


@dataclass(frozen=True)
class _Claimed:
    user_id: uuid.UUID
    wa_phone: str
    type: str
    body: str | None


def _reply_text(claimed: _Claimed) -> str:
    """Text messages are echoed; PDFs are acknowledged; anything else gets UNSUPPORTED_REPLY."""
    if claimed.type == "text" and claimed.body is not None:
        return claimed.body
    if claimed.type == "document":
        return PDF_ACK
    return UNSUPPORTED_REPLY


async def _claim(
    sessions: async_sessionmaker[AsyncSession], inbound_id: uuid.UUID
) -> _Claimed | None:
    """Atomically move an inbound message to ``processing``; None when there is nothing to do.

    Nothing to do means: unknown id, not an inbound message, already ``replied``, or a reply row
    already exists (a crash between sending and recording the status), which is healed to
    ``replied`` without sending.

    Like ``_owner_of``, the claim UPDATE is not scoped by ``user_id``: the job carries only the
    message ID, so the owner comes from its RETURNING. Every other query is scoped.
    """
    async with sessions() as session, session.begin():
        row = (
            await session.execute(
                update(Message)
                .where(
                    Message.id == inbound_id,
                    Message.direction == Direction.IN,
                    Message.status != MessageStatus.REPLIED,
                )
                .values(status=MessageStatus.PROCESSING)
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
            await _update_status(session, user_id, inbound_id, MessageStatus.REPLIED)
            return None
        wa_phone = (
            await session.execute(select(User.wa_phone).where(User.id == user_id))
        ).scalar_one()
    return _Claimed(user_id, wa_phone, msg_type, body)


async def _update_status(
    session: AsyncSession, user_id: uuid.UUID, message_id: uuid.UUID, status: MessageStatus
) -> None:
    await session.execute(
        update(Message)
        .where(Message.id == message_id, Message.user_id == user_id)
        .values(status=status)
    )


async def _set_status(
    sessions: async_sessionmaker[AsyncSession],
    user_id: uuid.UUID,
    message_id: uuid.UUID,
    status: MessageStatus,
) -> None:
    async with sessions() as session, session.begin():
        await _update_status(session, user_id, message_id, status)


class WorkerSettings:
    functions = [process_message]
    max_tries = MAX_TRIES
    on_startup = startup
    on_shutdown = shutdown
    # Read straight from the environment at import: arq needs this before ``startup`` runs.
    redis_settings = RedisSettings.from_dsn(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
