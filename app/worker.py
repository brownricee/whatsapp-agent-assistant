"""The arq worker: consumes ``process_message`` and ``send_notice`` (contract in ``app/queue.py``).

Run as its own process from the same image:  ``arq app.worker.WorkerSettings``

The job answers a text message from a linked user with the agent (``app/agent``: the reply text
is all the agent produces; a user over the rate limit (``RATE_LIMIT_MESSAGES`` per
``RATE_LIMIT_WINDOW_SECONDS``, counted inside the per-user lock) gets ``RATE_LIMIT_REPLY`` and no
LLM call), ingests a PDF as a syllabus (``app/ingestion``, with its own reply) and answers other
types with what it can handle. A text from a user with no Google credentials gets
``CONNECT_REPLY`` with a fresh signed link every time and no LLM call. A PDF or unsupported-type
reply from an unlinked user also carries a signed link, at most once per
``LINK_PROMPT_WINDOW_SECONDS`` (a Redis key, released if the send definitely failed). The job
argument is only the internal message ID; everything else is reloaded from Postgres.
Idempotency comes from ``messages.status`` (received -> processing -> replied, or
failed) and from the outbound row's ``reply_to_message_id``.

Replies are at-most-once. Before the WhatsApp send the job commits the outbound row as a send
intent (status ``sending``); after the send, the row gets the returned ``wa_message_id`` and
status ``sent`` in the same transaction that marks the inbound ``replied``. A definite
non-delivery (Graph answered with an error status) deletes the intent and marks the inbound
``failed``. A send that may have been delivered (a timeout or transport error, or a 2xx without a
message ID) keeps the intent ``sending``, marks the inbound ``failed`` and logs a warning. A retry
that finds a ``sent`` reply heals the inbound to ``replied``; one that finds a ``sending`` intent
(the reply may or may not have been delivered) never sends again: it marks the inbound
``failed`` and logs a warning. If the intent insert hits the one-reply index (another job holding
a lost lock got there first), the job backs off and leaves the message to that job. A crash can
lose a reply but never duplicate it.

Messages from one user are processed one at a time and in the order received: the job takes a
per-user Redis lock (``app/user_lock.py``, ``LOCK_TTL_SECONDS`` expiry); when the lock is held, or
an earlier message from the same user is still waiting, the job is re-enqueued with a short delay
instead of running.
While a job holds the lock, a background task renews its expiry every ``LOCK_TTL_SECONDS / 3``
(only while this job still owns it), so a slow job keeps the lock; renewal stops when the job ends.
"Order received" is (``created_at``, ``id``), so two messages saved at the same instant still have
an order.

A second job, ``send_notice``, delivers an outbound notice that answers no inbound message (today
only "Calendar connected.", queued by the OAuth callback): ``queued`` -> ``sending`` (committed
before the send) -> ``sent``, or ``failed`` on a definite non-delivery. It takes no per-user lock.

A cron job, ``sweep_stranded`` (every 30 s), recovers messages that have no live job: inbound
messages ``received`` for longer than ``RECEIVED_STALE_SECONDS`` (the enqueue failed, or arq
dropped the job after ``MAX_TRIES`` waits) and ``processing`` ones untouched for longer than
``PROCESSING_STALE_SECONDS`` (the worker died), plus outbound notices ``queued`` for longer than
``RECEIVED_STALE_SECONDS`` (the callback's enqueue failed). It re-enqueues them under the usual
job id, so
arq refuses a duplicate of a job that is still queued or running. ``failed`` messages are left
alone; a re-enqueued message with a ``sending`` intent is caught by the claim and never resent.

A second cron job, ``expire_pending_actions`` (every 15 minutes), marks every user's ``open``
Pending Action past its expiry ``expired`` in one idempotent update. The check when an action is
read stays the source of truth; the cron only tidies storage. arq's unique cron job ids keep a
tick from running twice across workers.

A third, daily cron job, ``purge_courses`` (``PURGE_HOUR`` UTC), Purges every due Course
(``app/purge.py``): per user, under the per-user lock, skipping a user whose lock is held until
the next day's run. It sends nothing and makes no calendar call.

An agent reply also carries the Purge warning (``purge_warnings`` in ``app/purge.py``): after the
model's text, one fixed line per Course in its warning window not yet warned about that day. The
day is recorded on the Course (``purge_warned_on``) once the reply is sent or may have been; a
reply Graph refused records nothing, so a later reply that day warns again. No warning is ever
sent outside a reply.
"""

import asyncio
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import anthropic
import httpx
from arq.connections import ArqRedis, RedisSettings
from arq.cron import cron
from arq.worker import Retry
from redis.exceptions import RedisError
from sqlalchemy import and_, delete, func, or_, select, tuple_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agent.pending_actions import expire_all_stale
from app.agent.service import WHATSAPP_TEXT_LIMIT, agent_reply, cap_reply
from app.core.config import get_settings
from app.core.link_token import sign_token
from app.core.logging import configure_logging
from app.core.token_cipher import TokenCipher
from app.db.models import Direction, GoogleCredential, Message, MessageStatus, User
from app.google_link import link_prompt_key
from app.ingestion.pipeline import ingest_syllabus
from app.integrations.google_calendar import GoogleAccessLost
from app.integrations.voyage import VoyageClient
from app.integrations.whatsapp_client import WhatsAppClient, WhatsAppSendError
from app.purge import PurgeWarnings, mark_warned, purge_due_courses, purge_warnings
from app.queue import enqueue_process_message, enqueue_send_notice
from app.rate_limit import allow_message
from app.user_lock import UserLock

logger = logging.getLogger(__name__)

UNSUPPORTED_REPLY = "I can handle text and PDFs"

# While a user has no Google credentials, a reply carries a link at most once per this window.
LINK_PROMPT_WINDOW_SECONDS = 3600
LINK_PROMPT = "Link your Google Calendar (this link works for 15 minutes): {url}"
# A text from a user with no Google credentials: no agent run, a fresh link every time.
CONNECT_REPLY = (
    "Connect Google Calendar first, then ask me again. This link works for 15 minutes: {url}"
)

# Google refused the user's grant (revoked): their credentials were deleted, they must link again.
ACCESS_LOST_REPLY = (
    "Google access was lost, so I can't see your calendar. Link it again, then ask me again. "
    "This link works for 15 minutes: {url}"
)

# The fixed reply when a user is over the agent's rate limit (no LLM call is made).
RATE_LIMIT_REPLY = "You're sending messages too fast. Please wait a few minutes and try again."

# One model call may take this long; the SDK retries a failed one twice, so a run can take a few
# multiples of it. Kept well under LOCK_TTL_SECONDS * 3 per call; the lock is renewed meanwhile.
LLM_TIMEOUT_SECONDS = 30.0

LOCK_TTL_SECONDS = 120
RETRY_DELAY_SECONDS = 2
# Each wait for the lock or an earlier message is one arq try, so this bounds the wait to roughly
# MAX_TRIES * RETRY_DELAY_SECONDS (arq's default of 5 would give up after ~10 s). Past that the
# job is dropped, the message stays ``received``, and ``sweep_stranded`` enqueues it again.
MAX_TRIES = 60

# The sweep re-enqueues an inbound message ``received`` for longer than this, or ``processing``
# and untouched (``updated_at``) for longer than that. A message whose job is still queued or
# running is safe either way: arq refuses the duplicate job id.
RECEIVED_STALE_SECONDS = 60
PROCESSING_STALE_SECONDS = LOCK_TTL_SECONDS
SWEEP_BATCH = 100

# The Purge runs once a day at this hour (UTC): 03:00 or 04:00 in Chicago, a quiet time.
PURGE_HOUR = 9

# The partial unique index from migration 0003: at most one outbound row per inbound message.
ONE_REPLY_INDEX = "uq_messages_reply_to_message_id"


async def startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    # The API process never calls the LLM, so only the worker insists on the key.
    api_key = settings.anthropic_api_key.get_secret_value().strip()
    if not api_key:
        logger.error("ANTHROPIC_API_KEY is required for the worker")
        raise RuntimeError("ANTHROPIC_API_KEY is required for the worker")
    ctx["engine"] = create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
        hide_parameters=True,  # keep message text and phones out of SQL errors
    )
    ctx["sessions"] = async_sessionmaker(ctx["engine"], expire_on_commit=False)
    ctx["http"] = httpx.AsyncClient(timeout=10.0)
    ctx["whatsapp"] = WhatsAppClient(
        ctx["http"],
        phone_number_id=settings.whatsapp_phone_number_id,
        access_token=settings.whatsapp_access_token,
    )
    ctx["llm"] = anthropic.AsyncAnthropic(api_key=api_key, timeout=LLM_TIMEOUT_SECONDS)
    # None when VOYAGE_API_KEY is blank: Syllabus chunks are not embedded, search is by keyword.
    ctx["voyage"] = VoyageClient.from_settings(ctx["http"], settings)
    ctx["cipher"] = TokenCipher(settings.token_encryption_key)
    ctx["clock"] = lambda: datetime.now(UTC)  # tests replace it to fix "now"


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

    lock = UserLock(redis, owner_id, ttl_seconds=LOCK_TTL_SECONDS)
    if not await lock.acquire():
        logger.info("user is being processed; retrying later", extra={"message_id": message_id})
        raise Retry(defer=RETRY_DELAY_SECONDS)
    renewer = asyncio.create_task(_keep_renewed(lock))
    try:
        if await _has_earlier_waiting(sessions, owner_id, inbound_id):
            logger.info("earlier message pending; retrying later", extra={"message_id": message_id})
            raise Retry(defer=RETRY_DELAY_SECONDS)
        await _process(ctx, inbound_id)
    finally:
        renewer.cancel()
        await asyncio.wait([renewer])  # let it stop; does not raise the task's cancellation
        await lock.release()


async def send_notice(ctx: dict[str, Any], message_id: str) -> None:
    """Deliver an outbound notice row (e.g. "Calendar connected.", queued by the OAuth callback).

    At most once, like replies: the claim moves the row ``queued`` -> ``sending`` and commits
    before the send, so a rerun finds nothing queued and never sends again. After the send the row
    gets its ``wa_message_id`` and ``sent``. A definite non-delivery (Graph answered with an error
    status) marks it ``failed``; a send that may have been delivered leaves it ``sending`` with a
    warning. No per-user lock: a notice answers no inbound message, so it has no place in the
    reply order.
    """
    sessions: async_sessionmaker[AsyncSession] = ctx["sessions"]
    whatsapp: WhatsAppClient = ctx["whatsapp"]
    claimed = await _claim_notice(sessions, uuid.UUID(message_id))
    if claimed is None:
        logger.info("notice not queued; nothing to do", extra={"message_id": message_id})
        return
    user_id, notice_id = claimed.user_id, claimed.notice_id
    try:
        wa_message_id = await whatsapp.send_text(claimed.wa_phone, claimed.body)
    except WhatsAppSendError as exc:
        if exc.may_have_delivered:
            logger.warning(
                "notice send outcome unknown; not resending",
                extra={"message_id": message_id, "error_class": exc.error_class},
            )
            return
        async with sessions() as session, session.begin():
            await _update_status(session, user_id, notice_id, MessageStatus.FAILED)
        logger.error(
            "notice send failed", extra={"message_id": message_id, "status_code": exc.status_code}
        )
        return
    async with sessions() as session, session.begin():
        await session.execute(
            update(Message)
            .where(Message.id == notice_id, Message.user_id == user_id)
            .values(wa_message_id=wa_message_id, status=MessageStatus.SENT)
        )
    logger.info("notice sent", extra={"message_id": message_id})


@dataclass(frozen=True)
class _ClaimedNotice:
    user_id: uuid.UUID
    notice_id: uuid.UUID
    wa_phone: str
    body: str


async def _claim_notice(
    sessions: async_sessionmaker[AsyncSession], notice_id: uuid.UUID
) -> _ClaimedNotice | None:
    """Atomically move a ``queued`` notice to ``sending``; None when there is nothing to send.

    Nothing to send means: not a queued outbound notice (unknown, or already claimed by an earlier
    run), or a notice with no body, which is marked ``failed`` with an error instead of being sent
    as an empty message. Like ``_claim``, the UPDATE is not scoped by ``user_id``: the job carries
    only the message ID, so the owner comes from its RETURNING; every query after it is scoped.
    """
    async with sessions() as session, session.begin():
        row = (
            await session.execute(
                update(Message)
                .where(
                    Message.id == notice_id,
                    Message.direction == Direction.OUT,
                    Message.status == MessageStatus.QUEUED,
                )
                .values(status=MessageStatus.SENDING)
                .returning(Message.user_id, Message.body)
            )
        ).one_or_none()
        if row is None:
            return None
        user_id, body = row
        if not body:
            await _update_status(session, user_id, notice_id, MessageStatus.FAILED)
            logger.error("notice has no body; not sending", extra={"message_id": str(notice_id)})
            return None
        wa_phone = (
            await session.execute(select(User.wa_phone).where(User.id == user_id))
        ).scalar_one()
    return _ClaimedNotice(user_id, notice_id, wa_phone, body)


async def _keep_renewed(lock: UserLock) -> None:
    """Every ``LOCK_TTL_SECONDS / 3``, reset the lock's expiry if this job still owns it.

    A lost lock (it expired and another job took it) is logged and renewal stops; the job carries
    on, as it did before renewal existed. A Redis error is logged and the next renewal is tried.
    """
    while True:
        await asyncio.sleep(LOCK_TTL_SECONDS / 3)
        try:
            renewed = await lock.renew()
        except RedisError as exc:
            logger.warning(
                "per-user lock renewal failed",
                extra={"lock_key": lock.key, "error": type(exc).__name__},
            )
            continue
        if not renewed:
            logger.warning("per-user lock lost while processing", extra={"lock_key": lock.key})
            return


async def _owner_of(
    sessions: async_sessionmaker[AsyncSession], inbound_id: uuid.UUID
) -> uuid.UUID | None:
    """The user an inbound message belongs to; the job carries only the message ID.

    Like the claim UPDATE (and ``sweep_stranded``'s scan), this is deliberately not scoped by
    ``user_id``: it is how the owner is learned. Every query in the job after it is scoped.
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
    """True when this user has an older inbound message still ``received`` (not yet picked up).

    Older means earlier by (``created_at``, ``id``): the id breaks a tie on ``created_at``.
    """
    this = (
        select(Message.created_at, Message.id)
        .where(Message.id == inbound_id, Message.user_id == user_id)
        .subquery()
    )
    async with sessions() as session:
        return (
            await session.execute(
                select(Message.id)
                .join(
                    this,
                    tuple_(Message.created_at, Message.id) < tuple_(this.c.created_at, this.c.id),
                )
                .where(
                    Message.user_id == user_id,
                    Message.direction == Direction.IN,
                    Message.status == MessageStatus.RECEIVED,
                )
                .limit(1)
            )
        ).first() is not None


async def sweep_stranded(ctx: dict[str, Any]) -> None:
    """Re-enqueue inbound messages that look stranded (no live job); a cron job, every 30 s.

    Stranded: ``received`` for over ``RECEIVED_STALE_SECONDS``, or ``processing`` untouched for
    over ``PROCESSING_STALE_SECONDS``. ``failed`` is never swept. The deterministic job id makes
    arq refuse a duplicate of a live job, so a message that is merely waiting is not doubled.
    Oldest first, at most ``SWEEP_BATCH`` per run. Outbound notices still ``queued`` after
    ``RECEIVED_STALE_SECONDS`` (the callback's enqueue failed) are re-enqueued as ``send_notice``
    the same way. Like ``_owner_of``, these queries are not scoped by ``user_id``: they are
    maintenance scans across users, and they read only message ids.
    """
    sessions: async_sessionmaker[AsyncSession] = ctx["sessions"]
    redis: ArqRedis = ctx["redis"]
    received_before = func.now() - timedelta(seconds=RECEIVED_STALE_SECONDS)
    processing_before = func.now() - timedelta(seconds=PROCESSING_STALE_SECONDS)
    stranded = (
        select(Message.id)
        .where(
            Message.direction == Direction.IN,
            or_(
                and_(
                    Message.status == MessageStatus.RECEIVED,
                    Message.created_at < received_before,
                ),
                and_(
                    Message.status == MessageStatus.PROCESSING,
                    Message.updated_at < processing_before,
                ),
            ),
        )
        .order_by(Message.created_at, Message.id)
        .limit(SWEEP_BATCH)
    )
    stranded_notices = (
        select(Message.id)
        .where(
            Message.direction == Direction.OUT,
            Message.status == MessageStatus.QUEUED,
            Message.created_at < received_before,
        )
        .order_by(Message.created_at, Message.id)
        .limit(SWEEP_BATCH)
    )
    async with sessions() as session:
        ids = (await session.execute(stranded)).scalars().all()
        notice_ids = (await session.execute(stranded_notices)).scalars().all()
    for inbound_id in ids:
        await enqueue_process_message(redis, inbound_id)
    for notice_id in notice_ids:
        await enqueue_send_notice(redis, notice_id)
    if ids or notice_ids:
        logger.info(
            "swept stranded messages",
            extra={"count": len(ids), "notice_count": len(notice_ids)},
        )


async def expire_pending_actions(ctx: dict[str, Any]) -> None:
    """Mark every user's ``open`` Pending Action past its expiry ``expired``; a cron job, every 15
    minutes. "Now" is the context's clock. Not scoped by ``user_id`` (see ``expire_all_stale``)."""
    sessions: async_sessionmaker[AsyncSession] = ctx["sessions"]
    async with sessions() as session:
        count = await expire_all_stale(session, ctx["clock"]())
        await session.commit()
    if count:
        logger.info("expired stale pending actions", extra={"count": count})


async def purge_courses(ctx: dict[str, Any]) -> None:
    """Purge every due Course (``app/purge.py``); a cron job, daily at ``PURGE_HOUR`` UTC.

    "Today" comes from ``ctx["clock"]`` (in each owner's User Timezone), so tests can set it.
    Running it again the same day finds nothing due and changes nothing.
    """
    await purge_due_courses(
        ctx["sessions"], ctx["redis"], ctx["clock"](), lock_ttl_seconds=LOCK_TTL_SECONDS
    )


async def _process(ctx: dict[str, Any], inbound_id: uuid.UUID) -> None:
    sessions: async_sessionmaker[AsyncSession] = ctx["sessions"]
    whatsapp: WhatsAppClient = ctx["whatsapp"]
    message_id = str(inbound_id)

    claimed = await _claim(sessions, inbound_id)
    if claimed is None:
        logger.info("message already replied; nothing to do", extra={"message_id": message_id})
        return
    user_id = claimed.user_id
    redis: ArqRedis = ctx["redis"]
    prompt_key = link_prompt_key(user_id)
    prompted = False
    warnings: PurgeWarnings | None = None  # Purge warning lines the reply carries
    if claimed.type == "text" and claimed.body is not None:
        if not await _is_linked(sessions, user_id):
            # No agent, no LLM call: a fresh signed link every time (no rate-limit window).
            body = CONNECT_REPLY.format(url=_link_url(user_id))
        elif not await _count_against_rate_limit(redis, user_id, inbound_id):
            body = RATE_LIMIT_REPLY
        else:
            now = ctx["clock"]()  # one "now" for the agent run and its Purge warnings
            try:
                body = await agent_reply(
                    sessions=sessions,
                    http=ctx["http"],
                    llm=ctx["llm"],
                    voyage=ctx["voyage"],
                    cipher=ctx["cipher"],
                    user_id=user_id,
                    inbound_message_id=inbound_id,
                    text=claimed.body,
                    now=now,
                )
                warnings = await purge_warnings(sessions, user_id, now)
                if warnings.lines:
                    # The model's text gives way so the lines are sent whole, within the limit.
                    lines = "\n\n" + "\n".join(warnings.lines)
                    body = cap_reply(body, WHATSAPP_TEXT_LIMIT - len(lines)) + lines
            except GoogleAccessLost:
                # The credentials are gone, so the user is unlinked again: say so, with a link.
                logger.warning(
                    "google access lost; credentials deleted", extra={"user_id": str(user_id)}
                )
                body = ACCESS_LOST_REPLY.format(url=_link_url(user_id))
    else:
        if claimed.type == "document":
            body = await _ingest_document(ctx, claimed, redis, inbound_id)
        else:
            body = UNSUPPORTED_REPLY
        prompted = await _should_prompt_link(sessions, redis, user_id, prompt_key)
        if prompted:
            body = f"{body}\n\n{_link_prompt(user_id)}"

    # The send intent: committed before the send, so a retry after a crash can see it.
    intent_id = await _insert_intent(sessions, user_id, inbound_id, body)
    if intent_id is None:
        # Another job (the per-user lock was lost) already holds this message's one reply slot.
        # It owns the reply and the inbound status; this job sent nothing.
        if prompted:
            await redis.delete(prompt_key)
        logger.warning(
            "another job already holds this message's reply; not sending",
            extra={"message_id": message_id},
        )
        return

    try:
        wa_message_id = await whatsapp.send_text(claimed.wa_phone, body)
    except WhatsAppSendError as exc:
        if exc.may_have_delivered:
            # Meta may have delivered it: keep the intent ``sending`` so it is never resent, and
            # keep the link-prompt window and the warnings' day (the user may have seen them).
            async with sessions() as session, session.begin():
                await _update_status(session, user_id, inbound_id, MessageStatus.FAILED)
                await mark_warned(session, warnings)
            logger.warning(
                "reply send outcome unknown; not resending",
                extra={"message_id": message_id, "error_class": exc.error_class},
            )
            return
        if prompted:
            await redis.delete(prompt_key)  # the user never saw the link; do not use up the window
        async with sessions() as session, session.begin():
            # Graph refused it, so nothing was sent: drop the intent so a later retry can send.
            await session.execute(
                delete(Message).where(Message.id == intent_id, Message.user_id == user_id)
            )
            await _update_status(session, user_id, inbound_id, MessageStatus.FAILED)
        logger.error(
            "reply send failed", extra={"message_id": message_id, "status_code": exc.status_code}
        )
        return

    async with sessions() as session, session.begin():
        await session.execute(
            update(Message)
            .where(Message.id == intent_id, Message.user_id == user_id)
            .values(wa_message_id=wa_message_id, status=MessageStatus.SENT)
        )
        await _update_status(session, user_id, inbound_id, MessageStatus.REPLIED)
        await mark_warned(session, warnings)
    logger.info("reply sent", extra={"message_id": message_id})


async def _insert_intent(
    sessions: async_sessionmaker[AsyncSession],
    user_id: uuid.UUID,
    inbound_id: uuid.UUID,
    body: str,
) -> uuid.UUID | None:
    """Commit the outbound send intent (``sending``); its id, or None if one already exists.

    None means the one-reply index (``ONE_REPLY_INDEX``, migration 0003) refused the row: another
    job committed its intent after this job's claim. Any other integrity error is raised.
    """
    try:
        async with sessions() as session, session.begin():
            intent = Message(
                user_id=user_id,
                direction=Direction.OUT,
                type="text",
                body=body,
                status=MessageStatus.SENDING,
                reply_to_message_id=inbound_id,
            )
            session.add(intent)
    except IntegrityError as exc:
        diag = getattr(exc.orig, "diag", None)
        if getattr(diag, "constraint_name", None) == ONE_REPLY_INDEX:
            return None
        raise
    return intent.id


async def _should_prompt_link(
    sessions: async_sessionmaker[AsyncSession],
    redis: ArqRedis,
    user_id: uuid.UUID,
    prompt_key: str,
) -> bool:
    """True when the user has no Google credentials and has not been sent a link recently.

    Taking the rate-limit slot is atomic (SET NX EX), so concurrent jobs cannot both prompt.
    """
    if await _is_linked(sessions, user_id):
        return False
    return bool(await redis.set(prompt_key, "1", nx=True, ex=LINK_PROMPT_WINDOW_SECONDS))


async def _count_against_rate_limit(
    redis: ArqRedis, user_id: uuid.UUID, inbound_id: uuid.UUID
) -> bool:
    """Count this message against the user's agent limit; False when they are over it.

    Called inside the per-user lock, so one user's messages are counted one at a time.
    """
    settings = get_settings()
    allowed = await allow_message(
        redis,
        user_id,
        inbound_id,
        limit=settings.rate_limit_messages,
        window_seconds=settings.rate_limit_window_seconds,
    )
    if not allowed:
        logger.warning(
            "user over the rate limit; no agent run",
            extra={"message_id": str(inbound_id), "user_id": str(user_id)},
        )
    return allowed


async def _is_linked(sessions: async_sessionmaker[AsyncSession], user_id: uuid.UUID) -> bool:
    async with sessions() as session:
        return (
            await session.execute(
                select(GoogleCredential.id).where(GoogleCredential.user_id == user_id)
            )
        ).first() is not None


def _link_url(user_id: uuid.UUID) -> str:
    settings = get_settings()
    token = sign_token(user_id, "link", settings.link_signing_secret.get_secret_value())
    base = settings.public_base_url.rstrip("/")
    return f"{base}/auth/google/start?token={token}"


def _link_prompt(user_id: uuid.UUID) -> str:
    return LINK_PROMPT.format(url=_link_url(user_id))


@dataclass(frozen=True)
class _Claimed:
    user_id: uuid.UUID
    wa_phone: str
    type: str
    body: str | None
    media_id: str | None
    filename: str | None


async def _ingest_document(
    ctx: dict[str, Any], claimed: _Claimed, redis: ArqRedis, inbound_id: uuid.UUID
) -> str:
    """A document is a syllabus: ingest it (it counts against the rate limit, as it costs an LLM
    call). The reply is written by the pipeline, not by an agent run."""
    if not await _count_against_rate_limit(redis, claimed.user_id, inbound_id):
        return RATE_LIMIT_REPLY
    return await ingest_syllabus(
        sessions=ctx["sessions"],
        whatsapp=ctx["whatsapp"],
        llm=ctx["llm"],
        voyage=ctx["voyage"],
        model=get_settings().llm_model,
        user_id=claimed.user_id,
        inbound_message_id=inbound_id,
        media_id=claimed.media_id,
        filename=claimed.filename,
        now=ctx["clock"](),
    )


async def _claim(
    sessions: async_sessionmaker[AsyncSession], inbound_id: uuid.UUID
) -> _Claimed | None:
    """Atomically move an inbound message to ``processing``; None when there is nothing to do.

    Nothing to do means: unknown id, not an inbound message, already ``replied``, or an outbound
    row already references it. A ``sent`` reply (a crash after recording the reply but before the
    status commit, which cannot happen today since both share a transaction, kept as a heal) is
    healed to ``replied``. A ``sending`` intent (the worker died between committing the intent and
    recording the send) marks the inbound ``failed`` with a warning: the reply may already have
    been delivered, so it is never sent again.

    The claim UPDATE is not scoped by ``user_id``: the job carries only the message ID, so the
    owner comes from its RETURNING. The unscoped queries are exactly this UPDATE, ``_owner_of``
    and ``sweep_stranded``'s scan; every query in a job after the owner is known is scoped.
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
                .returning(
                    Message.user_id,
                    Message.type,
                    Message.body,
                    Message.media_id,
                    Message.filename,
                )
            )
        ).one_or_none()
        if row is None:
            return None
        user_id, msg_type, body, media_id, filename = row
        reply_status = (
            await session.execute(
                select(Message.status).where(
                    Message.reply_to_message_id == inbound_id, Message.user_id == user_id
                )
            )
        ).scalar_one_or_none()
        if reply_status == MessageStatus.SENDING:
            # A previous run died mid-send: the reply may have been delivered. Never resend.
            await _update_status(session, user_id, inbound_id, MessageStatus.FAILED)
            logger.warning(
                "earlier send attempt did not finish; not resending",
                extra={"message_id": str(inbound_id)},
            )
            return None
        if reply_status is not None:
            await _update_status(session, user_id, inbound_id, MessageStatus.REPLIED)
            return None
        wa_phone = (
            await session.execute(select(User.wa_phone).where(User.id == user_id))
        ).scalar_one()
    return _Claimed(user_id, wa_phone, msg_type, body, media_id, filename)


async def _update_status(
    session: AsyncSession, user_id: uuid.UUID, message_id: uuid.UUID, status: MessageStatus
) -> None:
    await session.execute(
        update(Message)
        .where(Message.id == message_id, Message.user_id == user_id)
        .values(status=status)
    )


class WorkerSettings:
    functions = [process_message, send_notice]
    cron_jobs = [
        cron(sweep_stranded, second={0, 30}),
        cron(expire_pending_actions, minute={0, 15, 30, 45}, second=0),
        cron(purge_courses, hour={PURGE_HOUR}, minute={0}),
    ]
    max_tries = MAX_TRIES
    # No job results are kept: nothing reads them, and a kept result would make arq refuse the
    # sweep's re-enqueue under the same job id for as long as it is kept.
    keep_result = 0
    on_startup = startup
    on_shutdown = shutdown
    # Read straight from the environment at import: arq needs this before ``startup`` runs.
    redis_settings = RedisSettings.from_dsn(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
