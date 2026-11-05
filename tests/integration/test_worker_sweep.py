"""The stranded-message sweep and the ordering tiebreak (#15).

Messages arrive through the real webhook. A lost or dropped job is simulated against the real
queue (deleting the job from Redis, or letting a real arq worker give up after its tries), the
sweep is run with the worker's own context, and an in-process arq ``Worker`` built from
``WorkerSettings`` then runs whatever the sweep enqueued. Only the Graph API is mocked (respx).
"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
import respx
from arq.connections import ArqRedis
from arq.constants import default_queue_name, job_key_prefix
from arq.worker import Retry, Worker
from sqlalchemy import Engine, text

import app.worker as worker_module
from app.worker import (
    WorkerSettings,
    process_message,
    shutdown,
    startup,
    sweep_stranded,
)
from tests.support import load_fixture, sign

pytestmark = pytest.mark.services

SEND_URL = "https://graph.facebook.com/v21.0/1234567890/messages"
OWNER = "15555550100"
FIRST_TEXT = "What is due this week?"
SECOND_TEXT = "And what about next week?"

Run = Callable[..., Coroutine[Any, Any, Worker]]


@pytest.fixture(autouse=True)
def linked_owner(db: Engine) -> None:
    """The owner has Google credentials, so replies carry no link prompt."""
    with db.begin() as conn:
        user_id: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES (:p) RETURNING id"), {"p": OWNER}
        ).scalar_one()
        conn.execute(
            text(
                "INSERT INTO google_credentials (user_id, refresh_token_enc, scopes) "
                "VALUES (:u, 'enc', 'calendar')"
            ),
            {"u": user_id},
        )


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_module, "RETRY_DELAY_SECONDS", 0.05)


@pytest.fixture
def graph() -> Any:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
async def run_worker(redis_client: aioredis.Redis) -> AsyncIterator[Run]:
    """Run an arq worker built from ``WorkerSettings`` in burst mode until the queue is empty."""
    started: list[Worker] = []

    async def run(max_tries: int = WorkerSettings.max_tries) -> Worker:
        worker = Worker(
            functions=WorkerSettings.functions,
            max_tries=max_tries,
            keep_result=WorkerSettings.keep_result,
            on_startup=startup,
            redis_pool=ArqRedis(connection_pool=redis_client.connection_pool),
            burst=True,
            poll_delay=0.02,
            handle_signals=False,
        )
        started.append(worker)
        await asyncio.wait_for(worker.async_run(), timeout=30)
        return worker

    yield run
    # Worker.close() raises SIGUSR1, which Windows lacks; only the shutdown hook matters here.
    for worker in started:
        await shutdown(worker.ctx)


@pytest.fixture
async def worker_ctx(redis_client: aioredis.Redis) -> AsyncIterator[dict[str, Any]]:
    ctx: dict[str, Any] = {}
    await startup(ctx)
    ctx["redis"] = ArqRedis(connection_pool=redis_client.connection_pool)
    yield ctx
    await shutdown(ctx)


def _send_ok(wamid: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "messaging_product": "whatsapp",
            "contacts": [{"input": OWNER, "wa_id": OWNER}],
            "messages": [{"id": wamid}],
        },
    )


async def _receive_text(
    client: httpx.AsyncClient, db: Engine, wamid: str, body_text: str
) -> uuid.UUID:
    """POST a signed text from the owner (the API enqueues its job); the inbound message id."""
    payload = json.loads(load_fixture("text_message.json"))
    message = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    message["id"] = wamid
    message["text"]["body"] = body_text
    body = json.dumps(payload).encode()
    response = await client.post("/webhook", content=body, headers=sign(body))
    assert response.status_code == 200
    with db.connect() as conn:
        inbound_id: uuid.UUID = conn.execute(
            text("SELECT id FROM messages WHERE wa_message_id = :w"), {"w": wamid}
        ).scalar_one()
    return inbound_id


async def _lose_job(redis_client: aioredis.Redis, inbound_id: uuid.UUID) -> None:
    """As if the enqueue after the DB commit had failed: the message has no job."""
    await redis_client.delete(default_queue_name, f"{job_key_prefix}process_message:{inbound_id}")


def _execute(db: Engine, sql: str, **params: Any) -> None:
    with db.begin() as conn:
        conn.execute(text(sql), params)


def _age(db: Engine, inbound_id: uuid.UUID, minutes: int = 10) -> None:
    """Make a message look stranded: saved, and last touched, ``minutes`` ago."""
    _execute(
        db,
        "UPDATE messages SET created_at = now() - make_interval(mins => :m), "
        "updated_at = now() - make_interval(mins => :m) WHERE id = :id",
        m=minutes,
        id=inbound_id,
    )


def _status(db: Engine, inbound_id: uuid.UUID) -> str:
    with db.connect() as conn:
        status: str = conn.execute(
            text("SELECT status FROM messages WHERE id = :id"), {"id": inbound_id}
        ).scalar_one()
    return status


def _sent_bodies(send: Any) -> list[str]:
    return [json.loads(c.request.content)["text"]["body"] for c in send.calls]


async def _queued(redis_client: aioredis.Redis) -> int:
    count: int = await redis_client.zcard(default_queue_name)
    return count


def _add_sending_intent(db: Engine, inbound_id: uuid.UUID) -> None:
    """An outbound send intent that never got its result: the reply may have been delivered."""
    _execute(
        db,
        "INSERT INTO messages (user_id, direction, type, body, status, reply_to_message_id) "
        "SELECT user_id, 'out', 'text', body, 'sending', id FROM messages WHERE id = :id",
        id=inbound_id,
    )


@pytest.mark.parametrize("stranded_status", ["received", "processing"])
async def test_a_stranded_message_with_no_job_is_re_enqueued_and_answered(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    run_worker: Run,
    stranded_status: str,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=_send_ok("wamid.OUT1"))
    inbound_id = await _receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    await _lose_job(redis_client, inbound_id)
    # ``processing`` with no outbound row: a worker died after the claim, before the send intent.
    _execute(db, "UPDATE messages SET status = :s WHERE id = :id", s=stranded_status, id=inbound_id)
    _age(db, inbound_id)

    await sweep_stranded(worker_ctx)
    await run_worker()

    assert _sent_bodies(send) == [FIRST_TEXT]
    assert _status(db, inbound_id) == "replied"


async def test_a_recent_message_is_not_swept(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
) -> None:
    inbound_id = await _receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    await _lose_job(redis_client, inbound_id)

    await sweep_stranded(worker_ctx)

    assert await _queued(redis_client) == 0


async def test_the_sweep_does_not_duplicate_a_live_job(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    run_worker: Run,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=_send_ok("wamid.OUT1"))
    inbound_id = await _receive_text(client, db, "wamid.IN1", FIRST_TEXT)  # its job is queued
    _age(db, inbound_id)

    await sweep_stranded(worker_ctx)

    assert await _queued(redis_client) == 1
    await run_worker()
    assert _sent_bodies(send) == [FIRST_TEXT]


async def test_a_job_arq_dropped_after_its_tries_is_picked_up_by_the_sweep(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    run_worker: Run,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=_send_ok("wamid.OUT1"))
    inbound_id = await _receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    with db.connect() as conn:
        user_id: uuid.UUID = conn.execute(text("SELECT id FROM users")).scalar_one()
    lock_key = f"lock:user:{user_id}"
    await redis_client.set(lock_key, "someone-else")  # held for longer than the job's tries

    dropped = await run_worker(max_tries=2)

    assert dropped.jobs_failed == 1
    assert _status(db, inbound_id) == "received"
    await redis_client.delete(lock_key)
    _age(db, inbound_id)

    await sweep_stranded(worker_ctx)
    await run_worker()

    assert _sent_bodies(send) == [FIRST_TEXT]
    assert _status(db, inbound_id) == "replied"


async def test_the_sweep_leaves_failed_messages_alone(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    run_worker: Run,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=_send_ok("wamid.OUT1"))
    inbound_id = await _receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    await _lose_job(redis_client, inbound_id)
    # As #14 leaves it after a crash mid-send: possibly delivered, so marked failed.
    _add_sending_intent(db, inbound_id)
    _execute(db, "UPDATE messages SET status = 'failed' WHERE id = :id", id=inbound_id)
    _age(db, inbound_id)

    await sweep_stranded(worker_ctx)

    assert await _queued(redis_client) == 0
    await run_worker()
    assert send.call_count == 0
    assert _status(db, inbound_id) == "failed"


async def test_a_swept_message_with_a_sending_intent_is_never_resent(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    run_worker: Run,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=_send_ok("wamid.OUT1"))
    inbound_id = await _receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    await _lose_job(redis_client, inbound_id)
    # A worker died mid-send and its job is gone: stale ``processing`` with a ``sending`` intent.
    _add_sending_intent(db, inbound_id)
    _execute(db, "UPDATE messages SET status = 'processing' WHERE id = :id", id=inbound_id)
    _age(db, inbound_id)

    await sweep_stranded(worker_ctx)
    await run_worker()

    assert send.call_count == 0
    assert _status(db, inbound_id) == "failed"


async def test_equal_created_at_is_ordered_by_id(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=_send_ok("wamid.OUT1"))
    ids = [
        await _receive_text(client, db, "wamid.IN1", FIRST_TEXT),
        await _receive_text(client, db, "wamid.IN2", SECOND_TEXT),
    ]
    _execute(db, "UPDATE messages SET created_at = '2026-01-01T00:00:00Z'")
    # Postgres compares uuids bytewise, as Python compares their integer values.
    first, second = sorted(ids)

    with pytest.raises(Retry):
        await process_message(worker_ctx, str(second))
    assert send.call_count == 0

    await process_message(worker_ctx, str(first))
    assert send.call_count == 1
    assert _status(db, first) == "replied"
    assert _status(db, second) == "received"
