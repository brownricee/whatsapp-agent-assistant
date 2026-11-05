"""The per-user lock under a real arq worker, and lock renewal (#16).

Jobs are enqueued by the real webhook and run by an in-process arq ``Worker`` in burst mode
against the test Redis, with the worker's own functions and startup hook, so arq's rescheduling
of a ``Retry`` is exercised rather than assumed. Only the Graph API is mocked (respx).
"""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
import respx
from arq.connections import ArqRedis
from arq.worker import Worker
from sqlalchemy import Engine, text

import app.worker as worker_module
from app.worker import WorkerSettings, process_message, shutdown, startup
from tests.support import load_fixture, sign

pytestmark = pytest.mark.services

SEND_URL = "https://graph.facebook.com/v21.0/1234567890/messages"
OWNER = "15555550100"
FIRST_TEXT = "What is due this week?"  # the body of fixtures/text_message.json
SECOND_TEXT = "And what about next week?"

Run = Callable[[], Coroutine[Any, Any, Worker]]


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
    """Keep waits for the lock short so the tests stay fast; the behaviour is the same."""
    monkeypatch.setattr(worker_module, "RETRY_DELAY_SECONDS", 0.05)


@pytest.fixture
def graph() -> Any:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
async def run_worker(redis_client: aioredis.Redis) -> AsyncIterator[Run]:
    """Run an arq worker built from ``WorkerSettings`` in burst mode until the queue is empty."""
    started: list[Worker] = []

    async def run() -> Worker:
        worker = Worker(
            functions=WorkerSettings.functions,
            max_tries=WorkerSettings.max_tries,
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


async def _receive_text(client: httpx.AsyncClient, wamid: str, body_text: str) -> None:
    """POST a signed text from the owner; the API enqueues its job."""
    payload = json.loads(load_fixture("text_message.json"))
    message = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    message["id"] = wamid
    message["text"]["body"] = body_text
    body = json.dumps(payload).encode()
    response = await client.post("/webhook", content=body, headers=sign(body))
    assert response.status_code == 200


def _rows(db: Engine, sql: str) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text(sql)).all())


def _lock_key(db: Engine) -> str:
    [user] = _rows(db, "SELECT id FROM users")
    return f"lock:user:{user.id}"


def _sent_bodies(send: Any) -> list[str]:
    return [json.loads(c.request.content)["text"]["body"] for c in send.calls]


async def test_a_job_that_finds_the_lock_held_is_rescheduled_by_arq_and_completes(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    graph: Any,
    run_worker: Run,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=_send_ok("wamid.OUT1"))
    await _receive_text(client, "wamid.IN1", FIRST_TEXT)
    # Another job holds the user's lock for a moment, so the first try must Retry.
    await redis_client.set(_lock_key(db), "someone-else", px=300)

    worker = await run_worker()

    assert worker.jobs_retried >= 1
    assert (worker.jobs_complete, worker.jobs_failed) == (1, 0)
    assert _sent_bodies(send) == [FIRST_TEXT]
    assert [r.status for r in _rows(db, "SELECT status FROM messages WHERE direction = 'in'")] == [
        "replied"
    ]


async def test_two_concurrent_jobs_for_one_user_are_serialized_and_answered_in_order(
    client: httpx.AsyncClient,
    db: Engine,
    graph: Any,
    run_worker: Run,
) -> None:
    in_flight, most_in_flight = 0, 0
    wamids = iter(["wamid.OUT1", "wamid.OUT2"])

    async def slow_send(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, most_in_flight
        in_flight += 1
        most_in_flight = max(most_in_flight, in_flight)
        await asyncio.sleep(0.3)  # long enough for the other job to try and be turned away
        in_flight -= 1
        return _send_ok(next(wamids))

    send = graph.post(SEND_URL).mock(side_effect=slow_send)
    await _receive_text(client, "wamid.IN1", FIRST_TEXT)
    await _receive_text(client, "wamid.IN2", SECOND_TEXT)

    worker = await run_worker()

    assert (worker.jobs_complete, worker.jobs_failed) == (2, 0)
    assert worker.jobs_retried >= 1  # the two jobs did meet at the lock
    assert most_in_flight == 1
    assert _sent_bodies(send) == [FIRST_TEXT, SECOND_TEXT]


async def test_the_lock_outlives_its_ttl_while_a_slow_job_runs(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_module, "LOCK_TTL_SECONDS", 1)
    lock_seen_after_ttl: list[bool] = []

    async def slow_send(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(2.5)  # well past the 1 s TTL
        lock_seen_after_ttl.append(bool(await redis_client.exists(_lock_key(db))))
        return _send_ok("wamid.OUT1")

    graph.post(SEND_URL).mock(side_effect=slow_send)
    await _receive_text(client, "wamid.IN1", FIRST_TEXT)
    [inbound] = _rows(db, "SELECT id FROM messages WHERE direction = 'in'")

    await process_message(worker_ctx, str(inbound.id))

    assert lock_seen_after_ttl == [True]
    assert await redis_client.exists(_lock_key(db)) == 0  # still released at the end


async def test_renewal_logs_a_warning_when_the_lock_was_lost(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker_module, "LOCK_TTL_SECONDS", 1)

    async def send_that_loses_the_lock(request: httpx.Request) -> httpx.Response:
        await redis_client.set(_lock_key(db), "someone-else")  # e.g. expired and taken over
        await asyncio.sleep(1)  # past at least one renewal
        return _send_ok("wamid.OUT1")

    graph.post(SEND_URL).mock(side_effect=send_that_loses_the_lock)
    await _receive_text(client, "wamid.IN1", FIRST_TEXT)
    [inbound] = _rows(db, "SELECT id FROM messages WHERE direction = 'in'")
    caplog.set_level(logging.WARNING, logger="app.worker")

    await process_message(worker_ctx, str(inbound.id))

    assert any(r.levelno == logging.WARNING and "lock" in r.getMessage() for r in caplog.records)
    assert await redis_client.get(_lock_key(db)) == b"someone-else"  # not ours to release
