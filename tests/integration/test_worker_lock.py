"""The per-user lock under a real arq worker, and lock renewal (#16).

Jobs are enqueued by the real webhook and run by an in-process arq ``Worker`` in burst mode
against the test Redis, with the worker's own functions and startup hook, so arq's rescheduling
of a ``Retry`` is exercised rather than assumed. Only the Graph API is mocked (respx).
"""

import asyncio
import logging
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import Engine, text

import app.worker as worker_module
from app.worker import process_message
from tests.support import (
    FIRST_TEXT,
    SECOND_TEXT,
    SEND_URL,
    Run,
    receive_text,
    send_ok,
    sent_bodies,
)

pytestmark = [
    pytest.mark.services,
    pytest.mark.usefixtures("linked_owner", "quick_retries", "echoing_model"),
]


def _rows(db: Engine, sql: str) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text(sql)).all())


def _lock_key(db: Engine) -> str:
    [user] = _rows(db, "SELECT id FROM users")
    return f"lock:user:{user.id}"


async def test_a_job_that_finds_the_lock_held_is_rescheduled_by_arq_and_completes(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    graph: Any,
    run_worker: Run,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    await receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    # Another job holds the user's lock for a moment, so the first try must Retry. The hold must
    # outlast the worker's startup (it builds the LLM client), or no try would find it held.
    await redis_client.set(_lock_key(db), "someone-else", px=1500)

    worker = await run_worker()

    assert worker.jobs_retried >= 1
    assert (worker.jobs_complete, worker.jobs_failed) == (1, 0)
    assert sent_bodies(send) == [FIRST_TEXT]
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
        return send_ok(next(wamids))

    send = graph.post(SEND_URL).mock(side_effect=slow_send)
    await receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    await receive_text(client, db, "wamid.IN2", SECOND_TEXT)

    worker = await run_worker()

    assert (worker.jobs_complete, worker.jobs_failed) == (2, 0)
    assert worker.jobs_retried >= 1  # the two jobs did meet at the lock
    assert most_in_flight == 1
    assert sent_bodies(send) == [FIRST_TEXT, SECOND_TEXT]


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
        return send_ok("wamid.OUT1")

    graph.post(SEND_URL).mock(side_effect=slow_send)
    inbound_id = await receive_text(client, db, "wamid.IN1", FIRST_TEXT)

    await process_message(worker_ctx, str(inbound_id))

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
        return send_ok("wamid.OUT1")

    graph.post(SEND_URL).mock(side_effect=send_that_loses_the_lock)
    inbound_id = await receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    caplog.set_level(logging.WARNING, logger="app.worker")

    await process_message(worker_ctx, str(inbound_id))

    assert any(r.levelno == logging.WARNING and "lock" in r.getMessage() for r in caplog.records)
    assert await redis_client.get(_lock_key(db)) == b"someone-else"  # not ours to release
