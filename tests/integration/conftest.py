"""Fixtures shared by the worker tests (echo, lock, sweep, link prompt).

None is autouse: a module opts in with ``pytest.mark.usefixtures("linked_owner", ...)`` or by
naming the fixture as an argument.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
import redis.asyncio as aioredis
import respx
from arq.connections import ArqRedis
from arq.worker import Worker
from sqlalchemy import Engine, text

import app.worker as worker_module
from app.worker import WorkerSettings, shutdown, startup
from tests.support import OWNER, Run


@pytest.fixture
def linked_owner(db: Engine) -> uuid.UUID:
    """The owner, with Google credentials so replies carry no link prompt; the user id."""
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
    return user_id


@pytest.fixture
def quick_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep waits for the lock short so the tests stay fast; the behaviour is the same."""
    monkeypatch.setattr(worker_module, "RETRY_DELAY_SECONDS", 0.05)


@pytest.fixture
def graph() -> Any:
    """The Graph API, mocked; nothing else over HTTP is."""
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
async def worker_ctx(redis_client: aioredis.Redis) -> AsyncIterator[dict[str, Any]]:
    """A job context built by the worker's own startup/shutdown hooks."""
    ctx: dict[str, Any] = {}
    await startup(ctx)
    ctx["redis"] = ArqRedis(connection_pool=redis_client.connection_pool)  # arq provides this
    yield ctx
    await shutdown(ctx)


@pytest.fixture
async def run_worker(redis_client: aioredis.Redis) -> AsyncIterator[Run]:
    """Run an arq worker with the production ``WorkerSettings`` in burst mode until idle.

    The cron jobs are left out so a sweep cannot fire mid-test at :00 or :30; the sweep tests
    call ``sweep_stranded`` directly. Everything else that ``WorkerSettings`` sets is used.
    """
    started: list[Worker] = []

    async def run() -> Worker:
        worker = Worker(
            functions=WorkerSettings.functions,
            max_tries=WorkerSettings.max_tries,
            keep_result=WorkerSettings.keep_result,
            on_startup=WorkerSettings.on_startup,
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
