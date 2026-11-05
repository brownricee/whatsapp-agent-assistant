"""Fixtures shared by the worker tests (echo, lock, sweep, link prompt, Google notice) and the
OAuth callback tests (``owner``, ``google``).

None is autouse: a module opts in with ``pytest.mark.usefixtures("linked_owner", ...)`` or by
naming the fixture as an argument.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest
import redis.asyncio as aioredis
import respx
from arq.connections import ArqRedis
from arq.constants import default_queue_name, job_key_prefix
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
def owner(db: Engine) -> uuid.UUID:
    """The owner, not yet linked to Google; the user id."""
    with db.begin() as conn:
        user_id: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES (:p) RETURNING id"), {"p": OWNER}
        ).scalar_one()
    return user_id


@pytest.fixture
def quick_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep waits for the lock short so the tests stay fast; the behaviour is the same."""
    monkeypatch.setattr(worker_module, "RETRY_DELAY_SECONDS", 0.05)


@pytest.fixture
def graph() -> Any:
    """External HTTP, mocked: the Graph API and Google's token endpoint. Nothing else is."""
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
def google(graph: Any) -> Any:
    """The same mock as ``graph``, named for the Google routes a test adds to it."""
    return graph


@pytest.fixture
async def worker_ctx(redis_client: aioredis.Redis) -> AsyncIterator[dict[str, Any]]:
    """A job context built by the worker's own startup/shutdown hooks."""
    ctx: dict[str, Any] = {}
    await startup(ctx)
    ctx["redis"] = ArqRedis(connection_pool=redis_client.connection_pool)  # arq provides this
    yield ctx
    await shutdown(ctx)


@pytest.fixture
def run_queued(worker_ctx: dict[str, Any]) -> Callable[[], Awaitable[list[str]]]:
    """Take every job off the real queue and run it, as the worker would, until none is left.

    Each job is run by the function ``WorkerSettings`` registers under its name, in the worker's
    own context. Returns the job names in the order run. Unlike ``run_worker`` this needs no arq
    ``Worker``, so it also runs against a local fakeredis; it does not handle ``Retry``.
    """
    functions = {f.__name__: f for f in WorkerSettings.functions}
    redis: ArqRedis = worker_ctx["redis"]

    async def run() -> list[str]:
        ran: list[str] = []
        while jobs := await redis.queued_jobs():
            for job in sorted(jobs, key=lambda j: j.score or 0):
                assert job.job_id is not None
                await redis.zrem(default_queue_name, job.job_id)
                await redis.delete(job_key_prefix + job.job_id)
                await functions[job.function](worker_ctx, *job.args, **job.kwargs)
                ran.append(job.function)
        return ran

    return run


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
