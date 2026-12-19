"""Fixtures shared by the worker tests (echo, lock, sweep, link prompt, Google notice) and the
OAuth callback tests (``owner``, ``graph``).

None is autouse: a module opts in with ``pytest.mark.usefixtures("linked_owner", ...)`` or by
naming the fixture as an argument.
"""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from itertools import count
from typing import Any

import pytest
import redis.asyncio as aioredis
import respx
from arq.connections import ArqRedis
from arq.constants import default_queue_name, job_key_prefix
from arq.worker import Worker
from pydantic import SecretStr
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

import app.worker as worker_module
from app.core.config import get_settings
from app.core.token_cipher import TokenCipher
from app.worker import WorkerSettings, shutdown, startup
from tests.conftest import TEST_ENV
from tests.fakes import FakeCalendar, FakeVoyage, FakeWhatsAppMedia, ScriptedAnthropic
from tests.support import (
    GOOGLE_ACCESS_TOKEN,
    OWNER,
    SEND_URL,
    TEST_TOKEN_ENCRYPTION_KEY,
    Run,
    require_or_skip,
    send_ok,
)


@pytest.fixture
def linked_owner(db: Engine) -> uuid.UUID:
    """The owner, linked to Google: real encrypted tokens, so the agent can call Calendar."""
    cipher = TokenCipher(SecretStr(TEST_TOKEN_ENCRYPTION_KEY))
    with db.begin() as conn:
        user_id: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES (:p) RETURNING id"), {"p": OWNER}
        ).scalar_one()
        conn.execute(
            text(
                "INSERT INTO google_credentials "
                "(user_id, refresh_token_enc, access_token_enc, expires_at, scopes) "
                "VALUES (:u, :r, :a, now() + interval '1 hour', 'calendar')"
            ),
            {
                "u": user_id,
                "r": cipher.encrypt("refresh-token"),
                "a": cipher.encrypt(GOOGLE_ACCESS_TOKEN),
            },
        )
    return user_id


@pytest.fixture
def linked_any_day(db: Engine, linked_owner: uuid.UUID) -> uuid.UUID:
    """``linked_owner`` with a Google token good until 2030, so a test can set the worker's clock
    to any day before then without a token refresh; the user id."""
    with db.begin() as conn:
        conn.execute(text("UPDATE google_credentials SET expires_at = '2030-01-01Z'"))
    return linked_owner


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
def send(graph: Any) -> Any:
    """Graph's send endpoint, accepting every reply (``wamid.OUT1``, ``wamid.OUT2``, ...); the
    respx route, for ``sent_bodies``."""
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    return graph.post(SEND_URL).mock(side_effect=lambda request: next(replies))


@pytest.fixture
def model(graph: Any) -> ScriptedAnthropic:
    """The Anthropic Messages API, scripted by the test; records every request."""
    return ScriptedAnthropic(graph)


@pytest.fixture
def calendar(graph: Any) -> FakeCalendar:
    """The owner's primary Google Calendar, in memory, behind the ``linked_owner`` token."""
    return FakeCalendar(graph, GOOGLE_ACCESS_TOKEN)


@pytest.fixture
def echoing_model(model: ScriptedAnthropic, calendar: FakeCalendar) -> ScriptedAnthropic:
    """A model that answers every message with the user's own text, and an empty calendar: for
    tests of the worker's claim, lock, sweep and send behaviour, where the reply is not the point.
    """
    model.echo()
    return model


@pytest.fixture
async def worker_ctx(
    redis_client: aioredis.Redis, request: pytest.FixtureRequest
) -> AsyncIterator[dict[str, Any]]:
    """A job context built by the worker's own startup/shutdown hooks. A test that uses ``voyage``
    gets it set up first, so startup sees ``VOYAGE_API_KEY``."""
    if "voyage" in request.fixturenames:
        request.getfixturevalue("voyage")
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


@pytest.fixture
def media(graph: Any) -> FakeWhatsAppMedia:
    """The Graph media API: serves the bytes a test registers under a media id."""
    return FakeWhatsAppMedia(graph, "test-access-token")


VOYAGE_TEST_KEY = "test-voyage-key"


@pytest.fixture
def voyage(graph: Any, monkeypatch: pytest.MonkeyPatch) -> FakeVoyage:
    """Voyage AI's embeddings endpoint, with ``VOYAGE_API_KEY`` set. Without this fixture the key
    is blank, so nothing is embedded and no Voyage request is ever made."""
    monkeypatch.setenv("VOYAGE_API_KEY", VOYAGE_TEST_KEY)
    get_settings.cache_clear()
    return FakeVoyage(graph, VOYAGE_TEST_KEY)


def _eval_database_url() -> str:
    """The eval database next to the test database: ``<name minus _test>_eval_test``."""
    url = make_url(os.environ.get("DATABASE_URL", TEST_ENV["DATABASE_URL"]))
    name = (url.database or "").removesuffix("_test")
    return url.set(database=f"{name}_eval_test").render_as_string(hide_password=False)


@pytest.fixture
def eval_database_url() -> str:
    url = _eval_database_url()
    server = create_engine(
        make_url(url).set(database="postgres"), connect_args={"connect_timeout": 3}
    )
    try:
        with server.connect() as conn:
            conn.execute(text("SELECT 1"))
    except (OSError, SQLAlchemyError) as exc:
        require_or_skip(f"Postgres unreachable: {type(exc).__name__}")
    finally:
        server.dispose()
    return url
