"""Shared test setup.

Conventions for this repo (set by the scaffold ticket):
- Tests go through the HTTP boundary (ASGI client) with real Postgres and Redis.
- Only external HTTP (WhatsApp, Google) is mocked, with respx.
- Tests that need real services carry the ``services`` marker. They skip when the
  services are unreachable, unless ``CI=true``, where unreachable services are a failure.
"""

import asyncio
import os
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
import redis.asyncio as aioredis
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.main import create_app
from tests.support import TEST_TOKEN_ENCRYPTION_KEY, require_or_skip

ROOT = Path(__file__).parent.parent

if sys.platform == "win32":
    # psycopg's async mode cannot run on Windows' default Proactor loop. Linux (CI, prod) is fine.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

TEST_ENV: dict[str, str] = {
    "DATABASE_URL": "postgresql+psycopg://course:course@localhost:5432/course_test",
    "REDIS_URL": "redis://localhost:6379/15",
    "WHATSAPP_ACCESS_TOKEN": "test-access-token",
    "WHATSAPP_PHONE_NUMBER_ID": "1234567890",
    "WHATSAPP_APP_SECRET": "test-app-secret",
    "WHATSAPP_VERIFY_TOKEN": "test-verify-token",
    "OWNER_WA_PHONE": "15555550100",
    "GOOGLE_CLIENT_ID": "test-client-id",
    "GOOGLE_CLIENT_SECRET": "test-client-secret",
    "GOOGLE_REDIRECT_URI": "https://example.test/auth/google/callback",
    # A real Fernet key (TOKEN_ENCRYPTION_KEY must be one); used only in tests.
    "TOKEN_ENCRYPTION_KEY": TEST_TOKEN_ENCRYPTION_KEY,
    "ANTHROPIC_API_KEY": "test-anthropic-key",
    "LINK_SIGNING_SECRET": "test-link-signing-secret",
    "PUBLIC_BASE_URL": "https://example.test",
}


@pytest.fixture(autouse=True)
def app_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give every test a complete, fake environment. Real values never reach tests."""
    for key, value in TEST_ENV.items():
        # CI supplies real service URLs for these two; keep them when present.
        if key in {"DATABASE_URL", "REDIS_URL"} and key in os.environ:
            continue
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app()
    # ASGITransport does not run lifespan events itself; do it so connections are closed.
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            yield c


def _service_urls() -> tuple[str, str]:
    return (
        os.environ.get("DATABASE_URL", TEST_ENV["DATABASE_URL"]),
        os.environ.get("REDIS_URL", TEST_ENV["REDIS_URL"]),
    )


@pytest.fixture(scope="session")
def migrated_database() -> Engine:
    """A sync engine on the test database with the schema built by Alembic (never create_all).

    Skips locally / fails in CI when Postgres is unreachable. Refuses to touch a database whose
    name does not end in ``_test``, because the fixtures below wipe it.
    """
    database_url, _ = _service_urls()
    engine = create_engine(database_url, connect_args={"connect_timeout": 3})
    if not (engine.url.database or "").endswith("_test"):
        pytest.fail("refusing to reset a database whose name does not end in _test")
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except (OSError, SQLAlchemyError) as exc:
        require_or_skip(f"Postgres unreachable: {type(exc).__name__}")
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    return engine


@pytest.fixture
def db(migrated_database: Engine) -> Iterator[Engine]:
    """Empty tables for each test."""
    with migrated_database.begin() as conn:
        conn.execute(text("TRUNCATE users CASCADE"))
    yield migrated_database


@pytest.fixture
async def redis_client() -> AsyncIterator[aioredis.Redis]:
    """An empty Redis (database 15) for each test."""
    _, redis_url = _service_urls()
    # redis-py's from_url helper is unannotated
    r: aioredis.Redis = aioredis.from_url(  # type: ignore[no-untyped-call]
        redis_url, socket_connect_timeout=3
    )
    if not redis_url.rstrip("/").endswith("/15"):
        pytest.fail("refusing to flush a Redis database other than 15")
    try:
        await r.flushdb()
    except (OSError, aioredis.RedisError) as exc:
        require_or_skip(f"Redis unreachable: {type(exc).__name__}")
    yield r
    await r.aclose()
