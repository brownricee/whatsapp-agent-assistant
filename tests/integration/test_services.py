"""The integration seam: tests reach real Postgres and Redis, not fakes.

Locally these skip when the services are down. In CI (``CI=true``) they fail instead, so a
broken service container can never make the suite quietly pass.
"""

import pytest
import redis.asyncio as aioredis
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from tests.support import require_or_skip

pytestmark = pytest.mark.services


def test_postgres_is_reachable() -> None:
    engine = create_engine(get_settings().database_url, connect_args={"connect_timeout": 3})
    try:
        with engine.connect() as conn:
            assert conn.execute(text("SELECT 1")).scalar_one() == 1
    except (OSError, SQLAlchemyError) as exc:
        require_or_skip(f"Postgres unreachable: {type(exc).__name__}")
    finally:
        engine.dispose()


async def test_redis_is_reachable() -> None:
    # redis-py's from_url helper is unannotated
    client = aioredis.from_url(  # type: ignore[no-untyped-call]
        get_settings().redis_url, socket_connect_timeout=3
    )
    try:
        assert await client.ping() is True
    except (OSError, aioredis.RedisError) as exc:
        require_or_skip(f"Redis unreachable: {type(exc).__name__}")
    finally:
        await client.aclose()
