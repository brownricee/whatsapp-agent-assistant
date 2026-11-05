"""The Google link prompt: webhook -> queued job -> worker job run inline -> send.

An unlinked owner gets a signed link appended to the reply on the first message, and a fresh one
as a reminder later, but not on every message. Linked owners never get one. Only the Graph API is
mocked (respx), as in test_worker_echo.
"""

import json
import re
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
import respx
from arq.connections import ArqRedis
from sqlalchemy import Engine, text

from app.core.link_token import verify_token
from app.worker import process_message, shutdown, startup
from tests.support import load_fixture, sign

pytestmark = pytest.mark.services

SEND_URL = "https://graph.facebook.com/v21.0/1234567890/messages"
OWNER = "15555550100"
INBOUND_TEXT = "What is due this week?"
SIGNING_SECRET = "test-link-signing-secret"
LINK_RE = re.compile(r"https://example\.test/auth/google/start\?token=(\S+)")


def _send_ok(n: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "messaging_product": "whatsapp",
            "contacts": [{"input": OWNER, "wa_id": OWNER}],
            "messages": [{"id": f"wamid.OUT{n}"}],
        },
    )


@pytest.fixture
def graph() -> Any:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
async def worker_ctx(redis_client: aioredis.Redis) -> AsyncIterator[dict[str, Any]]:
    ctx: dict[str, Any] = {}
    await startup(ctx)
    ctx["redis"] = ArqRedis(connection_pool=redis_client.connection_pool)
    yield ctx
    await shutdown(ctx)


async def _send_text(client: httpx.AsyncClient, db: Engine, n: int) -> str:
    """POST the n-th signed owner text; return the internal id of the message it created."""
    payload = json.loads(load_fixture("text_message.json"))
    payload["entry"][0]["changes"][0]["value"]["messages"][0]["id"] = f"wamid.IN{n}"
    body = json.dumps(payload).encode()
    assert (await client.post("/webhook", content=body, headers=sign(body))).status_code == 200
    with db.connect() as conn:
        row: uuid.UUID = conn.execute(
            text("SELECT id FROM messages WHERE wa_message_id = :w"), {"w": f"wamid.IN{n}"}
        ).scalar_one()
    return str(row)


def _sent_bodies(send: Any) -> list[str]:
    return [json.loads(c.request.content)["text"]["body"] for c in send.calls]


def _user_id(db: Engine) -> uuid.UUID:
    with db.connect() as conn:
        return conn.execute(text("SELECT id FROM users")).scalar_one()


async def test_first_message_is_echoed_with_a_signed_link_for_the_user(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1)])
    await process_message(worker_ctx, await _send_text(client, db, 1))

    [body] = _sent_bodies(send)
    assert body.startswith(INBOUND_TEXT)
    match = LINK_RE.search(body)
    assert match is not None
    assert verify_token(match.group(1), "link", SIGNING_SECRET) == _user_id(db)


async def test_second_message_soon_after_gets_the_echo_without_another_link(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1), _send_ok(2)])
    await process_message(worker_ctx, await _send_text(client, db, 1))
    await process_message(worker_ctx, await _send_text(client, db, 2))

    first, second = _sent_bodies(send)
    assert LINK_RE.search(first) is not None
    assert second == INBOUND_TEXT


async def test_reminder_with_a_fresh_link_once_the_rate_limit_window_has_passed(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1), _send_ok(2)])
    await process_message(worker_ctx, await _send_text(client, db, 1))
    # Simulate the window elapsing by dropping the rate-limit key (its only state).
    keys = [k async for k in redis_client.scan_iter("link_prompt:*")]
    assert len(keys) == 1
    await redis_client.delete(*keys)

    await process_message(worker_ctx, await _send_text(client, db, 2))

    bodies = _sent_bodies(send)
    reminder = LINK_RE.search(bodies[1])
    assert reminder is not None
    assert verify_token(reminder.group(1), "link", SIGNING_SECRET) == _user_id(db)


async def test_no_link_once_credentials_are_stored(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1)])
    message_id = await _send_text(client, db, 1)
    with db.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO google_credentials (user_id, refresh_token_enc, scopes) "
                "VALUES (:u, 'enc', 'calendar')"
            ),
            {"u": _user_id(db)},
        )

    await process_message(worker_ctx, message_id)

    assert _sent_bodies(send) == [INBOUND_TEXT]


async def test_failed_send_does_not_use_up_the_rate_limit_window(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(
        side_effect=[httpx.Response(500, json={"error": {"code": 1}}), _send_ok(2)]
    )
    await process_message(worker_ctx, await _send_text(client, db, 1))

    await process_message(worker_ctx, await _send_text(client, db, 2))

    assert all(LINK_RE.search(b) for b in _sent_bodies(send))
