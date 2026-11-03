"""Inbound intake through POST /webhook, with real Postgres and Redis.

State is observed where the issue states its criteria: rows in Postgres and jobs in the queue.
"""

import json
import logging
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
from arq.connections import ArqRedis
from sqlalchemy import Engine, text

from app.core.config import get_settings
from tests.support import load_fixture, sign

pytestmark = pytest.mark.services

OWNER = "15555550100"
TEXT_WAMID = "wamid.HBgLMTU1NTU1NTAxMDAVAgASGBQzQTdDRjg1MDQ2RDBFMUQ2QzZBMQA="


async def _post(client: httpx.AsyncClient, body: bytes) -> httpx.Response:
    return await client.post("/webhook", content=body, headers=sign(body))


async def _jobs(redis_client: aioredis.Redis) -> list[tuple[str, tuple[Any, ...]]]:
    arq = ArqRedis(connection_pool=redis_client.connection_pool)
    return [(job.function, job.args) for job in await arq.queued_jobs()]


def _rows(db: Engine, sql: str) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text(sql)).all())


async def test_owner_text_message_creates_user_stores_one_message_and_enqueues_one_job(
    client: httpx.AsyncClient, db: Engine, redis_client: aioredis.Redis
) -> None:
    response = await _post(client, load_fixture("text_message.json"))

    assert response.status_code == 200
    [user] = _rows(db, "SELECT id, wa_phone, timezone FROM users")
    assert user.wa_phone == OWNER
    assert user.timezone == "America/Chicago"
    [message] = _rows(
        db,
        "SELECT id, user_id, wa_message_id, direction, type, body, status FROM messages",
    )
    assert message.user_id == user.id
    assert message.wa_message_id == TEXT_WAMID
    assert (message.direction, message.type, message.status) == ("in", "text", "received")
    assert message.body == "What is due this week?"
    # The job carries only the internal message ID, as a string.
    assert await _jobs(redis_client) == [("process_message", (str(message.id),))]


async def test_replay_with_redis_intact_adds_no_row_and_no_job(
    client: httpx.AsyncClient, db: Engine, redis_client: aioredis.Redis
) -> None:
    body = load_fixture("text_message.json")
    await _post(client, body)

    replay = await _post(client, load_fixture("duplicate_delivery.json"))

    assert replay.status_code == 200
    assert len(_rows(db, "SELECT 1 FROM messages")) == 1
    assert len(await _jobs(redis_client)) == 1


async def test_dedupe_key_has_a_seven_day_expiry(
    client: httpx.AsyncClient, db: Engine, redis_client: aioredis.Redis
) -> None:
    await _post(client, load_fixture("text_message.json"))

    ttl = await redis_client.ttl(f"wa:msg:{TEXT_WAMID}")

    assert 604_000 < ttl <= 604_800


async def test_replay_after_dedupe_keys_are_lost_is_stopped_by_postgres(
    client: httpx.AsyncClient, db: Engine, redis_client: aioredis.Redis
) -> None:
    body = load_fixture("text_message.json")
    await _post(client, body)
    [first_job] = await _jobs(redis_client)
    await redis_client.delete(f"wa:msg:{TEXT_WAMID}")

    replay = await _post(client, body)

    assert replay.status_code == 200
    assert len(_rows(db, "SELECT 1 FROM messages")) == 1
    assert await _jobs(redis_client) == [first_job]


async def test_message_from_a_non_owner_is_acknowledged_and_dropped(
    client: httpx.AsyncClient, db: Engine, redis_client: aioredis.Redis
) -> None:
    body = load_fixture("text_message.json").replace(OWNER.encode(), b"15555550999")

    response = await _post(client, body)

    assert response.status_code == 200
    assert _rows(db, "SELECT 1 FROM users") == []
    assert _rows(db, "SELECT 1 FROM messages") == []
    assert await _jobs(redis_client) == []
    assert await redis_client.keys("wa:msg:*") == []


async def test_payload_for_a_different_phone_number_id_is_acknowledged_and_dropped(
    client: httpx.AsyncClient, db: Engine, redis_client: aioredis.Redis
) -> None:
    other = get_settings().whatsapp_phone_number_id + "9"
    body = load_fixture("text_message.json").replace(
        get_settings().whatsapp_phone_number_id.encode(), other.encode()
    )

    response = await _post(client, body)

    assert response.status_code == 200
    assert _rows(db, "SELECT 1 FROM users") == []
    assert _rows(db, "SELECT 1 FROM messages") == []
    assert await _jobs(redis_client) == []


async def test_status_update_is_acknowledged_without_storing_or_enqueueing(
    client: httpx.AsyncClient, db: Engine, redis_client: aioredis.Redis
) -> None:
    response = await _post(client, load_fixture("status_update.json"))

    assert response.status_code == 200
    assert _rows(db, "SELECT 1 FROM users") == []
    assert _rows(db, "SELECT 1 FROM messages") == []
    assert await _jobs(redis_client) == []


async def test_last_inbound_at_is_set_and_advances_with_each_accepted_message(
    client: httpx.AsyncClient, db: Engine
) -> None:
    await _post(client, load_fixture("text_message.json"))
    [first] = _rows(db, "SELECT last_inbound_at FROM users")
    assert first.last_inbound_at is not None

    await _post(client, load_fixture("document_message.json"))

    [second] = _rows(db, "SELECT last_inbound_at FROM users")
    assert second.last_inbound_at > first.last_inbound_at
    assert len(_rows(db, "SELECT 1 FROM users")) == 1


async def test_unsupported_message_type_is_stored_and_enqueued(
    client: httpx.AsyncClient, db: Engine, redis_client: aioredis.Redis
) -> None:
    response = await _post(client, load_fixture("unsupported_message.json"))

    assert response.status_code == 200
    [message] = _rows(db, "SELECT id, type, body FROM messages")
    assert (message.type, message.body) == ("sticker", None)
    assert await _jobs(redis_client) == [("process_message", (str(message.id),))]


async def test_every_message_in_a_payload_is_handled(
    client: httpx.AsyncClient, db: Engine, redis_client: aioredis.Redis
) -> None:
    first = json.loads(load_fixture("text_message.json"))
    second = json.loads(load_fixture("document_message.json"))
    first["entry"].append(second["entry"][0])  # a second entry
    first["entry"][0]["changes"][0]["value"]["messages"].append(  # and a second message
        {
            "from": OWNER,
            "id": "wamid.extra",
            "timestamp": "1",
            "type": "text",
            "text": {"body": "x"},
        }
    )

    response = await _post(client, json.dumps(first).encode())

    assert response.status_code == 200
    assert len(_rows(db, "SELECT 1 FROM messages")) == 3
    assert len(await _jobs(redis_client)) == 3


async def test_one_structured_line_per_message_without_the_body(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    caplog: pytest.LogCaptureFixture,
) -> None:
    body = load_fixture("text_message.json")
    with caplog.at_level(logging.INFO, logger="app.api.webhook"):
        await _post(client, body)
        await _post(client, body)

    lines = [r for r in caplog.records if r.name == "app.api.webhook" and r.levelno == logging.INFO]
    [user] = _rows(db, "SELECT id FROM users")
    assert len(lines) == 2
    accepted, duplicate = lines
    assert accepted.__dict__["wa_message_id"] == TEXT_WAMID
    assert accepted.__dict__["user_id"] == str(user.id)
    assert accepted.__dict__["duplicate"] is False
    assert duplicate.__dict__["duplicate"] is True
    for line in lines:
        assert line.__dict__["latency_ms"] >= 0
        assert "What is due this week?" not in json.dumps(line.__dict__, default=str)
        assert "What is due this week?" not in line.getMessage()


@pytest.fixture
def formatted_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """The owner is configured the way a human writes a number, not as bare digits."""
    monkeypatch.setenv("OWNER_WA_PHONE", "+1 (555) 555-0100")
    get_settings.cache_clear()


@pytest.mark.parametrize("sender", [OWNER, "+15555550100"])
async def test_formatted_owner_setting_matches_sender_and_stores_digits(
    sender: str,
    formatted_owner: None,
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
) -> None:
    body = load_fixture("text_message.json").replace(OWNER.encode(), sender.encode())

    response = await _post(client, body)

    assert response.status_code == 200
    [user] = _rows(db, "SELECT wa_phone FROM users")
    assert user.wa_phone == OWNER
    assert len(await _jobs(redis_client)) == 1
