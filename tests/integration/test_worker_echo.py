"""The echo end to end: signed webhook POST -> queued job -> worker job run inline -> send.

Only the Graph API is mocked (respx). The job is the one the webhook really enqueued: its name and
argument are read back from the queue, then ``process_message`` is awaited in-process with the
worker's own startup/shutdown hooks, so no internal collaborator is replaced.
"""

import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
import respx
from arq.connections import ArqRedis
from arq.worker import Retry
from sqlalchemy import Engine, text

from app.worker import WorkerSettings, process_message, shutdown, startup
from tests.support import load_fixture, sign

pytestmark = pytest.mark.services

SEND_URL = "https://graph.facebook.com/v21.0/1234567890/messages"
OWNER = "15555550100"
INBOUND_TEXT = "What is due this week?"  # the body of fixtures/text_message.json
OUT_WAMID = "wamid.OUTBOUND1"
SEND_OK = {
    "messaging_product": "whatsapp",
    "contacts": [{"input": OWNER, "wa_id": OWNER}],
    "messages": [{"id": OUT_WAMID}],
}


@pytest.fixture(autouse=True)
def linked_owner(db: Engine) -> None:
    """These tests are about replies, not the Google link prompt (see test_google_link_prompt):
    the owner already has credentials, so no link is appended to any reply."""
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


@pytest.fixture
def graph() -> Any:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
async def worker_ctx(redis_client: aioredis.Redis) -> AsyncIterator[dict[str, Any]]:
    ctx: dict[str, Any] = {}
    await startup(ctx)
    ctx["redis"] = ArqRedis(connection_pool=redis_client.connection_pool)  # arq provides this
    yield ctx
    await shutdown(ctx)


async def _receive_message(
    client: httpx.AsyncClient, redis_client: aioredis.Redis, fixture: str = "text_message.json"
) -> str:
    """POST a signed fixture; return the argument of the job the API enqueued."""
    body = load_fixture(fixture)
    response = await client.post("/webhook", content=body, headers=sign(body))
    assert response.status_code == 200
    arq = ArqRedis(connection_pool=redis_client.connection_pool)
    [job] = await arq.queued_jobs()
    assert job.function == "process_message"
    assert job.function in {f.__name__ for f in WorkerSettings.functions}
    [message_id] = job.args
    assert isinstance(message_id, str)
    return message_id


def _rows(db: Engine, sql: str) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text(sql)).all())


async def test_owner_text_is_echoed_with_exactly_one_send(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client)

    await process_message(worker_ctx, message_id)

    assert send.call_count == 1
    request = send.calls.last.request
    assert request.headers["Authorization"] == "Bearer test-access-token"
    assert json.loads(request.content) == {
        "messaging_product": "whatsapp",
        "to": OWNER,
        "type": "text",
        "text": {"body": INBOUND_TEXT},
    }


async def test_inbound_ends_replied_and_the_outbound_row_references_it(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client)
    assert _rows(db, "SELECT status FROM messages")[0].status == "received"

    await process_message(worker_ctx, message_id)

    [inbound] = _rows(db, "SELECT id, user_id, status FROM messages WHERE direction = 'in'")
    assert (str(inbound.id), inbound.status) == (message_id, "replied")
    [outbound] = _rows(
        db,
        "SELECT user_id, wa_message_id, type, body, status, reply_to_message_id "
        "FROM messages WHERE direction = 'out'",
    )
    assert outbound.reply_to_message_id == inbound.id
    assert outbound.user_id == inbound.user_id
    assert (outbound.wa_message_id, outbound.type, outbound.body) == (
        OUT_WAMID,
        "text",
        INBOUND_TEXT,
    )


async def test_send_failure_marks_the_message_failed_and_stores_no_reply(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    graph.post(SEND_URL).mock(return_value=httpx.Response(500, json={"error": {"code": 1}}))
    message_id = await _receive_message(client, redis_client)

    await process_message(worker_ctx, message_id)

    assert [r.status for r in _rows(db, "SELECT status FROM messages WHERE direction = 'in'")] == [
        "failed"
    ]
    assert _rows(db, "SELECT 1 FROM messages WHERE direction = 'out'") == []


async def test_rerunning_the_job_for_a_replied_message_sends_nothing(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client)
    await process_message(worker_ctx, message_id)

    await process_message(worker_ctx, message_id)

    assert send.call_count == 1
    assert len(_rows(db, "SELECT 1 FROM messages WHERE direction = 'out'")) == 1


async def test_logs_contain_neither_the_message_body_nor_the_access_token(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client)
    caplog.set_level(logging.DEBUG)

    await process_message(worker_ctx, message_id)

    logged = "\n".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    assert INBOUND_TEXT not in logged
    assert "test-access-token" not in logged


# --- per-user lock and ordering (#6) ---------------------------------------------------------


def _lock_key(db: Engine) -> str:
    [user] = _rows(db, "SELECT id FROM users")
    return f"lock:user:{user.id}"


async def _receive_second_text(client: httpx.AsyncClient, db: Engine, body_text: str) -> str:
    """POST a second signed text from the owner; return its internal message id."""
    payload = json.loads(load_fixture("text_message.json"))
    message = payload["entry"][0]["changes"][0]["value"]["messages"][0]
    message["id"] = "wamid.SECOND"
    message["text"]["body"] = body_text
    body = json.dumps(payload).encode()
    response = await client.post("/webhook", content=body, headers=sign(body))
    assert response.status_code == 200
    [row] = _rows(db, "SELECT id FROM messages WHERE wa_message_id = 'wamid.SECOND'")
    return str(row.id)


async def test_job_that_finds_the_lock_held_is_retried_later_and_does_not_send(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client)
    await redis_client.set(_lock_key(db), "someone-else", ex=120)

    with pytest.raises(Retry) as retry:
        await process_message(worker_ctx, message_id)

    assert retry.value.defer_score is not None and retry.value.defer_score > 0
    assert send.call_count == 0
    assert await redis_client.get(_lock_key(db)) == b"someone-else"  # not ours to release
    assert _rows(db, "SELECT status FROM messages")[0].status == "received"


async def test_lock_is_released_after_success(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client)

    await process_message(worker_ctx, message_id)

    assert await redis_client.exists(_lock_key(db)) == 0


async def test_lock_is_released_after_failure(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    graph.post(SEND_URL).mock(return_value=httpx.Response(500, json={"error": {"code": 1}}))
    message_id = await _receive_message(client, redis_client)

    await process_message(worker_ctx, message_id)

    assert await redis_client.exists(_lock_key(db)) == 0


async def test_lock_is_released_when_the_job_crashes(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    graph.post(SEND_URL).mock(side_effect=RuntimeError("boom"))
    message_id = await _receive_message(client, redis_client)

    with pytest.raises(RuntimeError):
        await process_message(worker_ctx, message_id)

    assert await redis_client.exists(_lock_key(db)) == 0


async def test_two_quick_messages_are_echoed_in_the_order_sent_even_if_picked_up_swapped(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(
        side_effect=[
            httpx.Response(200, json=SEND_OK),
            httpx.Response(200, json={**SEND_OK, "messages": [{"id": "wamid.OUTBOUND2"}]}),
        ]
    )
    first = await _receive_message(client, redis_client)
    second = await _receive_second_text(client, db, "And what about next week?")

    # The worker picks the later message up first: it must wait for the earlier one.
    with pytest.raises(Retry):
        await process_message(worker_ctx, second)
    assert send.call_count == 0
    await process_message(worker_ctx, first)
    await process_message(worker_ctx, second)

    assert [json.loads(c.request.content)["text"]["body"] for c in send.calls] == [
        INBOUND_TEXT,
        "And what about next week?",
    ]


# --- replies to non-text messages (#7) -------------------------------------------------------

PDF_ACK = "Got your PDF. I can't read PDFs yet."
UNSUPPORTED_REPLY = "I can handle text and PDFs"
DOCUMENT_MEDIA_ID = "900000000000001"  # the media id in fixtures/document_message.json


async def test_pdf_is_recorded_with_its_media_id_and_acknowledged_once(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client, "document_message.json")

    await process_message(worker_ctx, message_id)

    assert [json.loads(c.request.content)["text"]["body"] for c in send.calls] == [PDF_ACK]
    [inbound] = _rows(db, "SELECT type, media_id, status FROM messages WHERE direction = 'in'")
    assert (inbound.type, inbound.media_id, inbound.status) == (
        "document",
        DOCUMENT_MEDIA_ID,
        "replied",
    )
    [outbound] = _rows(db, "SELECT body FROM messages WHERE direction = 'out'")
    assert outbound.body == PDF_ACK


async def test_unsupported_type_gets_the_capabilities_reply_once(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client, "unsupported_message.json")

    await process_message(worker_ctx, message_id)

    assert [json.loads(c.request.content)["text"]["body"] for c in send.calls] == [
        UNSUPPORTED_REPLY
    ]
    [inbound] = _rows(db, "SELECT status FROM messages WHERE direction = 'in'")
    assert inbound.status == "replied"


@pytest.mark.parametrize("fixture", ["document_message.json", "unsupported_message.json"])
async def test_replaying_a_non_text_payload_produces_no_second_reply(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    fixture: str,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client, fixture)
    await process_message(worker_ctx, message_id)

    body = load_fixture(fixture)
    replay = await client.post("/webhook", content=body, headers=sign(body))
    await process_message(worker_ctx, message_id)

    assert replay.status_code == 200
    assert send.call_count == 1
    assert len(_rows(db, "SELECT 1 FROM messages WHERE direction = 'out'")) == 1


# --- send intent before the send (#14) -------------------------------------------------------


def _delivered_then_crash(request: httpx.Request) -> httpx.Response:
    """Meta took the message, then the worker died before it could record anything."""
    raise RuntimeError("worker died after the send")


async def test_retry_after_a_crash_between_send_and_commit_does_not_send_again(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=_delivered_then_crash)
    message_id = await _receive_message(client, redis_client)
    with pytest.raises(RuntimeError):
        await process_message(worker_ctx, message_id)
    send.mock(side_effect=None, return_value=httpx.Response(200, json=SEND_OK))
    caplog.set_level(logging.WARNING)

    await process_message(worker_ctx, message_id)

    assert send.call_count == 1
    [inbound] = _rows(db, "SELECT status FROM messages WHERE direction = 'in'")
    assert inbound.status == "failed"
    assert any(
        r.levelno == logging.WARNING and getattr(r, "message_id", None) == message_id
        for r in caplog.records
    )


async def test_send_intent_is_committed_before_the_send(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    seen_during_send: list[Any] = []

    def send_and_look(request: httpx.Request) -> httpx.Response:
        seen_during_send.extend(
            _rows(
                db,
                "SELECT o.status, o.wa_message_id, o.reply_to_message_id = i.id AS linked "
                "FROM messages o JOIN messages i ON i.direction = 'in' "
                "WHERE o.direction = 'out'",
            )
        )
        return httpx.Response(200, json=SEND_OK)

    graph.post(SEND_URL).mock(side_effect=send_and_look)
    message_id = await _receive_message(client, redis_client)

    await process_message(worker_ctx, message_id)

    [intent] = seen_during_send
    assert (intent.status, intent.wa_message_id, intent.linked) == ("sending", None, True)
    [outbound] = _rows(db, "SELECT status, wa_message_id FROM messages WHERE direction = 'out'")
    assert (outbound.status, outbound.wa_message_id) == ("sent", OUT_WAMID)


async def test_a_retry_after_a_send_error_sends_and_records_one_reply(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(
        side_effect=[
            httpx.Response(500, json={"error": {"code": 1}}),
            httpx.Response(200, json=SEND_OK),
        ]
    )
    message_id = await _receive_message(client, redis_client)
    await process_message(worker_ctx, message_id)

    await process_message(worker_ctx, message_id)

    assert send.call_count == 2
    [inbound] = _rows(db, "SELECT status FROM messages WHERE direction = 'in'")
    assert inbound.status == "replied"
    [outbound] = _rows(db, "SELECT status, wa_message_id FROM messages WHERE direction = 'out'")
    assert (outbound.status, outbound.wa_message_id) == ("sent", OUT_WAMID)


async def test_a_recorded_reply_heals_a_stuck_inbound_to_replied_without_sending(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(return_value=httpx.Response(200, json=SEND_OK))
    message_id = await _receive_message(client, redis_client)
    await process_message(worker_ctx, message_id)
    with db.begin() as conn:  # as if the inbound status had never been committed
        conn.execute(text("UPDATE messages SET status = 'processing' WHERE direction = 'in'"))

    await process_message(worker_ctx, message_id)

    assert send.call_count == 1
    [inbound] = _rows(db, "SELECT status FROM messages WHERE direction = 'in'")
    assert inbound.status == "replied"
