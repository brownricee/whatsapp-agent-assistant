"""The echo end to end: signed webhook POST -> queued job -> worker job run inline -> send.

Only the Graph API is mocked (respx). The job is the one the webhook really enqueued: its name and
argument are read back from the queue, then ``process_message`` is awaited in-process with the
worker's own startup/shutdown hooks, so no internal collaborator is replaced.
"""

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
import respx
from arq.connections import ArqRedis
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


@pytest.fixture
def graph() -> Any:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
async def worker_ctx() -> AsyncIterator[dict[str, Any]]:
    ctx: dict[str, Any] = {}
    await startup(ctx)
    yield ctx
    await shutdown(ctx)


async def _receive_text_message(client: httpx.AsyncClient, redis_client: aioredis.Redis) -> str:
    """POST the signed text fixture; return the argument of the job the API enqueued."""
    body = load_fixture("text_message.json")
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
    message_id = await _receive_text_message(client, redis_client)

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
    message_id = await _receive_text_message(client, redis_client)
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
    message_id = await _receive_text_message(client, redis_client)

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
    message_id = await _receive_text_message(client, redis_client)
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
    message_id = await _receive_text_message(client, redis_client)
    caplog.set_level(logging.DEBUG)

    await process_message(worker_ctx, message_id)

    logged = "\n".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    assert INBOUND_TEXT not in logged
    assert "test-access-token" not in logged
