"""The Google link prompt: webhook -> queued job -> worker job run inline -> send.

A text from a user with no Google credentials gets a fixed "connect Google Calendar first" reply
with a fresh signed link every time, and the agent is never asked (no Anthropic request). PDFs and
unsupported types from an unlinked user keep the older behaviour: their fixed reply carries a link
on the first message and as a reminder once an hour. Linked users never get a link. Only external
HTTP is mocked (respx), as in test_worker_echo.
"""

import json
import re
import uuid
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import Engine, text

from app.core.link_token import verify_token
from app.ingestion.pdf import Unreadable
from app.ingestion.pipeline import UNREADABLE_REPLIES
from app.worker import process_message
from tests.fakes import FakeWhatsAppMedia, ScriptedAnthropic
from tests.support import FIRST_TEXT, SEND_URL, load_fixture, send_ok, sent_bodies, sign

pytestmark = pytest.mark.services

# The file in fixtures/document_message.json, served as bytes that are not a PDF: the reply is then
# fixed and needs no model, which is all these tests need from a document.
PDF_ACK = UNREADABLE_REPLIES[Unreadable.NOT_A_PDF]
DOCUMENT_MEDIA_ID = "900000000000001"


@pytest.fixture(autouse=True)
def _serve_the_document(media: FakeWhatsAppMedia) -> None:
    media.serve(DOCUMENT_MEDIA_ID, b"not a pdf")


SIGNING_SECRET = "test-link-signing-secret"
LINK_RE = re.compile(r"https://example\.test/auth/google/start\?token=(\S+)")


def _send_ok(n: int) -> httpx.Response:
    return send_ok(f"wamid.OUT{n}")


async def _receive(
    client: httpx.AsyncClient, db: Engine, n: int, fixture: str = "text_message.json"
) -> str:
    """POST the n-th signed owner message from ``fixture``; return its internal message id."""
    payload = json.loads(load_fixture(fixture))
    payload["entry"][0]["changes"][0]["value"]["messages"][0]["id"] = f"wamid.IN{n}"
    body = json.dumps(payload).encode()
    assert (await client.post("/webhook", content=body, headers=sign(body))).status_code == 200
    with db.connect() as conn:
        row: uuid.UUID = conn.execute(
            text("SELECT id FROM messages WHERE wa_message_id = :w"), {"w": f"wamid.IN{n}"}
        ).scalar_one()
    return str(row)


def _user_id(db: Engine) -> uuid.UUID:
    with db.connect() as conn:
        return conn.execute(text("SELECT id FROM users")).scalar_one()


def _assert_link_for_the_user(body: str, db: Engine) -> None:
    match = LINK_RE.search(body)
    assert match is not None
    assert verify_token(match.group(1), "link", SIGNING_SECRET) == _user_id(db)


async def test_text_from_an_unlinked_user_gets_the_connect_reply_with_a_link_and_no_llm_call(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1)])

    await process_message(worker_ctx, await _receive(client, db, 1))

    [body] = sent_bodies(send)
    assert body.startswith("Connect Google Calendar first")
    assert FIRST_TEXT not in body  # not an echo
    _assert_link_for_the_user(body, db)
    assert model.requests == []


async def test_every_text_from_an_unlinked_user_brings_a_link_not_one_an_hour(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1), _send_ok(2), _send_ok(3)])

    for n in (1, 2, 3):
        await process_message(worker_ctx, await _receive(client, db, n))

    bodies = sent_bodies(send)
    assert len(bodies) == 3
    for body in bodies:
        _assert_link_for_the_user(body, db)
    assert model.requests == []
    assert [k async for k in redis_client.scan_iter("link_prompt:*")] == []  # no window used


async def test_a_failed_send_of_the_connect_reply_can_be_retried_with_a_link(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
) -> None:
    send = graph.post(SEND_URL).mock(
        side_effect=[httpx.Response(500, json={"error": {"code": 1}}), _send_ok(2)]
    )
    await process_message(worker_ctx, await _receive(client, db, 1))

    await process_message(worker_ctx, await _receive(client, db, 2))

    assert all(LINK_RE.search(b) for b in sent_bodies(send))


async def test_pdf_from_an_unlinked_user_is_acknowledged_with_a_signed_link_the_first_time(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1)])

    await process_message(worker_ctx, await _receive(client, db, 1, "document_message.json"))

    [body] = sent_bodies(send)
    assert body.startswith(PDF_ACK)
    _assert_link_for_the_user(body, db)


async def test_second_pdf_soon_after_gets_no_other_link(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1), _send_ok(2)])
    await process_message(worker_ctx, await _receive(client, db, 1, "document_message.json"))
    await process_message(worker_ctx, await _receive(client, db, 2, "document_message.json"))

    first, second = sent_bodies(send)
    assert LINK_RE.search(first) is not None
    assert second == PDF_ACK


async def test_pdf_reminder_with_a_fresh_link_once_the_rate_limit_window_has_passed(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1), _send_ok(2)])
    await process_message(worker_ctx, await _receive(client, db, 1, "document_message.json"))
    # Simulate the window elapsing by dropping the rate-limit key (its only state).
    keys = [k async for k in redis_client.scan_iter("link_prompt:*")]
    assert len(keys) == 1
    await redis_client.delete(*keys)

    await process_message(worker_ctx, await _receive(client, db, 2, "document_message.json"))

    _assert_link_for_the_user(sent_bodies(send)[1], db)


async def test_no_link_on_a_pdf_once_credentials_are_stored(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[_send_ok(1)])
    message_id = await _receive(client, db, 1, "document_message.json")
    with db.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO google_credentials (user_id, refresh_token_enc, scopes) "
                "VALUES (:u, 'enc', 'calendar')"
            ),
            {"u": _user_id(db)},
        )

    await process_message(worker_ctx, message_id)

    assert sent_bodies(send) == [PDF_ACK]


async def test_failed_send_does_not_use_up_a_pdfs_rate_limit_window(
    client: httpx.AsyncClient,
    db: Engine,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    graph: Any,
) -> None:
    send = graph.post(SEND_URL).mock(
        side_effect=[httpx.Response(500, json={"error": {"code": 1}}), _send_ok(2)]
    )
    await process_message(worker_ctx, await _receive(client, db, 1, "document_message.json"))

    await process_message(worker_ctx, await _receive(client, db, 2, "document_message.json"))

    assert all(LINK_RE.search(b) for b in sent_bodies(send))  # the retry got its link too
