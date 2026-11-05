"""After the OAuth callback: "Calendar connected." over WhatsApp, and the link prompt stops.

The callback and the webhook run through the real HTTP app and queue their jobs; ``run_queued``
then runs every queued job with the function ``WorkerSettings`` registers for it. Only external
HTTP is mocked: Google's token endpoint and the Graph API (respx).
"""

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis
from arq.constants import default_queue_name, job_key_prefix
from sqlalchemy import Engine, text

from app.core.link_token import sign_token
from app.worker import send_notice, sweep_stranded
from tests.conftest import TEST_ENV
from tests.support import (
    FIRST_TEXT,
    GOOGLE_TOKEN_URL,
    SEND_URL,
    google_granted,
    receive_text,
    send_ok,
    sent_bodies,
)

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("redis_client")]

RunQueued = Callable[[], Awaitable[list[str]]]  # the run_queued fixture

CONNECTED = "Calendar connected."
LINK = "/auth/google/start?token="


async def sign_in(client: httpx.AsyncClient, user_id: uuid.UUID, **params: str) -> httpx.Response:
    """Follow Google's redirect back to the callback, as the owner's browser would."""
    state = sign_token(user_id, "oauth-state", TEST_ENV["LINK_SIGNING_SECRET"])
    return await client.get("/auth/google/callback", params={"state": state, **params})


def outbound(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(
            conn.execute(
                text("SELECT * FROM messages WHERE direction = 'out' ORDER BY created_at")
            ).mappings()
        )


async def test_calendar_connected_is_sent_over_whatsapp_after_success(
    client: httpx.AsyncClient,
    db: Engine,
    owner: uuid.UUID,
    graph: Any,
    run_queued: RunQueued,
) -> None:
    graph.post(GOOGLE_TOKEN_URL).mock(return_value=google_granted())
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.NOTICE1"))

    assert (await sign_in(client, owner, code="auth-code")).status_code == 200
    await run_queued()

    assert sent_bodies(send) == [CONNECTED]
    assert send.calls.last.request.content.count(b'"to":"15555550100"') == 1
    [notice] = outbound(db)
    assert (notice["user_id"], notice["body"]) == (owner, CONNECTED)
    assert (notice["status"], notice["wa_message_id"]) == ("sent", "wamid.NOTICE1")


async def test_replies_after_linking_carry_no_link(
    client: httpx.AsyncClient,
    db: Engine,
    owner: uuid.UUID,
    graph: Any,
    run_queued: RunQueued,
) -> None:
    graph.post(GOOGLE_TOKEN_URL).mock(return_value=google_granted())
    send = graph.post(SEND_URL).mock(side_effect=[send_ok("wamid.NOTICE1"), send_ok("wamid.OUT1")])
    await sign_in(client, owner, code="auth-code")
    await run_queued()

    await receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    await run_queued()

    assert sent_bodies(send) == [CONNECTED, FIRST_TEXT]


async def test_after_declining_the_next_message_brings_a_fresh_link(
    client: httpx.AsyncClient,
    db: Engine,
    owner: uuid.UUID,
    graph: Any,
    run_queued: RunQueued,
) -> None:
    send = graph.post(SEND_URL).mock(side_effect=[send_ok("wamid.OUT1"), send_ok("wamid.OUT2")])
    await receive_text(client, db, "wamid.IN1", FIRST_TEXT)
    await run_queued()  # the first reply carries a link and starts the one-hour reminder window

    await sign_in(client, owner, error="access_denied")
    await receive_text(client, db, "wamid.IN2", FIRST_TEXT)
    await run_queued()

    first, second = sent_bodies(send)
    assert LINK in first
    assert LINK in second  # within the hour, but the owner is not left without a way to retry


async def test_a_notice_is_sent_once_even_if_its_job_runs_again(
    client: httpx.AsyncClient,
    db: Engine,
    owner: uuid.UUID,
    graph: Any,
    worker_ctx: dict[str, Any],
    run_queued: RunQueued,
) -> None:
    graph.post(GOOGLE_TOKEN_URL).mock(return_value=google_granted())
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.NOTICE1"))
    await sign_in(client, owner, code="auth-code")
    await run_queued()
    [notice] = outbound(db)

    await send_notice(worker_ctx, str(notice["id"]))  # at-least-once delivery of the job

    assert sent_bodies(send) == [CONNECTED]


@pytest.mark.parametrize(
    ("graph_answer", "status"),
    [
        # Graph refused it: nothing was delivered.
        pytest.param(httpx.Response(400, json={"error": {"code": 131030}}), "failed", id="refused"),
        # The request may have reached Meta: kept "sending", so it is never sent again.
        pytest.param(httpx.ReadTimeout("timed out"), "sending", id="outcome-unknown"),
    ],
)
async def test_a_notice_that_could_not_be_sent_is_not_resent(
    client: httpx.AsyncClient,
    db: Engine,
    owner: uuid.UUID,
    graph: Any,
    worker_ctx: dict[str, Any],
    run_queued: RunQueued,
    graph_answer: httpx.Response | Exception,
    status: str,
) -> None:
    graph.post(GOOGLE_TOKEN_URL).mock(return_value=google_granted())
    send = graph.post(SEND_URL).mock(side_effect=[graph_answer, send_ok("wamid.NOTICE1")])
    await sign_in(client, owner, code="auth-code")
    await run_queued()
    [notice] = outbound(db)

    await send_notice(worker_ctx, str(notice["id"]))

    assert send.call_count == 1
    [notice] = outbound(db)
    assert (notice["status"], notice["wa_message_id"]) == (status, None)


async def test_a_notice_whose_enqueue_was_lost_is_sent_by_the_sweep(
    client: httpx.AsyncClient,
    db: Engine,
    owner: uuid.UUID,
    graph: Any,
    redis_client: aioredis.Redis,
    worker_ctx: dict[str, Any],
    run_queued: RunQueued,
) -> None:
    graph.post(GOOGLE_TOKEN_URL).mock(return_value=google_granted())
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.NOTICE1"))
    await sign_in(client, owner, code="auth-code")
    [notice] = outbound(db)
    # As if the enqueue after the commit had failed: the notice has no job.
    await redis_client.delete(default_queue_name, f"{job_key_prefix}send_notice:{notice['id']}")
    with db.begin() as conn:
        conn.execute(text("UPDATE messages SET created_at = now() - interval '10 minutes'"))

    await sweep_stranded(worker_ctx)
    assert await run_queued() == ["send_notice"]

    assert sent_bodies(send) == [CONNECTED]


async def test_a_notice_without_a_body_is_failed_not_sent_empty(
    db: Engine, owner: uuid.UUID, graph: Any, worker_ctx: dict[str, Any]
) -> None:
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.NOTICE1"))
    with db.begin() as conn:
        notice_id: uuid.UUID = conn.execute(
            text(
                "INSERT INTO messages (user_id, direction, type, status) "
                "VALUES (:u, 'out', 'text', 'queued') RETURNING id"
            ),
            {"u": owner},
        ).scalar_one()

    await send_notice(worker_ctx, str(notice_id))

    assert not send.called
    [notice] = outbound(db)
    assert notice["status"] == "failed"
