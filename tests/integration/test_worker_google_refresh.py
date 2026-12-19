"""Google access keeps working without re-linking, and breaks gracefully when it truly can't.

Through the worker's reply path with real Postgres and Redis; respx stands in for Graph, the
Anthropic Messages API (scripted), Google Calendar (the token it accepts can be changed) and
Google's token endpoint. The clock is fixed: Thursday 2026-11-19, 10:00 in Chicago.
"""

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx
from pydantic import BaseModel, SecretStr
from sqlalchemy import Engine, text

from app.agent.tools import Tool, ToolContext, ToolRegistry
from app.core.logging import JsonFormatter
from app.core.token_cipher import TokenCipher
from app.integrations.google_calendar import GoogleAccessLost
from app.integrations.google_oauth import GoogleOAuthError, refresh_access_token
from app.worker import process_message
from tests.fakes import (
    ANTHROPIC_URL,
    FakeCalendar,
    FakeGoogleTokens,
    ScriptedAnthropic,
    call_tool,
    say,
    tool_result,
)
from tests.support import (
    GOOGLE_ACCESS_TOKEN,
    GOOGLE_TOKEN_URL,
    SEND_URL,
    TEST_TOKEN_ENCRYPTION_KEY,
    receive_text,
    send_ok,
    sent_bodies,
)

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner")]

NOW = datetime(2026, 11, 19, 10, 0, tzinfo=ZoneInfo("America/Chicago"))
REFRESH_TOKEN = "refresh-token"  # what the linked_owner fixture stores
NEW_TOKEN = "ya29.refreshed-access-token"
LINK = "/auth/google/start?token="
LOST = "Google access was lost"


@pytest.fixture
def google_tokens(graph: Any) -> FakeGoogleTokens:
    return FakeGoogleTokens(graph, REFRESH_TOKEN, NEW_TOKEN)


def _credentials(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text("SELECT * FROM google_credentials")).mappings())


def _runs(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text("SELECT * FROM agent_runs")).mappings())


def _set_expiry(db: Engine, expires_at: datetime) -> None:
    with db.begin() as conn:
        conn.execute(text("UPDATE google_credentials SET expires_at = :e"), {"e": expires_at})


def _decrypt(ciphertext: str) -> str:
    return TokenCipher(SecretStr(TEST_TOKEN_ENCRYPTION_KEY)).decrypt(ciphertext)


async def _ask(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    wamid: str = "wamid.IN1",
    body: str = "what's on tomorrow?",
) -> None:
    worker_ctx["clock"] = lambda: NOW.astimezone(UTC)
    inbound_id = await receive_text(client, db, wamid, body)
    await process_message(worker_ctx, str(inbound_id))


async def test_an_expired_token_is_refreshed_and_the_new_one_is_stored_as_ciphertext(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    google_tokens: FakeGoogleTokens,
) -> None:
    _set_expiry(db, NOW.astimezone(UTC) - timedelta(minutes=5))
    calendar.access_token = NEW_TOKEN
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("list_events", {"when": "tomorrow"}), say("Nothing on.")])

    await _ask(client, db, worker_ctx)

    assert sent_bodies(send) == ["Nothing on."]
    assert [f["refresh_token"] for f in google_tokens.forms] == [REFRESH_TOKEN]
    assert google_tokens.forms[0]["grant_type"] == "refresh_token"
    assert google_tokens.forms[0]["client_id"] == "test-client-id"
    assert google_tokens.forms[0]["client_secret"] == "test-client-secret"
    assert set(calendar.tokens_seen) == {NEW_TOKEN}  # the expired token was never sent
    [row] = _credentials(db)
    assert row["access_token_enc"] != NEW_TOKEN
    assert _decrypt(row["access_token_enc"]) == NEW_TOKEN
    assert row["expires_at"] > NOW.astimezone(UTC) + timedelta(minutes=50)
    assert _decrypt(row["refresh_token_enc"]) == REFRESH_TOKEN
    assert tool_result(model.requests[1])["count"] == 0


async def test_a_token_within_60_seconds_of_expiry_is_refreshed_one_further_out_is_not(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    google_tokens: FakeGoogleTokens,
) -> None:
    graph.post(SEND_URL).mock(side_effect=[send_ok("wamid.OUT1"), send_ok("wamid.OUT2")])
    model.echo()

    _set_expiry(db, NOW.astimezone(UTC) + timedelta(seconds=90))
    await _ask(client, db, worker_ctx, wamid="wamid.IN1")
    assert google_tokens.forms == []
    assert set(calendar.tokens_seen) == {GOOGLE_ACCESS_TOKEN}

    calendar.access_token = NEW_TOKEN
    _set_expiry(db, NOW.astimezone(UTC) + timedelta(seconds=30))
    await _ask(client, db, worker_ctx, wamid="wamid.IN2")
    assert len(google_tokens.forms) == 1
    assert calendar.tokens_seen[-1] == NEW_TOKEN


async def test_a_401_from_calendar_refreshes_once_and_retries_successfully(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    google_tokens: FakeGoogleTokens,
) -> None:
    calendar.access_token = NEW_TOKEN  # the stored token (not expired) is no longer accepted
    calendar.add_event("e1", "Dentist", NOW.replace(day=20, hour=14), NOW.replace(day=20, hour=15))
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("list_events", {"when": "tomorrow"}), say("Dentist at 2.")])

    await _ask(client, db, worker_ctx)

    assert sent_bodies(send) == ["Dentist at 2."]
    assert len(google_tokens.forms) == 1  # only the first call (the timezone read) refreshed
    # The timezone read: stale token (401), refreshed token. Today's events and the tool's read:
    # the stored new token.
    assert calendar.tokens_seen == [GOOGLE_ACCESS_TOKEN, NEW_TOKEN, NEW_TOKEN, NEW_TOKEN]
    assert [e["title"] for e in tool_result(model.requests[1])["events"]] == ["Dentist"]
    [row] = _credentials(db)
    assert _decrypt(row["access_token_enc"]) == NEW_TOKEN


async def test_a_second_401_is_an_error_and_does_not_loop(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    google_tokens: FakeGoogleTokens,
) -> None:
    calendar.access_token = "something-google-never-handed-out"
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    model.script([call_tool("list_events", {"when": "tomorrow"}), say("I could not read it.")])

    await _ask(client, db, worker_ctx)

    assert sent_bodies(send) == ["I could not read it."]
    assert "HTTP 401" in tool_result(model.requests[1])["error"]
    # Each of the three Calendar calls (the timezone read, today's events, the tool's): one
    # refresh, one retry, stop.
    assert len(google_tokens.forms) == 3
    assert len(calendar.tokens_seen) == 6
    assert len(_credentials(db)) == 1  # a 401 after a good refresh does not unlink the user


async def test_invalid_grant_deletes_the_credentials_and_replies_with_a_fresh_link(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    google_tokens: FakeGoogleTokens,
) -> None:
    _set_expiry(db, NOW.astimezone(UTC) - timedelta(minutes=5))
    google_tokens.revoke()
    send = graph.post(SEND_URL).mock(side_effect=[send_ok("wamid.OUT1"), send_ok("wamid.OUT2")])

    await _ask(client, db, worker_ctx)

    [reply] = sent_bodies(send)
    assert LOST in reply
    assert LINK in reply
    assert _credentials(db) == []
    assert model.requests == []  # the run ended before the model was asked anything
    assert calendar.tokens_seen == []
    [run] = _runs(db)  # the run is recorded even though it never reached the model
    assert run["error"] == "google_access_lost"
    assert run["iterations"] == 0

    # Back in the unlinked state: the next message gets the connect reply.
    await _ask(client, db, worker_ctx, wamid="wamid.IN2", body="hello?")
    assert "Connect Google Calendar first" in sent_bodies(send)[1]
    assert LINK in sent_bodies(send)[1]
    assert model.requests == []


async def test_a_grant_lost_inside_a_tool_still_records_the_run(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    google_tokens: FakeGoogleTokens,
) -> None:
    graph.post(SEND_URL).mock(side_effect=[send_ok("wamid.OUT1"), send_ok("wamid.OUT2")])
    model.script([call_tool("list_events", {"when": "tomorrow"})])
    answer = model._respond

    def lose_the_grant_then_answer(request: httpx.Request) -> httpx.Response:
        # The prompt's reads are done; the tool's own read gets a 401 and its refresh fails.
        calendar.access_token = "rotated-by-google"
        google_tokens.revoke()
        return answer(request)

    graph.post(ANTHROPIC_URL).mock(side_effect=lose_the_grant_then_answer)

    await _ask(client, db, worker_ctx)

    assert _credentials(db) == []
    [run] = _runs(db)
    assert run["error"] == "google_access_lost"
    assert run["iterations"] == 1


def _relink_then(db: Engine, response: httpx.Response, *, new_refresh: str | None) -> Any:
    """A token endpoint that, mid-refresh, changes the credentials row the way the user would."""

    def respond(request: httpx.Request) -> httpx.Response:
        cipher = TokenCipher(SecretStr(TEST_TOKEN_ENCRYPTION_KEY))
        with db.begin() as conn:
            if new_refresh is None:
                conn.execute(text("DELETE FROM google_credentials"))
            else:
                conn.execute(
                    text("UPDATE google_credentials SET refresh_token_enc = :r"),
                    {"r": cipher.encrypt(new_refresh)},
                )
        return response

    return respond


async def test_invalid_grant_does_not_delete_credentials_relinked_during_the_refresh(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    google_tokens: FakeGoogleTokens,
) -> None:
    _set_expiry(db, NOW.astimezone(UTC) - timedelta(minutes=5))
    graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    revoked = httpx.Response(400, json={"error": "invalid_grant"})
    graph.post(GOOGLE_TOKEN_URL).mock(
        side_effect=_relink_then(db, revoked, new_refresh="relinked-refresh-token")
    )

    await _ask(client, db, worker_ctx)

    [row] = _credentials(db)
    assert _decrypt(row["refresh_token_enc"]) == "relinked-refresh-token"


async def test_credentials_that_vanish_during_a_refresh_mean_access_lost_not_a_silent_token(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    google_tokens: FakeGoogleTokens,
) -> None:
    _set_expiry(db, NOW.astimezone(UTC) - timedelta(minutes=5))
    calendar.access_token = NEW_TOKEN
    send = graph.post(SEND_URL).mock(return_value=send_ok("wamid.OUT1"))
    granted = httpx.Response(
        200, json={"access_token": NEW_TOKEN, "expires_in": 3599, "token_type": "Bearer"}
    )
    graph.post(GOOGLE_TOKEN_URL).mock(side_effect=_relink_then(db, granted, new_refresh=None))

    await _ask(client, db, worker_ctx)

    [reply] = sent_bodies(send)
    assert LOST in reply
    assert LINK in reply
    assert calendar.tokens_seen == []  # the unstored token was never used
    assert model.requests == []


async def test_a_lost_grant_inside_a_tool_is_not_turned_into_a_tool_error() -> None:
    class Empty(BaseModel):
        pass

    async def handler(ctx: ToolContext, args: Empty) -> dict[str, Any]:
        raise GoogleAccessLost

    registry = ToolRegistry(
        [Tool("lost", "Always loses the grant.", Empty, handler, changes_state=False)]
    )

    with pytest.raises(GoogleAccessLost):
        await registry.run("lost", {}, cast(ToolContext, None))


async def test_no_token_appears_in_logs_or_error_messages(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    graph: Any,
    model: ScriptedAnthropic,
    calendar: FakeCalendar,
    google_tokens: FakeGoogleTokens,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secrets = [GOOGLE_ACCESS_TOKEN, NEW_TOKEN, REFRESH_TOKEN, "test-client-secret"]
    graph.post(SEND_URL).mock(side_effect=[send_ok("wamid.OUT1"), send_ok("wamid.OUT2")])
    calendar.access_token = "something-google-never-handed-out"
    model.script([call_tool("list_events", {"when": "tomorrow"}), say("no")])
    with caplog.at_level(logging.DEBUG):
        _set_expiry(db, NOW.astimezone(UTC) - timedelta(minutes=5))
        await _ask(client, db, worker_ctx, wamid="wamid.IN1")  # refreshes, then 401s
        google_tokens.revoke()
        await _ask(client, db, worker_ctx, wamid="wamid.IN2")  # invalid_grant
    seen = [JsonFormatter().format(r) for r in caplog.records]
    seen += [json.dumps(model.requests)]  # what the model was told, including tool errors
    assert any("google access lost" in line for line in seen)
    for secret in secrets:
        assert not [line for line in seen if secret in line]


async def test_refresh_errors_carry_a_status_or_exception_class_only() -> None:
    secret = "ya29.must-not-leak"  # noqa: S105
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(GOOGLE_TOKEN_URL)
        route.mock(return_value=httpx.Response(500, json={"error": secret}))
        async with httpx.AsyncClient() as http:
            with pytest.raises(GoogleOAuthError) as bad_status:
                await refresh_access_token(
                    http, refresh_token=secret, client_id="id", client_secret=SecretStr(secret)
                )
        route.mock(side_effect=httpx.ConnectError(secret))
        async with httpx.AsyncClient() as http:
            with pytest.raises(GoogleOAuthError) as dropped:
                await refresh_access_token(
                    http, refresh_token=secret, client_id="id", client_secret=SecretStr(secret)
                )
    assert bad_status.value.reason == "status 500"
    assert dropped.value.reason == "ConnectError"
    for error in (bad_status.value, dropped.value):
        assert secret not in str(error)
        assert secret not in repr(error)
