"""GET /auth/google/callback: Google sends the owner back here after the consent screen.

Through the real HTTP app with real Postgres and Redis; only Google's token endpoint is mocked
(respx). The notice it queues is delivered by the worker in test_google_notice.py.
"""

import logging
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import Engine, text

from app.core.link_token import sign_token
from app.core.logging import JsonFormatter
from app.core.token_cipher import TokenCipher
from tests.conftest import TEST_ENV
from tests.support import (
    GOOGLE_ACCESS_TOKEN as ACCESS_TOKEN,
)
from tests.support import (
    GOOGLE_REFRESH_TOKEN as REFRESH_TOKEN,
)
from tests.support import (
    GOOGLE_SCOPES_GRANTED as SCOPES,
)
from tests.support import (
    GOOGLE_TOKEN_URL as TOKEN_URL,
)
from tests.support import (
    google_granted as granted,
)

pytestmark = pytest.mark.services

SIGNING_SECRET = TEST_ENV["LINK_SIGNING_SECRET"]


def credentials(db: Engine) -> list[Any]:
    with db.connect() as conn:
        return list(conn.execute(text("SELECT * FROM google_credentials")).mappings())


async def test_success_stores_one_row_of_encrypted_tokens(
    client: httpx.AsyncClient, db: Engine, owner: uuid.UUID, graph: Any
) -> None:
    exchange = graph.post(TOKEN_URL).mock(return_value=granted())
    state = sign_token(owner, "oauth-state", SIGNING_SECRET)

    response = await client.get(
        "/auth/google/callback", params={"code": "auth-code", "state": state}
    )

    assert response.status_code == 200
    assert "Calendar connected" in response.text
    [row] = credentials(db)
    assert row["user_id"] == owner
    assert row["scopes"] == SCOPES
    assert row["expires_at"] is not None
    # Ciphertext at rest: neither token is stored as plaintext, and the key decrypts both.
    assert REFRESH_TOKEN not in row["refresh_token_enc"]
    assert ACCESS_TOKEN not in row["access_token_enc"]
    cipher = TokenCipher(SecretStr(TEST_ENV["TOKEN_ENCRYPTION_KEY"]))
    assert cipher.decrypt(row["refresh_token_enc"]) == REFRESH_TOKEN
    assert cipher.decrypt(row["access_token_enc"]) == ACCESS_TOKEN
    # The code was exchanged with this app's client credentials and redirect URI.
    sent = httpx.QueryParams(exchange.calls.last.request.content.decode())
    assert sent["code"] == "auth-code"
    assert sent["grant_type"] == "authorization_code"
    assert sent["client_id"] == TEST_ENV["GOOGLE_CLIENT_ID"]
    assert sent["client_secret"] == TEST_ENV["GOOGLE_CLIENT_SECRET"]
    assert sent["redirect_uri"] == TEST_ENV["GOOGLE_REDIRECT_URI"]


@pytest.mark.parametrize(
    "make_state",
    [
        pytest.param(
            lambda u: sign_token(
                u, "oauth-state", SIGNING_SECRET, now=datetime.now(UTC) - timedelta(hours=1)
            ),
            id="expired",
        ),
        pytest.param(lambda u: sign_token(u, "oauth-state", "wrong-secret"), id="wrong-secret"),
        pytest.param(
            lambda u: sign_token(u, "oauth-state", SIGNING_SECRET)[:-2] + "xx", id="tampered"
        ),
        # A link token (from the WhatsApp message) is not an OAuth state.
        pytest.param(lambda u: sign_token(u, "link", SIGNING_SECRET), id="wrong-purpose"),
        # Validly signed, but for a user that does not exist.
        pytest.param(
            lambda u: sign_token(uuid.uuid4(), "oauth-state", SIGNING_SECRET), id="unknown-user"
        ),
        pytest.param(lambda u: "", id="missing"),
    ],
)
async def test_bad_state_is_rejected_and_stores_nothing(
    client: httpx.AsyncClient,
    db: Engine,
    owner: uuid.UUID,
    graph: Any,
    make_state: Callable[[uuid.UUID], str],
) -> None:
    exchange = graph.post(TOKEN_URL).mock(return_value=granted())

    response = await client.get(
        "/auth/google/callback", params={"code": "auth-code", "state": make_state(owner)}
    )

    assert response.status_code == 400
    assert "text/html" in response.headers["content-type"]
    assert "link" in response.text.lower()  # tells the owner how to get a fresh link
    assert not exchange.called
    assert credentials(db) == []


async def test_declined_consent_shows_a_page_and_stores_nothing(
    client: httpx.AsyncClient, db: Engine, owner: uuid.UUID, graph: Any
) -> None:
    exchange = graph.post(TOKEN_URL).mock(return_value=granted())
    state = sign_token(owner, "oauth-state", SIGNING_SECRET)

    response = await client.get(
        "/auth/google/callback", params={"error": "access_denied", "state": state}
    )

    assert response.status_code == 400
    assert "not connected" in response.text.lower()
    assert "link" in response.text.lower()
    assert not exchange.called
    assert credentials(db) == []


@pytest.mark.parametrize(
    ("google_answer", "status_code"),
    [
        pytest.param(httpx.Response(400, json={"error": "invalid_grant"}), 502, id="code-rejected"),
        pytest.param(httpx.ConnectTimeout("timed out"), 502, id="unreachable"),
        pytest.param(httpx.Response(200, json={"token_type": "Bearer"}), 502, id="no-tokens"),
        # The owner unticked a calendar permission on Google's granular consent screen.
        pytest.param(
            granted(scope="https://www.googleapis.com/auth/calendar.readonly"),
            400,
            id="scope-missing",
        ),
        # Without a refresh token the link would stop working within the hour.
        pytest.param(granted(refresh_token=None), 502, id="no-refresh-token"),
    ],
)
async def test_failed_exchange_shows_a_page_and_stores_nothing(
    client: httpx.AsyncClient,
    db: Engine,
    owner: uuid.UUID,
    graph: Any,
    google_answer: httpx.Response | Exception,
    status_code: int,
) -> None:
    graph.post(TOKEN_URL).mock(side_effect=[google_answer])
    state = sign_token(owner, "oauth-state", SIGNING_SECRET)

    response = await client.get(
        "/auth/google/callback", params={"code": "auth-code", "state": state}
    )

    assert response.status_code == status_code
    assert "not connected" in response.text.lower()
    assert "link" in response.text.lower()
    assert credentials(db) == []


async def test_missing_code_shows_a_page_and_stores_nothing(
    client: httpx.AsyncClient, db: Engine, owner: uuid.UUID, graph: Any
) -> None:
    exchange = graph.post(TOKEN_URL).mock(return_value=granted())
    state = sign_token(owner, "oauth-state", SIGNING_SECRET)

    response = await client.get("/auth/google/callback", params={"state": state})

    assert response.status_code == 400
    assert not exchange.called
    assert credentials(db) == []


async def test_no_code_or_token_reaches_info_logs(
    client: httpx.AsyncClient,
    db: Engine,
    owner: uuid.UUID,
    graph: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph.post(TOKEN_URL).mock(
        side_effect=[granted(), httpx.Response(400, json={"error": "invalid_grant"})]
    )
    state = sign_token(owner, "oauth-state", SIGNING_SECRET)

    with caplog.at_level(logging.INFO):
        await client.get("/auth/google/callback", params={"code": "secret-code-1", "state": state})
        await client.get("/auth/google/callback", params={"code": "secret-code-2", "state": state})

    [row] = credentials(db)
    secrets = [
        ACCESS_TOKEN,
        REFRESH_TOKEN,
        "secret-code-1",
        "secret-code-2",
        state,
        TEST_ENV["GOOGLE_CLIENT_SECRET"],
        row["refresh_token_enc"],
        row["access_token_enc"],
    ]
    # Formatted the way production writes them: every extra field included.
    lines = [JsonFormatter().format(r) for r in caplog.records if r.levelno >= logging.INFO]
    assert any("google calendar linked" in line for line in lines)
    assert any("google code exchange failed" in line for line in lines)
    for line in lines:
        for secret in secrets:
            assert secret not in line


async def test_linking_again_replaces_the_one_row(
    client: httpx.AsyncClient, db: Engine, owner: uuid.UUID, graph: Any
) -> None:
    graph.post(TOKEN_URL).mock(
        side_effect=[granted(), granted(access_token="ya29.new", refresh_token="1//new")]
    )
    state = sign_token(owner, "oauth-state", SIGNING_SECRET)

    for code in ("first-code", "second-code"):
        response = await client.get("/auth/google/callback", params={"code": code, "state": state})
        assert response.status_code == 200

    [row] = credentials(db)
    cipher = TokenCipher(SecretStr(TEST_ENV["TOKEN_ENCRYPTION_KEY"]))
    assert cipher.decrypt(row["refresh_token_enc"]) == "1//new"
    assert cipher.decrypt(row["access_token_enc"]) == "ya29.new"


@pytest.fixture
def credentials_insert_fails(db: Engine) -> Iterator[None]:
    """Make Postgres itself refuse any write to google_credentials, for this test only."""
    with db.begin() as conn:
        conn.execute(
            text(
                "CREATE FUNCTION refuse_write() RETURNS trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'refused for test'; END $$"
            )
        )
        conn.execute(
            text(
                "CREATE TRIGGER refuse_write BEFORE INSERT OR UPDATE ON google_credentials "
                "FOR EACH ROW EXECUTE FUNCTION refuse_write()"
            )
        )
    yield
    with db.begin() as conn:
        conn.execute(text("DROP TRIGGER refuse_write ON google_credentials"))
        conn.execute(text("DROP FUNCTION refuse_write()"))


@pytest.mark.usefixtures("credentials_insert_fails")
async def test_a_database_error_while_storing_shows_a_page_and_stores_nothing(
    client: httpx.AsyncClient, db: Engine, owner: uuid.UUID, graph: Any
) -> None:
    graph.post(TOKEN_URL).mock(return_value=granted())
    state = sign_token(owner, "oauth-state", SIGNING_SECRET)

    response = await client.get(
        "/auth/google/callback", params={"code": "auth-code", "state": state}
    )

    assert response.status_code == 503
    assert "not connected" in response.text.lower()
    assert "link" in response.text.lower()
    assert credentials(db) == []
    with db.connect() as conn:  # and no "Calendar connected." was queued either
        assert conn.execute(text("SELECT count(*) FROM messages")).scalar_one() == 0
