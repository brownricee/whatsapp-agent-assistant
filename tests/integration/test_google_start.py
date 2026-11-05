"""GET /auth/google/start: a valid link token redirects to Google's consent screen; anything else
is rejected before any redirect. Goes through the real HTTP app; no external calls are made."""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from app.core.link_token import sign_token, verify_token

SECRET = "test-link-signing-secret"  # matches LINK_SIGNING_SECRET in tests/conftest.py
USER = uuid.UUID("11111111-2222-3333-4444-555555555555")


async def test_valid_token_redirects_to_google_consent(client: httpx.AsyncClient) -> None:
    token = sign_token(USER, "link", SECRET)

    response = await client.get("/auth/google/start", params={"token": token})

    assert response.status_code == 307
    url = urlsplit(response.headers["location"])
    assert (url.scheme, url.netloc, url.path) == (
        "https",
        "accounts.google.com",
        "/o/oauth2/v2/auth",
    )
    query = parse_qs(url.query)
    assert query["client_id"] == ["test-client-id"]
    assert query["redirect_uri"] == ["https://example.test/auth/google/callback"]
    assert query["response_type"] == ["code"]
    assert query["access_type"] == ["offline"]
    # Consent every time, so Google always returns a refresh token (also on re-linking).
    assert query["prompt"] == ["consent"]
    assert set(query["scope"][0].split(" ")) == {
        "https://www.googleapis.com/auth/calendar.events",
        "https://www.googleapis.com/auth/calendar.readonly",
    }
    # The state ties the callback back to this user and is not the reusable link token.
    assert verify_token(query["state"][0], "oauth-state", SECRET) == USER
    assert query["state"][0] != token


@pytest.mark.parametrize(
    "make_token",
    [
        pytest.param(
            lambda: sign_token(USER, "link", SECRET, now=datetime.now(UTC) - timedelta(hours=1)),
            id="expired",
        ),
        pytest.param(lambda: sign_token(USER, "link", "wrong-secret"), id="wrong-secret"),
        pytest.param(lambda: sign_token(USER, "link", SECRET)[:-2] + "xx", id="tampered"),
        pytest.param(lambda: sign_token(USER, "oauth-state", SECRET), id="wrong-purpose"),
        pytest.param(lambda: "not-a-token", id="unsigned"),
        pytest.param(lambda: "", id="empty"),
    ],
)
async def test_bad_token_is_rejected_without_redirect(
    client: httpx.AsyncClient, make_token: Callable[[], str]
) -> None:
    token = make_token()

    response = await client.get("/auth/google/start", params={"token": token})

    assert response.status_code == 403
    assert "location" not in response.headers


async def test_missing_token_is_rejected_without_redirect(client: httpx.AsyncClient) -> None:
    response = await client.get("/auth/google/start")

    assert response.status_code == 403
    assert "location" not in response.headers
