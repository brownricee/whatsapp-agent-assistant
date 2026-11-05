"""Google's OAuth 2.0 authorization-code exchange (web server flow), over plain httpx.

Only the one call the callback needs. Neither the code nor any token Google returns ever appears
in a ``GoogleOAuthError``; errors carry an HTTP status or an exception class name only.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import httpx
from pydantic import SecretStr

GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105 - a URL, not a secret


class GoogleOAuthError(Exception):
    """The code exchange did not produce usable tokens."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"google code exchange failed: {reason}")


@dataclass(frozen=True, repr=False)
class GoogleTokens:
    """repr=False: a dataclass repr would print both tokens."""

    access_token: str
    # Google returns one only when the user (re-)consents; the start URL asks for that every time.
    refresh_token: str | None
    expires_at: datetime
    scopes: frozenset[str]


async def exchange_code(
    http: httpx.AsyncClient,
    *,
    code: str,
    client_id: str,
    client_secret: SecretStr,
    redirect_uri: str,
) -> GoogleTokens:
    try:
        response = await http.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret.get_secret_value(),
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
        response.raise_for_status()
        body = response.json()
        access_token = body["access_token"]
        refresh_token = body.get("refresh_token")
        expires_in = int(body["expires_in"])
        scopes = frozenset(str(body["scope"]).split())
    except httpx.HTTPStatusError as exc:
        raise GoogleOAuthError(f"status {exc.response.status_code}") from None
    except httpx.HTTPError as exc:
        raise GoogleOAuthError(type(exc).__name__) from None
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise GoogleOAuthError(f"unusable response ({type(exc).__name__})") from None
    if not isinstance(access_token, str) or not access_token:
        raise GoogleOAuthError("unusable response (access_token)")
    if refresh_token is not None and (not isinstance(refresh_token, str) or not refresh_token):
        raise GoogleOAuthError("unusable response (refresh_token)")
    return GoogleTokens(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_at=datetime.now(UTC) + timedelta(seconds=expires_in),
        scopes=scopes,
    )
