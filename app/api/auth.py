import logging
import uuid
from typing import Annotated
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.core.link_token import InvalidLinkToken, sign_token, verify_token
from app.core.token_cipher import TokenCipher
from app.google_link import CONNECTED_NOTICE, link_prompt_key, store_link, user_exists
from app.integrations.google_oauth import GoogleOAuthError, exchange_code
from app.queue import enqueue_send_notice

router = APIRouter()
logger = logging.getLogger(__name__)

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_SCOPES = (
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/calendar.readonly",
)


@router.get("/auth/google/start")
async def google_start(token: Annotated[str, Query()] = "") -> RedirectResponse:
    """Validate the link token from the WhatsApp message, then send the user to Google's consent
    screen. Every rejection is a bare 403 before any redirect, revealing nothing about why."""
    settings = get_settings()
    secret = settings.link_signing_secret.get_secret_value()
    try:
        user_id = verify_token(token, "link", secret)
    except InvalidLinkToken:
        logger.warning("google link token rejected")
        raise HTTPException(status_code=403) from None
    query = urlencode(
        {
            "client_id": settings.google_client_id,
            "redirect_uri": settings.google_redirect_uri,
            "response_type": "code",
            "scope": " ".join(GOOGLE_SCOPES),
            "access_type": "offline",
            # Google returns a refresh token only on consent; ask for it on every link.
            "prompt": "consent",
            "state": sign_token(user_id, "oauth-state", secret),
        }
    )
    return RedirectResponse(f"{GOOGLE_AUTH_URL}?{query}")


@router.get("/auth/google/callback")
async def google_callback(
    request: Request,
    code: Annotated[str, Query()] = "",
    state: Annotated[str, Query()] = "",
    error: Annotated[str, Query()] = "",
) -> HTMLResponse:
    """Where Google sends the owner back after the consent screen.

    The ``state`` must be a valid ``oauth-state`` token for an existing user, or nothing happens.
    On success the tokens are stored encrypted and "Calendar connected." is queued for the worker
    to send (``send_notice``); the stored credentials also end the worker's link prompts.
    A declined or failed consent stores nothing and frees the link-prompt window, so the owner's
    next message brings a fresh link. Every outcome is a short HTML page; logs carry the user id
    and a reason, never the code or a token.
    """
    settings = get_settings()
    sessions = request.app.state.sessions
    try:
        user_id = verify_token(
            state, "oauth-state", settings.link_signing_secret.get_secret_value()
        )
    except InvalidLinkToken:
        logger.warning("google callback state rejected")
        return _page(400, "This sign-in link is not valid", RETRY)
    if not await user_exists(sessions, user_id):
        logger.warning("google callback state names no user")
        return _page(400, "This sign-in link is not valid", RETRY)

    if error or not code:
        # Google's own error codes (e.g. access_denied) are fixed strings, safe to log.
        return await _not_connected(
            request, user_id, 400, "google consent not given", CANCELLED, error[:64] or "no code"
        )
    try:
        tokens = await exchange_code(
            request.app.state.http,
            code=code,
            client_id=settings.google_client_id,
            client_secret=settings.google_client_secret,
            redirect_uri=settings.google_redirect_uri,
        )
    except GoogleOAuthError as exc:
        return await _not_connected(
            request, user_id, 502, "google code exchange failed", INCOMPLETE, exc.reason
        )
    if not set(GOOGLE_SCOPES) <= tokens.scopes:
        return await _not_connected(
            request, user_id, 400, "google consent missing scopes", MISSING_SCOPES
        )
    if tokens.refresh_token is None:
        # ``prompt=consent`` on the start URL makes Google send one every time.
        return await _not_connected(
            request, user_id, 502, "google sent no refresh token", INCOMPLETE
        )
    try:
        notice_id = await store_link(
            sessions, user_id, tokens, TokenCipher(settings.token_encryption_key)
        )
    except SQLAlchemyError as exc:
        # One transaction: neither the credentials nor the notice were stored.
        return await _not_connected(
            request, user_id, 503, "google link not stored", INCOMPLETE, type(exc).__name__
        )

    log = {"user_id": str(user_id), "message_id": str(notice_id)}
    logger.info("google calendar linked", extra=log)
    try:
        await enqueue_send_notice(request.app.state.queue, notice_id)
    except RedisError as exc:
        # The notice row is committed ``queued``; the worker's sweep enqueues it again.
        logger.warning(
            "notice enqueue failed; left for the sweep",
            extra={**log, "error": type(exc).__name__},
        )
    return _page(200, CONNECTED_NOTICE, "You can close this tab and go back to WhatsApp.")


RETRY = "Send me any message on WhatsApp and I will reply with a fresh link to try again."
NOT_CONNECTED = "Calendar not connected"
CANCELLED = f"Google sign-in was cancelled. {RETRY}"
INCOMPLETE = f"Google sign-in did not complete. {RETRY}"
MISSING_SCOPES = (
    f"Both calendar permissions are needed; please tick both on Google's screen. {RETRY}"
)


async def _not_connected(
    request: Request,
    user_id: uuid.UUID,
    status_code: int,
    event: str,
    detail: str,
    reason: str | None = None,
) -> HTMLResponse:
    """A declined or failed link: log ``event`` (user id and ``reason`` only, never a code or
    token), free the link-prompt window, and show the owner the "not connected" page."""
    extra = {"user_id": str(user_id)}
    if reason is not None:
        extra["reason"] = reason
    logger.warning(event, extra=extra)
    await _allow_new_link(request, user_id)
    return _page(status_code, NOT_CONNECTED, detail)


async def _allow_new_link(request: Request, user_id: uuid.UUID) -> None:
    """Free the link-prompt window so the owner's next message brings a fresh link.

    Best effort: if Redis is down the owner just waits for the window to pass.
    """
    try:
        await request.app.state.queue.delete(link_prompt_key(user_id))
    except RedisError as exc:
        logger.warning(
            "could not reset link prompt window",
            extra={"user_id": str(user_id), "error": type(exc).__name__},
        )


def _page(status_code: int, heading: str, detail: str) -> HTMLResponse:
    """A minimal page for the browser that followed Google's redirect. Only fixed text."""
    return HTMLResponse(
        '<!doctype html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{heading}</title></head>"
        f"<body><h1>{heading}</h1><p>{detail}</p></body></html>",
        status_code=status_code,
    )
