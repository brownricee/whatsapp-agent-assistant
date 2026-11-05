import logging
from typing import Annotated
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import RedirectResponse

from app.core.config import get_settings
from app.core.link_token import InvalidLinkToken, sign_token, verify_token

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
            "state": sign_token(user_id, "oauth-state", secret),
        }
    )
    return RedirectResponse(f"{GOOGLE_AUTH_URL}?{query}")
