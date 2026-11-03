import hmac
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from app.core.config import get_settings
from app.core.signature import verify_signature

router = APIRouter()
logger = logging.getLogger(__name__)

SIGNATURE_HEADER = "X-Hub-Signature-256"


@router.get("/webhook", response_class=PlainTextResponse)
async def verify_handshake(
    mode: Annotated[str | None, Query(alias="hub.mode")] = None,
    verify_token: Annotated[str | None, Query(alias="hub.verify_token")] = None,
    challenge: Annotated[str | None, Query(alias="hub.challenge")] = None,
) -> str:
    """Meta's webhook verification handshake.

    Every failure is a bare 403 (never 422), so the endpoint reveals nothing about what was wrong.
    """
    expected = get_settings().whatsapp_verify_token.get_secret_value()
    token_ok = verify_token is not None and hmac.compare_digest(
        verify_token.encode(), expected.encode()
    )
    if mode != "subscribe" or not token_ok or challenge is None:
        raise HTTPException(status_code=403)
    return challenge


async def signed_body(request: Request) -> bytes:
    """Raw request bytes, verified against ``X-Hub-Signature-256``. 401 and a warning otherwise.

    Reads the bytes before any JSON parsing: re-serialized JSON would not match the signature.
    """
    raw = await request.body()
    header = request.headers.get(SIGNATURE_HEADER, "")
    secret = get_settings().whatsapp_app_secret.get_secret_value()
    if not verify_signature(raw, header, secret):
        logger.warning(
            "webhook signature rejected",
            extra={"signature_present": bool(header), "body_bytes": len(raw)},
        )
        raise HTTPException(status_code=401)
    return raw


@router.post("/webhook", dependencies=[Depends(signed_body)])
async def receive_webhook() -> dict[str, str]:
    """Inbound messages and status updates. Authenticated only; processing arrives in #4."""
    return {"status": "ok"}
