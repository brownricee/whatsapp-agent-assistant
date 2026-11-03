import hmac
import json
import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from app.core.config import get_settings
from app.core.signature import verify_signature
from app.intake import accept_message
from app.integrations.whatsapp_payload import InboundMessage, parse_inbound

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


def _parse(raw: bytes) -> list[InboundMessage]:
    try:
        return parse_inbound(json.loads(raw))
    except ValueError:
        # Signed but not JSON: acknowledge so Meta does not retry it, and say so (no content).
        logger.warning("webhook body is not JSON", extra={"body_bytes": len(raw)})
        return []


def _normalize_phone(phone: str) -> str:
    return "".join(ch for ch in phone if ch.isdigit())


@router.post("/webhook")
async def receive_webhook(
    request: Request, raw: Annotated[bytes, Depends(signed_body)]
) -> dict[str, str]:
    """Inbound messages and status updates. Always 200 once the signature is valid.

    Test Mode: only the owner's messages for our own phone number ID are kept; everything else
    (other numbers, other phone number IDs, status updates) is acknowledged and dropped before
    any storage or queueing.
    """
    started = time.perf_counter()
    settings = get_settings()
    owner = _normalize_phone(settings.owner_wa_phone)
    inbound = [
        m
        for m in _parse(raw)
        if m.phone_number_id == settings.whatsapp_phone_number_id
        and _normalize_phone(m.from_phone) == owner
    ]

    if not inbound:
        logger.info(
            "webhook without owner message",
            extra={
                "wa_message_id": None,
                "user_id": None,
                "duplicate": False,
                "latency_ms": _ms_since(started),
            },
        )
    for message in inbound:
        result = await accept_message(
            message, sessions=request.app.state.sessions, queue=request.app.state.queue
        )
        logger.info(
            "webhook message",
            extra={
                "wa_message_id": result.wa_message_id,
                "user_id": str(result.user_id) if result.user_id else None,
                "duplicate": result.duplicate,
                "latency_ms": _ms_since(started),
            },
        )
    return {"status": "ok"}


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
