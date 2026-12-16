"""Parse a WhatsApp Cloud API webhook payload into flat inbound messages.

Pure: no I/O, never raises on malformed input (a signed but odd payload yields no messages).
Status updates (``value.statuses``) are not messages and are skipped.
"""

from dataclasses import dataclass
from typing import Any


def normalize_phone(phone: str) -> str:
    """Digits only: the form WhatsApp's send API expects and the one stored in ``users``."""
    return "".join(ch for ch in phone if ch.isdigit())


@dataclass(frozen=True)
class InboundMessage:
    wa_message_id: str
    from_phone: str
    phone_number_id: str
    type: str
    body: str | None  # text body, or a document's caption
    media_id: str | None
    filename: str | None = None


def _as_dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def parse_inbound(payload: Any) -> list[InboundMessage]:
    """Every message in ``entry[].changes[].value.messages[]``, in payload order."""
    if not isinstance(payload, dict):
        return []
    result: list[InboundMessage] = []
    for entry in _as_dicts(payload.get("entry")):
        for change in _as_dicts(entry.get("changes")):
            value = change.get("value")
            if not isinstance(value, dict):
                continue
            metadata = value.get("metadata")
            phone_number_id = (
                metadata.get("phone_number_id") if isinstance(metadata, dict) else None
            )
            if not isinstance(phone_number_id, str):
                continue
            for raw in _as_dicts(value.get("messages")):
                message = _parse_message(raw, phone_number_id)
                if message is not None:
                    result.append(message)
    return result


def _parse_message(raw: dict[str, Any], phone_number_id: str) -> InboundMessage | None:
    wa_message_id = raw.get("id")
    from_phone = raw.get("from")
    msg_type = raw.get("type")
    if not (
        isinstance(wa_message_id, str) and isinstance(from_phone, str) and isinstance(msg_type, str)
    ):
        return None
    content = raw.get(msg_type)
    content = content if isinstance(content, dict) else {}
    body = content.get("body") if msg_type == "text" else content.get("caption")
    media_id = content.get("id") if msg_type != "text" else None
    filename = content.get("filename") if msg_type == "document" else None
    return InboundMessage(
        wa_message_id=wa_message_id,
        from_phone=from_phone,
        phone_number_id=phone_number_id,
        type=msg_type,
        body=body if isinstance(body, str) else None,
        media_id=media_id if isinstance(media_id, str) else None,
        filename=filename if isinstance(filename, str) else None,
    )
