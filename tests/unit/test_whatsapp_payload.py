import json

import pytest

from app.integrations.whatsapp_payload import InboundMessage, normalize_phone, parse_inbound
from tests.support import load_fixture


def _payload(name: str) -> dict[str, object]:
    parsed: dict[str, object] = json.loads(load_fixture(name))
    return parsed


def test_text_message_is_parsed() -> None:
    result = parse_inbound(_payload("text_message.json"))

    assert result == [
        InboundMessage(
            wa_message_id="wamid.HBgLMTU1NTU1NTAxMDAVAgASGBQzQTdDRjg1MDQ2RDBFMUQ2QzZBMQA=",
            from_phone="15555550100",
            phone_number_id="1234567890",
            type="text",
            body="What is due this week?",
            media_id=None,
        )
    ]


def test_document_message_carries_media_id_and_caption() -> None:
    [message] = parse_inbound(_payload("document_message.json"))

    assert message.type == "document"
    assert message.media_id == "900000000000001"
    assert message.body == "CS 101 syllabus"


def test_unsupported_type_keeps_its_type_and_has_no_body() -> None:
    [message] = parse_inbound(_payload("unsupported_message.json"))

    assert message.type == "sticker"
    assert message.body is None
    assert message.media_id == "900000000000002"


def test_status_update_yields_no_messages() -> None:
    assert parse_inbound(_payload("status_update.json")) == []


def test_every_entry_change_and_message_is_returned() -> None:
    def change(phone_number_id: str, ids: list[str]) -> dict[str, object]:
        return {
            "field": "messages",
            "value": {
                "metadata": {"phone_number_id": phone_number_id},
                "messages": [
                    {"from": "1", "id": i, "type": "text", "text": {"body": "x"}} for i in ids
                ],
            },
        }

    payload = {
        "entry": [
            {"changes": [change("A", ["m1", "m2"]), change("B", ["m3"])]},
            {"changes": [change("A", ["m4"])]},
        ]
    }

    result = parse_inbound(payload)

    assert [(m.wa_message_id, m.phone_number_id) for m in result] == [
        ("m1", "A"),
        ("m2", "A"),
        ("m3", "B"),
        ("m4", "A"),
    ]


def test_malformed_payloads_yield_no_messages() -> None:
    junk: list[object] = [
        {},
        {"entry": "x"},
        {"entry": [None, 3, {"changes": [{"value": []}]}]},
        [],
        "text",
    ]
    for payload in junk:
        assert parse_inbound(payload) == []


@pytest.mark.parametrize(
    ("raw", "digits"),
    [("+1 (555) 555-0100", "15555550100"), ("15555550100", "15555550100"), ("", "")],
)
def test_normalize_phone_keeps_digits_only(raw: str, digits: str) -> None:
    assert normalize_phone(raw) == digits
