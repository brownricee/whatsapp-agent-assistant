"""The send client tells a definite non-delivery apart from an outcome it cannot know.

Only the Graph API is mocked (respx); the client runs over a real ``httpx.AsyncClient``.
"""

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx
from pydantic import SecretStr

from app.integrations.whatsapp_client import (
    MediaDownloadError,
    WhatsAppClient,
    WhatsAppSendError,
)

SEND_URL = "https://graph.facebook.com/v21.0/1234567890/messages"
TOKEN = "test-access-token"
BODY = "a private message body"


@pytest.fixture
async def whatsapp() -> AsyncIterator[WhatsAppClient]:
    async with httpx.AsyncClient() as http:
        yield WhatsAppClient(http, phone_number_id="1234567890", access_token=SecretStr(TOKEN))


@pytest.fixture
def graph() -> Any:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


async def test_a_successful_send_returns_the_whatsapp_message_id(
    whatsapp: WhatsAppClient, graph: Any
) -> None:
    graph.post(SEND_URL).mock(
        return_value=httpx.Response(200, json={"messages": [{"id": "wamid.OUT1"}]})
    )

    assert await whatsapp.send_text("15555550100", BODY) == "wamid.OUT1"


@pytest.mark.parametrize("status", [400, 401, 500, 503])
async def test_an_error_status_from_graph_is_a_definite_non_delivery(
    whatsapp: WhatsAppClient, graph: Any, status: int
) -> None:
    graph.post(SEND_URL).mock(return_value=httpx.Response(status, json={"error": {"code": 1}}))

    with pytest.raises(WhatsAppSendError) as error:
        await whatsapp.send_text("15555550100", BODY)

    assert error.value.may_have_delivered is False
    assert error.value.status_code == status


@pytest.mark.parametrize(
    "outcome",
    [
        httpx.ReadTimeout("timed out"),
        httpx.RemoteProtocolError("server disconnected"),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, json={"messages": []}),
        httpx.Response(200, json=["not", "an", "object"]),
        httpx.Response(200, content=b"not json"),
    ],
    ids=["timeout", "disconnect", "no-messages-key", "empty-messages", "list-body", "not-json"],
)
async def test_an_ambiguous_outcome_may_have_been_delivered(
    whatsapp: WhatsAppClient, graph: Any, outcome: Any
) -> None:
    route = graph.post(SEND_URL)
    if isinstance(outcome, httpx.Response):
        route.mock(return_value=outcome)
    else:
        route.mock(side_effect=outcome)

    with pytest.raises(WhatsAppSendError) as error:
        await whatsapp.send_text("15555550100", BODY)

    assert error.value.may_have_delivered is True
    assert error.value.status_code is None or 200 <= error.value.status_code < 300
    assert error.value.error_class


async def test_the_error_never_carries_the_body_or_the_token(
    whatsapp: WhatsAppClient, graph: Any
) -> None:
    graph.post(SEND_URL).mock(side_effect=httpx.ReadTimeout(f"{BODY} {TOKEN}"))

    with pytest.raises(WhatsAppSendError) as error:
        await whatsapp.send_text("15555550100", BODY)

    shown = f"{error.value} {error.value!r} {vars(error.value)}"
    assert BODY not in shown
    assert TOKEN not in shown
    assert error.value.__cause__ is None


MEDIA_ID = "900000000000001"
MEDIA_LOOKUP_URL = f"https://graph.facebook.com/v21.0/{MEDIA_ID}"
MEDIA_URL = "https://lookaside.fbsbx.com/whatsapp_business/attachments/?mid=900000000000001"


def media_lookup(**fields: Any) -> httpx.Response:
    return httpx.Response(200, json={"url": MEDIA_URL, "file_size": 5, **fields})


async def test_media_is_downloaded_in_two_calls_each_with_the_token(
    whatsapp: WhatsAppClient, graph: Any
) -> None:
    lookup = graph.get(MEDIA_LOOKUP_URL).mock(return_value=media_lookup())
    download = graph.get(MEDIA_URL).mock(return_value=httpx.Response(200, content=b"%PDF-"))

    assert await whatsapp.download_media(MEDIA_ID, max_bytes=100) == b"%PDF-"

    for route in (lookup, download):
        assert route.calls.last.request.headers["Authorization"] == f"Bearer {TOKEN}"


async def test_media_larger_than_the_cap_is_not_downloaded(
    whatsapp: WhatsAppClient, graph: Any
) -> None:
    graph.get(MEDIA_LOOKUP_URL).mock(return_value=media_lookup(file_size=101))
    download = graph.get(MEDIA_URL).mock(return_value=httpx.Response(200, content=b"x"))

    assert await whatsapp.download_media(MEDIA_ID, max_bytes=100) is None
    assert not download.called


async def test_media_that_turns_out_larger_than_the_cap_is_dropped_whatever_graph_said(
    whatsapp: WhatsAppClient, graph: Any
) -> None:
    graph.get(MEDIA_LOOKUP_URL).mock(return_value=media_lookup(file_size=5))
    graph.get(MEDIA_URL).mock(return_value=httpx.Response(200, content=b"x" * 101))

    assert await whatsapp.download_media(MEDIA_ID, max_bytes=100) is None


@pytest.mark.parametrize("status", [401, 404, 500])
async def test_a_failed_media_call_raises_without_the_token(
    whatsapp: WhatsAppClient, graph: Any, status: int
) -> None:
    graph.get(MEDIA_LOOKUP_URL).mock(return_value=httpx.Response(status))

    with pytest.raises(MediaDownloadError) as error:
        await whatsapp.download_media(MEDIA_ID, max_bytes=100)

    assert TOKEN not in str(error.value)
