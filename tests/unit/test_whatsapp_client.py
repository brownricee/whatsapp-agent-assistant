"""The send client tells a definite non-delivery apart from an outcome it cannot know.

Only the Graph API is mocked (respx); the client runs over a real ``httpx.AsyncClient``.
"""

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx
from pydantic import SecretStr

from app.integrations.whatsapp_client import WhatsAppClient, WhatsAppSendError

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
