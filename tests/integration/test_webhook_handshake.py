import httpx
import pytest

VERIFY_TOKEN = "test-verify-token"  # matches WHATSAPP_VERIFY_TOKEN in tests/conftest.py


async def test_handshake_returns_challenge_as_plain_text(client: httpx.AsyncClient) -> None:
    response = await client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": VERIFY_TOKEN,
            "hub.challenge": "1158201444",
        },
    )

    assert response.status_code == 200
    assert response.text == "1158201444"
    assert response.headers["content-type"].startswith("text/plain")


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(
            {"hub.mode": "subscribe", "hub.verify_token": "wrong", "hub.challenge": "42"},
            id="wrong-token",
        ),
        pytest.param({"hub.mode": "subscribe", "hub.challenge": "42"}, id="missing-token"),
        pytest.param(
            {"hub.mode": "unsubscribe", "hub.verify_token": VERIFY_TOKEN, "hub.challenge": "42"},
            id="wrong-mode",
        ),
        pytest.param({"hub.verify_token": VERIFY_TOKEN, "hub.challenge": "42"}, id="missing-mode"),
        pytest.param(
            {"hub.mode": "subscribe", "hub.verify_token": VERIFY_TOKEN}, id="missing-challenge"
        ),
        pytest.param({}, id="no-params"),
    ],
)
async def test_handshake_is_refused_with_403(
    client: httpx.AsyncClient, params: dict[str, str]
) -> None:
    response = await client.get("/webhook", params=params)

    assert response.status_code == 403
    assert "42" not in response.text
