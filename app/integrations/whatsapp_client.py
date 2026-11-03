"""Thin WhatsApp Cloud API send client.

Only what the worker needs: send a free-form text message and return its WhatsApp message ID.
The access token is held as a ``SecretStr`` and only ever appears in the Authorization header.
"""

import httpx
from pydantic import SecretStr

GRAPH_API_BASE = "https://graph.facebook.com/v21.0"


class WhatsAppSendError(Exception):
    """The send API refused or could not be reached. The message never carries the text sent."""


class WhatsAppClient:
    def __init__(
        self, http: httpx.AsyncClient, *, phone_number_id: str, access_token: SecretStr
    ) -> None:
        self._http = http
        self._url = f"{GRAPH_API_BASE}/{phone_number_id}/messages"
        self._access_token = access_token

    async def send_text(self, to: str, body: str) -> str:
        """Send ``body`` to ``to`` (digits only). Returns the WhatsApp ID of the sent message."""
        try:
            response = await self._http.post(
                self._url,
                headers={"Authorization": f"Bearer {self._access_token.get_secret_value()}"},
                json={
                    "messaging_product": "whatsapp",
                    "to": to,
                    "type": "text",
                    "text": {"body": body},
                },
            )
            response.raise_for_status()
            wa_message_id = response.json()["messages"][0]["id"]
        except httpx.HTTPStatusError as exc:
            raise WhatsAppSendError(f"send API returned {exc.response.status_code}") from None
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise WhatsAppSendError(f"send failed: {type(exc).__name__}") from None
        return str(wa_message_id)
