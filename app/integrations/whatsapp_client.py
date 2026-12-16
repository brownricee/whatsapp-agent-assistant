"""Thin WhatsApp Cloud API send client.

Only what the worker needs: send a free-form text message and return its WhatsApp message ID.
The access token is held as a ``SecretStr`` and only ever appears in the Authorization header.
"""

import httpx
from pydantic import SecretStr

GRAPH_API_BASE = "https://graph.facebook.com/v21.0"


class WhatsAppSendError(Exception):
    """The send did not produce a WhatsApp message ID. Never carries the text sent or the token.

    ``may_have_delivered`` is False only for a definite non-delivery: Graph answered with an HTTP
    error status (``status_code``). Anything else (a timeout or other transport error, where the
    request may have reached Meta, or a 2xx whose body has no message ID) may have been delivered,
    so the caller must not send it again. ``error_class`` names the underlying exception.
    """

    def __init__(
        self, *, may_have_delivered: bool, error_class: str, status_code: int | None
    ) -> None:
        self.may_have_delivered = may_have_delivered
        self.error_class = error_class
        self.status_code = status_code
        detail = f"status {status_code}" if status_code is not None else error_class
        super().__init__(f"send failed ({detail}); may have delivered: {may_have_delivered}")


class MediaDownloadError(Exception):
    """The media could not be fetched (never carries the token or the file)."""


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
            raise WhatsAppSendError(
                may_have_delivered=False,
                error_class=type(exc).__name__,
                status_code=exc.response.status_code,
            ) from None
        except httpx.HTTPError as exc:
            # The request may have reached Meta before the connection failed or timed out.
            raise WhatsAppSendError(
                may_have_delivered=True, error_class=type(exc).__name__, status_code=None
            ) from None
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            # A 2xx without a usable message ID: Meta accepted the request.
            raise WhatsAppSendError(
                may_have_delivered=True,
                error_class=type(exc).__name__,
                status_code=response.status_code,
            ) from None
        return str(wa_message_id)

    async def download_media(self, media_id: str, *, max_bytes: int) -> bytes | None:
        """The bytes of an inbound media file, or None when it is larger than ``max_bytes``.

        Two calls, as the Cloud API wants: the media id gives a short-lived URL, and that URL
        serves the file (both with the access token). The size is checked against what Graph
        reports first, then against the bytes received, so a huge file is not read in full.
        Raises ``MediaDownloadError`` when either call fails.
        """
        headers = {"Authorization": f"Bearer {self._access_token.get_secret_value()}"}
        try:
            lookup = await self._http.get(f"{GRAPH_API_BASE}/{media_id}", headers=headers)
            lookup.raise_for_status()
            info = lookup.json()
            size = info.get("file_size")
            if isinstance(size, int) and size > max_bytes:
                return None
            chunks: list[bytes] = []
            received = 0
            async with self._http.stream("GET", str(info["url"]), headers=headers) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    received += len(chunk)
                    if received > max_bytes:
                        return None
                    chunks.append(chunk)
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise MediaDownloadError(type(exc).__name__) from None
        return b"".join(chunks)
