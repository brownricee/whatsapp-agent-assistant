"""A linked user's Google access token, kept fresh: the ``TokenSource`` behind the Calendar client.

The stored access token is used until ``REFRESH_MARGIN`` before ``expires_at``; then (or after a
Calendar 401) it is refreshed with the refresh token and the new one is stored encrypted. When
Google answers ``invalid_grant`` the user's credentials row is deleted, which puts them back in
the unlinked state, and ``GoogleAccessLost`` is raised (only if the row still holds the refresh
token that failed; a row re-linked meanwhile is kept). A refreshed token is used only if it was
stored: if the row changed or vanished meanwhile, that is ``GoogleAccessLost`` too. Every
database step is its own short transaction, scoped by ``user_id``. Errors carry a status code or
exception class only, never a token.
"""

import uuid
from datetime import datetime, timedelta
from typing import Any, cast

import httpx
from pydantic import SecretStr
from sqlalchemy import CursorResult, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.token_cipher import TokenCipher, TokenDecryptError
from app.db.models import GoogleCredential
from app.integrations.google_calendar import CalendarError, GoogleAccessLost
from app.integrations.google_oauth import GoogleGrantRevoked, GoogleOAuthError, refresh_access_token

REFRESH_MARGIN = timedelta(seconds=60)


class StoredGoogleToken:
    def __init__(
        self,
        *,
        sessions: async_sessionmaker[AsyncSession],
        http: httpx.AsyncClient,
        cipher: TokenCipher,
        user_id: uuid.UUID,
        client_id: str,
        client_secret: SecretStr,
        now: datetime,
    ) -> None:
        self._sessions = sessions
        self._http = http
        self._cipher = cipher
        self._user_id = user_id
        self._client_id = client_id
        self._client_secret = client_secret
        self._now = now

    async def access_token(self) -> str | None:
        async with self._sessions() as session:
            row = (
                await session.execute(
                    select(GoogleCredential.access_token_enc, GoogleCredential.expires_at).where(
                        GoogleCredential.user_id == self._user_id
                    )
                )
            ).one_or_none()
        if row is None:
            return None
        encrypted, expires_at = row
        fresh_enough = expires_at is not None and self._now < expires_at - REFRESH_MARGIN
        if encrypted is not None and fresh_enough:
            try:
                return self._cipher.decrypt(encrypted)
            except TokenDecryptError:
                pass  # unreadable: a fresh one fixes it
        return await self.refresh()

    async def refresh(self) -> str:
        async with self._sessions() as session:
            encrypted = (
                await session.execute(
                    select(GoogleCredential.refresh_token_enc).where(
                        GoogleCredential.user_id == self._user_id
                    )
                )
            ).scalar_one_or_none()
        if encrypted is None:
            raise CalendarError("no credentials")
        try:
            refresh_token = self._cipher.decrypt(encrypted)
        except TokenDecryptError:
            raise CalendarError("refresh token unreadable") from None
        try:
            fresh = await refresh_access_token(
                self._http,
                refresh_token=refresh_token,
                client_id=self._client_id,
                client_secret=self._client_secret,
            )
        except GoogleGrantRevoked:
            async with self._sessions() as session, session.begin():
                # Only the row that failed: one the user re-linked meanwhile is left alone.
                await session.execute(
                    delete(GoogleCredential).where(
                        GoogleCredential.user_id == self._user_id,
                        GoogleCredential.refresh_token_enc == encrypted,
                    )
                )
            raise GoogleAccessLost from None
        except GoogleOAuthError as exc:
            raise CalendarError(f"token refresh failed ({exc.reason})") from None
        async with self._sessions() as session, session.begin():
            stored = await session.execute(
                update(GoogleCredential)
                .where(
                    GoogleCredential.user_id == self._user_id,
                    GoogleCredential.refresh_token_enc == encrypted,
                )
                .values(
                    access_token_enc=self._cipher.encrypt(fresh.access_token),
                    expires_at=self._now + timedelta(seconds=fresh.expires_in),
                )
            )
        if cast(CursorResult[Any], stored).rowcount == 0:
            # Unlinked or re-linked while refreshing: the token was not stored, so do not use it.
            raise GoogleAccessLost
        return fresh.access_token
