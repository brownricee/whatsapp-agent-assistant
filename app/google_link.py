"""Linking a user's Google Calendar: what the OAuth callback stores once Google grants access."""

import uuid

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.token_cipher import TokenCipher
from app.db.models import Direction, GoogleCredential, Message, MessageStatus, User
from app.integrations.google_oauth import GoogleTokens

CONNECTED_NOTICE = "Calendar connected."


def link_prompt_key(user_id: uuid.UUID) -> str:
    """The Redis key holding the user's link-prompt window (see ``app/worker.py``)."""
    return f"link_prompt:user:{user_id}"


async def user_exists(sessions: async_sessionmaker[AsyncSession], user_id: uuid.UUID) -> bool:
    async with sessions() as session:
        found = (await session.execute(select(User.id).where(User.id == user_id))).first()
    return found is not None


async def store_link(
    sessions: async_sessionmaker[AsyncSession],
    user_id: uuid.UUID,
    tokens: GoogleTokens,
    cipher: TokenCipher,
) -> uuid.UUID:
    """Upsert the user's one ``google_credentials`` row, both tokens encrypted, and queue the
    "Calendar connected." notice; one transaction, so a link always comes with its notice.

    Returns the notice's ``messages.id``, for ``enqueue_send_notice``.
    """
    if tokens.refresh_token is None:
        raise ValueError("a new link needs a refresh token")
    values = {
        "refresh_token_enc": cipher.encrypt(tokens.refresh_token),
        "access_token_enc": cipher.encrypt(tokens.access_token),
        "expires_at": tokens.expires_at,
        "scopes": " ".join(sorted(tokens.scopes)),
    }
    async with sessions() as session, session.begin():
        await session.execute(
            insert(GoogleCredential)
            .values(user_id=user_id, **values)
            .on_conflict_do_update(index_elements=[GoogleCredential.user_id], set_=values)
        )
        notice = Message(
            user_id=user_id,
            direction=Direction.OUT,
            type="text",
            body=CONNECTED_NOTICE,
            status=MessageStatus.QUEUED,
        )
        session.add(notice)
    return notice.id
