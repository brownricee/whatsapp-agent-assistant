"""The per-user Redis lock that serializes one user's messages in the worker.

A lock is the key ``lock:user:<user id>`` holding a random token, so only the job that took it
can renew or release it; both are owner-checked in one Lua call, since between a ``GET`` and a
``DEL`` the lock could expire and be taken by another job. The retry and renewal policy (how
often, what to log) belongs to the worker.
"""

import uuid

from arq.connections import ArqRedis

# Run the action only while KEYS[1] still holds our token (ARGV[1]); otherwise return 0.
_IF_OWNER = """
if redis.call("get", KEYS[1]) == ARGV[1] then return {action} end
return 0
"""
_RELEASE = _IF_OWNER.format(action='redis.call("del", KEYS[1])')
_RENEW = _IF_OWNER.format(action='redis.call("pexpire", KEYS[1], ARGV[2])')  # ARGV[2]: ms


class UserLock:
    def __init__(self, redis: ArqRedis, user_id: uuid.UUID, ttl_seconds: float) -> None:
        self._redis = redis
        self.key = f"lock:user:{user_id}"
        self._token = uuid.uuid4().hex
        self._ttl_ms = int(ttl_seconds * 1000)

    async def acquire(self) -> bool:
        """Take the lock if nobody holds it (``SET NX`` with the TTL); False when it is held."""
        return bool(await self._redis.set(self.key, self._token, nx=True, px=self._ttl_ms))

    async def renew(self) -> bool:
        """Reset the expiry to the full TTL; False when the lock is no longer ours."""
        renewed = await self._redis.eval(  # type: ignore[misc]
            _RENEW, 1, self.key, self._token, str(self._ttl_ms)
        )
        return bool(renewed)

    async def release(self) -> None:
        """Delete the lock, unless it expired and another job holds it now."""
        await self._redis.eval(_RELEASE, 1, self.key, self._token)  # type: ignore[misc]
