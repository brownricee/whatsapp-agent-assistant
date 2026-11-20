"""A per-user rolling-window message limit in Redis.

Each user has a sorted set ``ratelimit:user:<id>`` of the inbound messages counted so far, scored
by Redis's own clock in milliseconds. One Lua call drops entries older than the window, then
counts: a message already in the set is allowed again without being recounted (a retried or swept
job must not use up two slots), and a new one is added only while the count is under the limit.
A refused message is not added, so a user who waits is let in again once old entries age out.
"""

import uuid

from arq.connections import ArqRedis

_SCRIPT = """
local now = redis.call("time")
local now_ms = now[1] * 1000 + math.floor(now[2] / 1000)
redis.call("zremrangebyscore", KEYS[1], "-inf", now_ms - tonumber(ARGV[3]))
if redis.call("zscore", KEYS[1], ARGV[1]) then return 1 end
if redis.call("zcard", KEYS[1]) >= tonumber(ARGV[2]) then return 0 end
redis.call("zadd", KEYS[1], now_ms, ARGV[1])
redis.call("pexpire", KEYS[1], ARGV[3])
return 1
"""


async def allow_message(
    redis: ArqRedis,
    user_id: uuid.UUID,
    message_id: uuid.UUID,
    *,
    limit: int,
    window_seconds: int,
) -> bool:
    """True when this user may run the agent for ``message_id``; counts it when it may."""
    allowed = await redis.eval(  # type: ignore[misc]
        _SCRIPT,
        1,
        f"ratelimit:user:{user_id}",
        str(message_id),
        str(limit),
        str(window_seconds * 1000),
    )
    return bool(allowed)
