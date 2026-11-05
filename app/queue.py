"""The job queue: the contract between the API (producer) and the worker (consumer, ticket #5).

Two jobs: ``process_message`` (an inbound message to answer) and ``send_notice`` (an outbound
notice to deliver, #9). Both follow the contract below; it is spelled out for the first.

Built on arq (asyncio-native, Redis-backed). The whole producer-side interface is
``enqueue_process_message``. The consumer side must register a coroutine named
``process_message`` (see ``PROCESS_MESSAGE``):

    async def process_message(ctx: dict[str, Any], message_id: str) -> None: ...

Contract:
- The single argument is the internal ``messages.id`` (UUID, as a string). Nothing else travels
  in the job: the worker reloads the message, the user and any state from Postgres.
- The job id is ``process_message:<message_id>``, so arq itself refuses a second job for the
  same message while the first is queued or its result is retained.
- Delivery is at-least-once. The worker must be idempotent via ``messages.status``.
- The message row is committed before the job is enqueued, so the worker always finds it.
- Default arq queue (``arq:queue``) on the Redis at ``REDIS_URL``.
"""

import uuid

from arq.connections import ArqRedis
from redis.asyncio import ConnectionPool

PROCESS_MESSAGE = "process_message"
SEND_NOTICE = "send_notice"


def create_queue(redis_url: str) -> ArqRedis:
    """A lazy client: no connection is opened until first use, and one gives up after 5 s.

    Close with ``aclose()``.
    """
    return ArqRedis(ConnectionPool.from_url(redis_url, socket_connect_timeout=5))


async def enqueue_process_message(queue: ArqRedis, message_id: uuid.UUID) -> None:
    await queue.enqueue_job(
        PROCESS_MESSAGE, str(message_id), _job_id=f"{PROCESS_MESSAGE}:{message_id}"
    )


async def enqueue_send_notice(queue: ArqRedis, message_id: uuid.UUID) -> None:
    """Queue delivery of an outbound notice row (status ``queued``), same contract as above:
    the argument is the ``messages.id``, the job id is ``send_notice:<message_id>``."""
    await queue.enqueue_job(SEND_NOTICE, str(message_id), _job_id=f"{SEND_NOTICE}:{message_id}")
