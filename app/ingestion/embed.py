"""Embed a Syllabus's chunks for hybrid search, before any transaction opens (it is a slow call).

Each chunk is embedded as "<course code> — <section>: <content>" ("p. 3" for text under no
heading), so the course and the section name count toward a match. Embedding never fails
ingestion: when Voyage fails, or no ``VOYAGE_API_KEY`` is set, the chunks are stored with no
embedding and are still found by keyword search. Every run is logged (chunks, input usage,
latency, or the error), never with the text.
"""

import logging
import time
import uuid

from app.ingestion.chunk import ChunkText, section_name
from app.integrations.voyage import EmbeddingFailed, VoyageClient

logger = logging.getLogger(__name__)


def embed_text(course_code: str, chunk: ChunkText) -> str:
    return f"{course_code} — {section_name(chunk.section, chunk.page_start)}: {chunk.content}"


async def embed_chunks(
    voyage: VoyageClient | None, user_id: uuid.UUID, course_code: str, chunks: list[ChunkText]
) -> list[list[float] | None]:
    """The embedding of each chunk, in order; all None when Voyage is off or fails."""
    nothing: list[list[float] | None] = [None] * len(chunks)
    if not chunks:
        return nothing
    if voyage is None:
        logger.info(
            "syllabus embedding skipped: no VOYAGE_API_KEY", extra={"user_id": str(user_id)}
        )
        return nothing
    started = time.monotonic()
    try:
        embedded = await voyage.embed([embed_text(course_code, c) for c in chunks], "document")
    except EmbeddingFailed as exc:
        logger.error(
            "syllabus embedding failed; chunks stored for keyword search only",
            extra={
                "user_id": str(user_id),
                "model": voyage.model,
                "chunks": len(chunks),
                "error": str(exc),
                "latency_ms": int((time.monotonic() - started) * 1000),
            },
        )
        return nothing
    logger.info(
        "syllabus embedded",
        extra={
            "user_id": str(user_id),
            "model": voyage.model,
            "chunks": len(chunks),
            "input_usage": embedded.tokens,  # not "tokens": keys with "token" are redacted
            "latency_ms": int((time.monotonic() - started) * 1000),
        },
    )
    return list(embedded.vectors)
