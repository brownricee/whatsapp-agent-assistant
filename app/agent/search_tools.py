"""Syllabus Q&A: ``search_syllabus``, hybrid search over the owner's Syllabus chunks.

Two rankings of the same chunks, fused by reciprocal rank fusion (k = 60) into the top 5:

- ``vector_search``: nearest by cosine distance to the question's Voyage embedding (HNSW index),
  down to ``MIN_SIMILARITY``. Finds a section worded differently from the question ("what if I
  submit after the due date?" finds "Late Work").
- ``keyword_search``: Postgres full-text search (``english`` configuration, ``ts_rank``). The
  sections with every word of the question; when none has them all, those with any of them, so
  "late penalty" still finds a section that says "late" but never "penalty".

The keyword query runs on a session of its own while the question is embedded, and the vector
query then runs on another, so the two queries run side by side. When the question cannot be
embedded (Voyage fails, or no ``VOYAGE_API_KEY``), the search is keyword only; a chunk stored
with no embedding is only ever found by its words. When neither side finds anything the result
says the syllabus doesn't say. Only chunks of the owner's Courses are searched (a Syllabus still
waiting for its Course is not), and only those of one Course when a course code is given (an
unknown code is a tool error). Each result carries what the agent cites: "CS 429 syllabus, Late
Work (p. 3)".

``hybrid_search`` also takes a ``mode`` the agent never sees: ``vector`` or ``keyword`` returns
the top 5 of that ranking alone, so the Q&A eval can compare the two sides with the fused
result. The agent's tool always searches ``hybrid``.
"""

import asyncio
import logging
import uuid
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import ColumnElement, Select, Text, cast, func, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.deadline_tools import courses_with_code
from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import Chunk, Course
from app.ingestion.chunk import section_name
from app.integrations.voyage import EmbeddingFailed, VoyageClient

logger = logging.getLogger(__name__)

TOP_K = 5
type SearchMode = Literal["hybrid", "vector", "keyword"]
CANDIDATES = 20  # taken from each of the vector and full-text rankings before fusing
RRF_K = 60
# The least cosine similarity (1 - cosine distance) a chunk needs to the question to be a vector
# candidate. voyage-3.5-lite rates unrelated texts around 0.1 to 0.3 alike and a passage that
# answers the question well above that; without a floor the vector side returns every chunk, so
# "the syllabus doesn't say" could never come from the search. Set low on purpose: a weak passage
# the model then judges costs less than a right one dropped. To be tuned with the evals.
MIN_SIMILARITY = 0.3
NOTHING_FOUND = (
    "Nothing in the syllabus matches. Tell the user the syllabus doesn't say; do not answer "
    "from general knowledge."
)


@dataclass(frozen=True)
class SyllabusHit:
    """One chunk found, best first."""

    chunk_id: uuid.UUID
    course_code: str
    section: str | None  # its heading; None for text under no heading
    page: int
    content: str

    @property
    def citation(self) -> str:
        """ "CS 429 syllabus, Late Work (p. 3)", or "CS 429 syllabus, p. 3" for text under no
        heading."""
        if self.section is None:
            return f"{self.course_code} syllabus, p. {self.page}"
        return f"{self.course_code} syllabus, {self.section} (p. {self.page})"


def reciprocal_rank_fusion[K: Hashable](rankings: Sequence[Sequence[K]], k: int = RRF_K) -> list[K]:
    """Every item of ``rankings`` (each best first), ordered by its fused score: the sum, over
    the rankings it is in, of ``1 / (k + rank)`` with rank counted from 1. Ties keep the order the
    items are first seen in, reading the rankings rank by rank in the order given."""
    scores: dict[K, float] = {}
    for rank in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if rank < len(ranking):
                item = ranking[rank]
                scores[item] = scores.get(item, 0.0) + 1 / (k + rank + 1)
    # sorted is stable, and the dict keeps the order each item was first seen in.
    return sorted(scores, key=lambda item: -scores[item])


def _owners_chunks(user_id: uuid.UUID, course_ids: list[uuid.UUID] | None) -> Select[Chunk, str]:
    """The owner's chunks that have a Course, with its code; only those of ``course_ids`` when
    given."""
    statement = (
        select(Chunk, Course.code)
        .join(Course, Course.id == Chunk.course_id)
        .where(Chunk.user_id == user_id, Course.user_id == user_id)
    )
    if course_ids is not None:
        statement = statement.where(Chunk.course_id.in_(course_ids))
    return statement


async def _hits(session: AsyncSession, statement: Select[Chunk, str]) -> list[SyllabusHit]:
    rows = (await session.execute(statement)).all()
    return [
        SyllabusHit(chunk.id, code, chunk.section, chunk.page_start, chunk.content)
        for chunk, code in rows
    ]


async def keyword_search(
    session: AsyncSession,
    user_id: uuid.UUID,
    query: str,
    course_ids: list[uuid.UUID] | None,
    limit: int,
) -> list[SyllabusHit]:
    """The owner's chunks that have every word of ``query``, best first by ``ts_rank``; when none
    has them all, those that have any of them. Only those of ``course_ids`` when given."""
    # plainto_tsquery stems the words and drops stop words, joined with AND ('late' & 'polici').
    every_word = func.plainto_tsquery("english", query)
    hits = await _matching(session, user_id, every_word, course_ids, limit)
    if hits:
        return hits
    # The same words joined with OR. (Cast back as is: they are stemmed already.)
    any_word = cast(func.replace(cast(every_word, Text), "&", "|"), TSQUERY)
    return await _matching(session, user_id, any_word, course_ids, limit)


async def _matching(
    session: AsyncSession,
    user_id: uuid.UUID,
    words: ColumnElement[Any],
    course_ids: list[uuid.UUID] | None,
    limit: int,
) -> list[SyllabusHit]:
    statement = (
        _owners_chunks(user_id, course_ids)
        .where(Chunk.tsv.op("@@")(words))
        .order_by(func.ts_rank(Chunk.tsv, words).desc(), Chunk.page_start, Chunk.id)
        .limit(limit)
    )
    return await _hits(session, statement)


async def vector_search(
    session: AsyncSession,
    user_id: uuid.UUID,
    query_vector: list[float],
    course_ids: list[uuid.UUID] | None,
    limit: int,
) -> list[SyllabusHit]:
    """The owner's chunks that have an embedding at least ``MIN_SIMILARITY`` alike to
    ``query_vector``, nearest first (cosine distance); only those of ``course_ids`` when given."""
    distance = Chunk.embedding.cosine_distance(query_vector)
    statement = (
        _owners_chunks(user_id, course_ids)
        .where(Chunk.embedding.is_not(None), distance <= 1 - MIN_SIMILARITY)
        .order_by(distance, Chunk.id)
        .limit(limit)
    )
    return await _hits(session, statement)


async def hybrid_search(
    sessions: async_sessionmaker[AsyncSession],
    voyage: VoyageClient | None,
    user_id: uuid.UUID,
    query: str,
    course_ids: list[uuid.UUID] | None,
    *,
    mode: SearchMode = "hybrid",
) -> list[SyllabusHit]:
    """The top ``TOP_K`` of the vector and keyword rankings (``CANDIDATES`` each), fused by RRF;
    keyword only when the question cannot be embedded. The keyword query runs on a session of its
    own while the question is embedded and then the vector query runs on another. ``mode``
    ``vector`` or ``keyword`` (evals only) is the top ``TOP_K`` of that ranking alone."""

    async def by_keyword() -> list[SyllabusHit]:
        async with sessions() as session:
            return await keyword_search(session, user_id, query, course_ids, CANDIDATES)

    async def by_meaning() -> list[SyllabusHit]:
        query_vector = await _embed_query(voyage, user_id, query)
        if query_vector is None:
            return []
        async with sessions() as session:
            return await vector_search(session, user_id, query_vector, course_ids, CANDIDATES)

    if mode == "vector":
        return (await by_meaning())[:TOP_K]
    if mode == "keyword":
        return (await by_keyword())[:TOP_K]
    keyword_hits, vector_hits = await asyncio.gather(by_keyword(), by_meaning())
    by_id = {hit.chunk_id: hit for hit in [*vector_hits, *keyword_hits]}
    fused = reciprocal_rank_fusion(
        [[hit.chunk_id for hit in vector_hits], [hit.chunk_id for hit in keyword_hits]]
    )
    return [by_id[chunk_id] for chunk_id in fused[:TOP_K]]


async def _embed_query(
    voyage: VoyageClient | None, user_id: uuid.UUID, query: str
) -> list[float] | None:
    if voyage is None:
        return None
    try:
        [vector] = (await voyage.embed([query], "query")).vectors
    except EmbeddingFailed as exc:
        logger.warning(
            "question embedding failed; keyword search only",
            extra={"user_id": str(user_id), "error": str(exc)},
        )
        return None
    return vector


class SearchSyllabusInput(BaseModel):
    query: str = Field(
        description="The words to look for, e.g. 'late work policy' or 'attendance'.",
        min_length=1,
    )
    course_code: str | None = Field(
        default=None,
        description="The course code, e.g. 'CS 429', when the user names a course. Leave out to "
        "search every course.",
    )


async def search_syllabus(ctx: ToolContext, args: SearchSyllabusInput) -> dict[str, Any]:
    course_ids = None
    if args.course_code is not None:
        course_ids = [c.id for c in await courses_with_code(ctx, args.course_code)]
    if ctx.sessions is None:
        raise ToolError("Syllabus search is unavailable right now. Tell the user to try again.")
    hits = await hybrid_search(ctx.sessions, ctx.voyage, ctx.user_id, args.query, course_ids)
    result: dict[str, Any] = {
        "results": [
            {
                "course": hit.course_code,
                "section": section_name(hit.section, hit.page),
                "page": hit.page,
                "citation": hit.citation,
                "content": hit.content,
            }
            for hit in hits
        ]
    }
    if not hits:
        result["note"] = NOTHING_FOUND
    return result


SEARCH_SYLLABUS = Tool(
    name="search_syllabus",
    description=(
        "Search the user's syllabi for a policy or other course rule (late work, attendance, "
        "make-up exams, collaboration, grading policy). Returns the best 5 passages with the "
        "course, section and page; answer only from them and cite the citation given."
    ),
    input_model=SearchSyllabusInput,
    handler=search_syllabus,
    changes_state=False,
)
