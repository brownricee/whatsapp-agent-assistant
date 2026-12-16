"""Syllabus Q&A: ``search_syllabus``, hybrid search over the owner's Syllabus chunks.

Two rankings of the same chunks, fused by reciprocal rank fusion (k = 60) into the top 5:

- ``vector_search``: nearest by cosine distance to the question's Voyage embedding (HNSW index).
  Finds a section worded differently from the question ("can I turn stuff in late?").
- ``keyword_search``: Postgres full-text search (``english`` configuration, ``ts_rank``). The
  question's words are matched with OR, not AND, so "late policy" still finds a section that says
  "late" but never "policy"; more matching words rank higher.

The question is embedded while the keyword search runs. When it cannot be embedded (Voyage fails,
or no ``VOYAGE_API_KEY``), the search is keyword only; a chunk stored with no embedding is only
ever found by its words. Only chunks of the owner's Courses are searched (a Syllabus still waiting
for its Course is not), and only those of one Course when a course code is given. Each result
carries what the agent cites: "CS 429 syllabus, Late Work (p. 3)".
"""

import asyncio
import logging
import uuid
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import Select, Text, cast, func, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import Chunk, Course
from app.integrations.voyage import EmbeddingFailed, VoyageClient

logger = logging.getLogger(__name__)

TOP_K = 5
CANDIDATES = 20  # taken from each of the vector and full-text rankings before fusing
RRF_K = 60
NOTHING_FOUND = (
    "Nothing in the syllabus matches. Tell the user the syllabus doesn't say; do not answer "
    "from general knowledge."
)


@dataclass(frozen=True)
class SyllabusHit:
    """One chunk found, best first."""

    chunk_id: uuid.UUID
    course_code: str
    section: str
    page: int
    content: str

    @property
    def citation(self) -> str:
        """ "CS 429 syllabus, Late Work (p. 3)", or "CS 429 syllabus, p. 3" for a chunk named by
        its page."""
        if self.section == f"p. {self.page}":
            return f"{self.course_code} syllabus, {self.section}"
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
    course_ids: list[uuid.UUID] | None = None,
    limit: int = TOP_K,
) -> list[SyllabusHit]:
    """The owner's chunks that share a word with ``query``, best first by ``ts_rank``; only
    those of ``course_ids`` when given."""
    # plainto_tsquery stems the words and drops stop words, joined with AND ('late' & 'polici');
    # any of them may match instead. (Cast back as is: the words are stemmed already.)
    words = cast(func.plainto_tsquery("english", query), Text)
    any_word = cast(func.replace(words, "&", "|"), TSQUERY)
    rank = func.ts_rank(Chunk.tsv, any_word)
    statement = (
        _owners_chunks(user_id, course_ids)
        .where(Chunk.tsv.op("@@")(any_word))
        .order_by(rank.desc(), Chunk.page_start, Chunk.id)
        .limit(limit)
    )
    return await _hits(session, statement)


async def vector_search(
    session: AsyncSession,
    user_id: uuid.UUID,
    query_vector: list[float],
    course_ids: list[uuid.UUID] | None = None,
    limit: int = TOP_K,
) -> list[SyllabusHit]:
    """The owner's chunks that have an embedding, nearest to ``query_vector`` first (cosine
    distance); only those of ``course_ids`` when given."""
    distance = Chunk.embedding.cosine_distance(query_vector)
    statement = (
        _owners_chunks(user_id, course_ids)
        .where(Chunk.embedding.is_not(None))
        .order_by(distance, Chunk.id)
        .limit(limit)
    )
    return await _hits(session, statement)


async def hybrid_search(
    session: AsyncSession,
    voyage: VoyageClient | None,
    user_id: uuid.UUID,
    query: str,
    course_ids: list[uuid.UUID] | None = None,
) -> list[SyllabusHit]:
    """The top ``TOP_K`` of the vector and keyword rankings (``CANDIDATES`` each), fused by RRF;
    keyword only when the question cannot be embedded."""
    keyword_hits, query_vector = await asyncio.gather(
        keyword_search(session, user_id, query, course_ids, CANDIDATES),
        _embed_query(voyage, user_id, query),
    )
    vector_hits = []
    if query_vector is not None:
        vector_hits = await vector_search(session, user_id, query_vector, course_ids, CANDIDATES)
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


async def _course_ids(ctx: ToolContext, code: str) -> list[uuid.UUID]:
    ids = list(
        (
            await ctx.session.execute(
                select(Course.id).where(Course.user_id == ctx.user_id, Course.code_is(code))
            )
        ).scalars()
    )
    if not ids:
        raise ToolError(f"The user has no course {code}. Ask which course they mean.")
    return ids


async def search_syllabus(ctx: ToolContext, args: SearchSyllabusInput) -> dict[str, Any]:
    course_ids = None
    if args.course_code is not None:
        course_ids = await _course_ids(ctx, args.course_code)
    hits = await hybrid_search(ctx.session, ctx.voyage, ctx.user_id, args.query, course_ids)
    result: dict[str, Any] = {
        "results": [
            {
                "course": hit.course_code,
                "section": hit.section,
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
)
