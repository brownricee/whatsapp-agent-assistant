"""Syllabus Q&A: ``search_syllabus``, keyword search over the owner's Syllabus chunks.

``keyword_search`` ranks chunks by Postgres full-text search (``english`` configuration,
``ts_rank``). The question's words are matched with OR, not AND, so "late policy" still finds a
section that says "late" but never "policy"; more matching words rank higher. Only chunks of the
owner's Courses are searched (a Syllabus still waiting for its Course is not), and only those of
one Course when a course code is given. Each result carries what the agent cites:
"CS 429 syllabus, Late Work (p. 3)".
"""

import uuid
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import Text, cast, func, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools import Tool, ToolContext, ToolError
from app.db.models import Chunk, Course

TOP_K = 5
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
        select(Chunk, Course.code)
        .join(Course, Course.id == Chunk.course_id)
        .where(
            Chunk.user_id == user_id,
            Course.user_id == user_id,
            Chunk.tsv.op("@@")(any_word),
        )
        .order_by(rank.desc(), Chunk.page_start, Chunk.id)
        .limit(limit)
    )
    if course_ids is not None:
        statement = statement.where(Chunk.course_id.in_(course_ids))
    rows = (await session.execute(statement)).all()
    return [
        SyllabusHit(chunk.id, code, chunk.section, chunk.page_start, chunk.content)
        for chunk, code in rows
    ]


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
    hits = await keyword_search(ctx.session, ctx.user_id, args.query, course_ids)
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
