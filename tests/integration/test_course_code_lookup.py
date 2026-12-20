"""Which stored Course codes a code someone types finds: ``Course.code_named`` for the agent's
tools, ``Course.code_is`` for ingestion. Real Postgres, since both match with its regexes."""

import uuid

import pytest
from sqlalchemy import ColumnElement, Engine, select
from sqlalchemy.orm import Session

from app.db.models import Course
from tests.integration.test_worker_whats_due import course

pytestmark = [pytest.mark.services]

STORED = ["M340L-CS", "M340L-ENG", "CS 429", "CS-312", "EE306H", "C S 314-H"]


@pytest.fixture
def owner(db: Engine, linked_owner: uuid.UUID) -> uuid.UUID:
    for code in STORED:
        course(db, linked_owner, code)
    return linked_owner


def _found(db: Engine, owner: uuid.UUID, where: ColumnElement[bool]) -> set[str]:
    with Session(db) as session:
        return set(session.scalars(select(Course.code).where(Course.user_id == owner, where)))


@pytest.mark.parametrize(
    ("typed", "named"),
    [
        ("M 340L", {"M340L-CS", "M340L-ENG"}),  # no suffix typed: every suffixed one, to ask
        ("m340l", {"M340L-CS", "M340L-ENG"}),
        ("M340L-CS", {"M340L-CS"}),
        ("m 340l-eng", {"M340L-ENG"}),
        ("CS429", {"CS 429"}),
        ("CS 314", {"C S 314-H"}),
        ("CS", set()),  # "CS-312"'s hyphen comes before its number: not a suffix
        ("CS-312", {"CS-312"}),
        ("EE306", set()),  # a letter joined to the number is part of the code
        ("M340", set()),
    ],
)
def test_a_typed_code_finds_the_course_without_its_section_suffix(
    db: Engine, owner: uuid.UUID, typed: str, named: set[str]
) -> None:
    assert _found(db, owner, Course.code_named(typed)) == named


@pytest.mark.parametrize(
    ("detected", "same"),
    [("M340L", set()), ("M340L-CS", {"M340L-CS"}), ("cs429", {"CS 429"})],
)
def test_ingestion_matches_only_the_whole_code(
    db: Engine, owner: uuid.UUID, detected: str, same: set[str]
) -> None:
    assert _found(db, owner, Course.code_is(detected)) == same
