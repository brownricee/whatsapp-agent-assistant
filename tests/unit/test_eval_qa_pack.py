from collections import Counter

import pytest
from pydantic import TypeAdapter, ValidationError

from evals.qa.grading_pack import PackItem, choose, owner_rows
from evals.qa.judge import OwnerGrade


def _items(pdf: str, n: int, *, droppable: bool, prefix: str) -> list[PackItem]:
    return [
        PackItem(
            id=f"{prefix}{i}",
            pdf=pdf,
            question="q",
            reference="r",
            answer="a",
            droppable=droppable,
        )
        for i in range(n)
    ]


def _pool() -> list[PackItem]:
    # 5 syllabi: 10 older answers and 3 new ones each, 65 in all.
    pool: list[PackItem] = []
    for pdf in "abcde":
        pool += _items(pdf, 10, droppable=True, prefix=f"{pdf}-old-")
        pool += _items(pdf, 3, droppable=False, prefix=f"{pdf}-new-")
    return pool


def test_choose_keeps_sixty_dropping_only_older_answers() -> None:
    chosen = choose(_pool(), seed=97)
    ids = {item.id for item, _ in chosen}
    assert len(chosen) == 60
    assert all(f"{pdf}-new-{i}" in ids for pdf in "abcde" for i in range(3))


def test_choose_splits_twenty_tune_spread_evenly_over_syllabi() -> None:
    chosen = choose(_pool(), seed=97)
    tune = Counter(item.pdf for item, split in chosen if split == "tune")
    assert sum(split == "measure" for _, split in chosen) == 40
    # 60 answers over 5 syllabi: each syllabus gives 12 +/- 1, so a third of it is 4 +/- 1.
    assert sum(tune.values()) == 20
    assert all(3 <= tune[pdf] <= 5 for pdf in "abcde")


def test_choose_is_fixed_by_its_seed() -> None:
    assert choose(_pool(), seed=97) == choose(list(reversed(_pool())), seed=97)
    assert choose(_pool(), seed=97) != choose(_pool(), seed=98)


def test_owner_rows_load_as_owner_grades() -> None:
    chosen = choose(_pool(), seed=97)
    grades = {item.id: "partial" if split == "tune" else "correct" for item, split in chosen}
    rows = owner_rows(chosen, grades, grader="owner")
    loaded = TypeAdapter(list[OwnerGrade]).validate_python(rows)
    assert loaded[0].id == chosen[0][0].id and loaded[0].grader == "owner"
    assert rows[0]["item"] == {"question": "q", "reference": "r", "answer": "a"}
    assert sum(row["split"] == "tune" and row["owner"] == "partial" for row in rows) == 20


def test_owner_rows_refuse_missing_extra_or_unknown_grades() -> None:
    chosen = choose(_pool(), seed=97)
    grades = {item.id: "correct" for item, _ in chosen}
    with pytest.raises(ValueError, match="missing"):
        owner_rows(chosen, dict(list(grades.items())[1:]), grader="owner")
    with pytest.raises(ValueError, match="extra"):
        owner_rows(chosen, {**grades, "nope": "wrong"}, grader="owner")
    with pytest.raises(ValidationError):
        owner_rows(chosen, {**grades, chosen[0][0].id: "mostly right"}, grader="owner")
