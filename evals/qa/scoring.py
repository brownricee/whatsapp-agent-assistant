"""Ordinal agreement between the owner (rows) and Q&A judge (columns)."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class Grade(StrEnum):
    WRONG = "wrong"
    PARTIAL = "partial"
    CORRECT = "correct"


@dataclass(frozen=True)
class Agreement:
    matrix: dict[Grade, dict[Grade, int]]
    kappa: float | None

    @property
    def accepted(self) -> bool:
        return (
            self.kappa is not None
            and self.kappa >= 0.7
            and self.matrix[Grade.WRONG][Grade.CORRECT] == 0
        )


def agreement(pairs: Iterable[tuple[str, str]]) -> Agreement:
    """Linearly weighted Cohen's kappa. Zero expected distance leaves kappa undefined."""
    matrix = {a: dict.fromkeys(Grade, 0) for a in Grade}
    rows: Counter[Grade] = Counter()
    columns: Counter[Grade] = Counter()
    for owner, judge in pairs:
        a, b = Grade(owner), Grade(judge)
        matrix[a][b] += 1
        rows[a] += 1
        columns[b] += 1

    observed = expected = 0
    for i, a in enumerate(Grade):
        for j, b in enumerate(Grade):
            distance = abs(i - j)
            observed += distance * matrix[a][b]
            expected += distance * rows[a] * columns[b]
    return Agreement(matrix, 1 - observed * rows.total() / expected if expected else None)
