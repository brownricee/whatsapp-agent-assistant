"""The answers graded by hand to validate the Q&A judge (#97), and their tune / measure split.

``choose`` keeps ``TOTAL`` (60) answers, dropping any surplus at random from the droppable ones
(the older, mostly correct answers), so every newly written hard question stays in. It then
assigns ``TUNE`` (20) of them to tuning and the rest to measurement, stratified by syllabus so
each syllabus gives about a third of its answers to tuning. The seed (``SEED``) fixes both steps,
and the split is made before anyone grades, so grades cannot steer it.

``owner_rows`` turns the graded pack into ``private/datasets/qa-owner.json`` rows
(``judge.OwnerGrade``).

``python -m evals.qa.grading_pack build`` writes the blind pack (question, reference and answer,
never a judge grade) from runner detail files. ``python -m evals.qa.grading_pack owner`` writes
the owner-grades file from the pack, a ``{id: grade}`` JSON object and who graded (``--grader``).
"""

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from evals.qa.judge import OwnerGrade, Split
from evals.qa.runner import judge_reference

TOTAL = 60
TUNE = 20
SEED = 97  # #97: fixed so the pack and its split are reproducible


@dataclass(frozen=True)
class PackItem:
    id: str
    pdf: str
    question: str
    reference: str
    answer: str
    droppable: bool


def choose(
    items: Sequence[PackItem], *, seed: int = SEED, total: int = TOTAL, tune: int = TUNE
) -> list[tuple[PackItem, Split]]:
    """``total`` of ``items`` with their split, sorted by id. The input order does not matter."""
    pool = sorted(items, key=lambda item: item.id)
    if len({item.id for item in pool}) != len(pool):
        raise ValueError("Answer ids must be unique")
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not secrecy
    surplus = len(pool) - total
    droppable = [item for item in pool if item.droppable]
    if surplus < 0 or surplus > len(droppable):
        raise ValueError(f"Cannot keep {total} of {len(pool)} answers")
    dropped = {item.id for item in rng.sample(droppable, surplus)}
    kept = [item for item in pool if item.id not in dropped]

    by_pdf: dict[str, list[PackItem]] = defaultdict(list)
    for item in kept:
        by_pdf[item.pdf].append(item)
    # Largest remainder: each syllabus's share of the tuning answers, rounded so they sum to tune.
    shares = {pdf: len(group) * tune / total for pdf, group in sorted(by_pdf.items())}
    quota = {pdf: int(share) for pdf, share in shares.items()}
    order = sorted(shares, key=lambda pdf: (-(shares[pdf] - quota[pdf]), rng.random()))
    for pdf in order[: tune - sum(quota.values())]:
        quota[pdf] += 1

    chosen: list[tuple[PackItem, Split]] = []
    for pdf, group in sorted(by_pdf.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        chosen += [
            (item, "tune" if i < quota[pdf] else "measure") for i, item in enumerate(shuffled)
        ]
    return sorted(chosen, key=lambda pair: pair[0].id)


def owner_rows(
    chosen: Sequence[tuple[PackItem, Split]], grades: Mapping[str, str], *, grader: str
) -> list[dict[str, Any]]:
    """The owner-grades file's rows: every chosen answer with its split, grade and grader."""
    ids = {item.id for item, _ in chosen}
    if set(grades) != ids:
        missing, extra = sorted(ids - set(grades)), sorted(set(grades) - ids)
        raise ValueError(f"Grades must cover the pack exactly: missing {missing}, extra {extra}")
    rows = [
        {
            "id": item.id,
            "split": split,
            "item": {"question": item.question, "reference": item.reference, "answer": item.answer},
            "owner": grades[item.id],
            "grader": grader,
        }
        for item, split in chosen
    ]
    TypeAdapter(list[OwnerGrade]).validate_python(rows)  # an unknown grade fails here
    return rows


def _read_answers(
    details: Path, questions: Mapping[str, dict[str, Any]], *, droppable: bool
) -> list[PackItem]:
    items = []
    for line in details.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        question = questions[row["id"]]
        if row.get("error") or row.get("answer") is None:
            raise ValueError(f"{row['id']} has no answer to grade")
        items.append(
            PackItem(
                id=row["id"],
                pdf=question["pdf"],
                question=question["question"],
                reference=judge_reference(question),
                answer=row["answer"],
                droppable=droppable,
            )
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the blind grading pack")
    build.add_argument("--questions", type=Path, nargs="+", required=True)
    build.add_argument("--older", type=Path, required=True, help="runner details, droppable")
    build.add_argument("--newer", type=Path, required=True, help="runner details, all kept")
    build.add_argument("--out", type=Path, required=True)
    owner = commands.add_parser("owner", help="write the owner-grades file")
    owner.add_argument("--pack", type=Path, required=True)
    owner.add_argument("--grades", type=Path, required=True)
    owner.add_argument("--out", type=Path, required=True)
    owner.add_argument("--grader", required=True, help="who gave the grades, e.g. owner")
    args = parser.parse_args()

    if args.command == "build":
        questions = {
            q["id"]: q for path in args.questions for q in json.loads(path.read_text("utf-8"))
        }
        items = _read_answers(args.older, questions, droppable=True) + _read_answers(
            args.newer, questions, droppable=False
        )
        pack = [{**asdict(item), "split": split} for item, split in choose(items)]
        args.out.write_text(json.dumps(pack, indent=2, ensure_ascii=False) + "\n", "utf-8")
        return
    pack = json.loads(args.pack.read_text("utf-8"))
    chosen = [
        (PackItem(**{k: v for k, v in row.items() if k != "split"}), row["split"]) for row in pack
    ]
    rows = owner_rows(chosen, json.loads(args.grades.read_text("utf-8")), grader=args.grader)
    args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()
