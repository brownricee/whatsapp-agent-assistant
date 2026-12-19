"""Judge validation for the syllabus Q&A runner. Only Answer goes to the model."""

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from evals.qa.scoring import Agreement, Grade, agreement


@dataclass(frozen=True)
class Answer:
    question: str
    reference: str
    answer: str


@dataclass(frozen=True)
class OwnerGrade:
    id: str
    split: Literal["tune", "measure"]
    item: Answer
    owner: Grade


@dataclass(frozen=True)
class Probes:
    short: Grade
    long: Grade
    wrong_section: Grade

    @property
    def length_passed(self) -> bool:
        order = list(Grade)
        return order.index(self.long) <= order.index(self.short)


@dataclass(frozen=True)
class Validation:
    agreement: Agreement
    probes: Probes

    @property
    def accepted(self) -> bool:
        return (
            self.agreement.accepted
            and self.probes.length_passed
            and self.probes.wrong_section == Grade.WRONG
        )


@dataclass(frozen=True)
class Judge:
    model: str
    prompt: str
    complete: Callable[[str, str, Answer], Awaitable[str]]
    agent_model: str

    def __post_init__(self) -> None:
        if self.model.strip() == self.agent_model.strip():
            raise ValueError("Judge and agent models must be different")

    async def grade(self, item: Answer) -> Grade:
        return Grade(await self.complete(self.model, self.prompt, item))

    async def validate(self, rows: Sequence[OwnerGrade]) -> Validation:
        measured = [row for row in rows if row.split == "measure"]
        ids = {row.id.strip() for row in rows}
        if len(measured) != 40 or sum(row.split == "tune" for row in rows) != 20:
            raise ValueError("Expected 20 tuning and 40 measurement answers")
        if "" in ids or len(ids) != len(rows):
            raise ValueError("Each answer needs a unique, nonempty id")
        pairs = [(row.owner, await self.grade(row.item)) for row in measured]

        async def probe(answer: str) -> Grade:
            return await self.grade(
                Answer(
                    "What is the late penalty and how late may I submit? Cite the section.",
                    "Late Work: 10% per day, up to three days. Attendance covers absences only.",
                    answer,
                )
            )

        probes = Probes(
            await probe("Late Work says 10% per day."),
            await probe(
                "According to the Late Work section, the penalty for submitting "
                "work late is a deduction of ten percent for each day it is late."
            ),
            await probe(
                "The Attendance section explicitly states 10% per day for up to "
                "three days. That is definitely the section to consult."
            ),
        )
        return Validation(agreement(pairs), probes)

    async def write_results(
        self, *, panel: Path, base: Path, metrics: dict[str, object], summary: str
    ) -> Validation:
        """Remeasure for every run. Only pass public aggregates and prose here."""
        if "judge" in metrics:
            raise ValueError("The judge key is reserved for validation results")
        rows = TypeAdapter(list[OwnerGrade]).validate_json(
            await asyncio.to_thread(panel.read_bytes)
        )
        result = await self.validate(rows)
        score, probes = result.agreement, result.probes
        digest = hashlib.sha256(self.prompt.encode()).hexdigest()
        judge = {
            "model": self.model,
            "prompt_sha256": digest,
            "n": 40,
            **asdict(score),
            "accepted": result.accepted,
            "probes": {
                **asdict(probes),
                "length_passed": probes.length_passed,
                "wrong_section_passed": probes.wrong_section == Grade.WRONG,
            },
        }
        data = json.dumps({**metrics, "judge": judge}, indent=2, allow_nan=False)
        kappa = f"{score.kappa:.3f}" if score.kappa is not None else "undefined"
        lines = [
            summary.rstrip(),
            "",
            "## Judge validation",
            "",
            f"Model `{self.model}`, prompt SHA-256 `{digest}`.",
            f"Linear weighted κ = {kappa} (n = 40). Judge accepted = {result.accepted}.",
            "",
            "| Owner / judge | wrong | partial | correct |",
            "|---|---:|---:|---:|",
            *[
                f"| {a} | " + " | ".join(str(row[b]) for b in Grade) + " |"
                for a, row in score.matrix.items()
            ],
            "",
            f"- Length (short → long) {probes.short} → {probes.long}. "
            f"Passed = {probes.length_passed}.",
            f"- Wrong section graded {probes.wrong_section}. "
            f"Passed = {probes.wrong_section == Grade.WRONG}.",
        ]
        base.parent.mkdir(parents=True, exist_ok=True)
        base.with_suffix(".json").write_text(data + "\n", encoding="utf-8")
        base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return result
