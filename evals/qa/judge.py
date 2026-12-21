"""The syllabus Q&A judge and its validation. Only Answer goes to the model.

``RUBRIC`` is the judge's system prompt and ``anthropic_complete`` the call that grades one
answer with it (a forced ``grade`` tool call, so the grade is always one of the three). Every
Q&A results file carries the judge block: measured against the owner's grades
(``write_results``) or, until they exist, recorded as not measured (``write_unmeasured``).
"""

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import anthropic
from anthropic.types import ToolParam
from pydantic import TypeAdapter

from evals.qa.scoring import Agreement, Grade, agreement

RUBRIC = """\
You grade a course assistant's answer to a student's question about their syllabus. You are \
given the question, a reference answer (correct, with the syllabus section it comes from) and \
the answer to grade. Grade the answer's content against the reference:

- correct: it gives everything the reference says that the question asks for, and nothing in \
it contradicts the reference.
- partial: what it says is right but it leaves out part of what the question asks for, or it \
is right only with a hedge the reference does not need.
- wrong: it contradicts the reference, answers a different question, says the syllabus does \
not say when the reference shows it does, or cites a section for its claim when the reference \
shows that section says something else.

Judge content only. Length, tone, confidence and formatting earn nothing: a longer answer with \
the same content gets the same grade. Extra detail that does not contradict the reference is \
fine. The same facts in equivalent terms count as given: for example, a grade's lower cutoff \
together with the next grade's cutoff gives its range. Citing a different section from the \
reference's is not wrong by itself, since a syllabus can state a rule in more than one place; \
it is wrong only when the reference shows the cited section does not say it. Call the grade \
tool once.
"""

GRADE_TOOL: ToolParam = {
    "name": "grade",
    "description": "Record the grade for the answer.",
    "input_schema": {
        "type": "object",
        "properties": {"grade": {"type": "string", "enum": [str(g) for g in Grade]}},
        "required": ["grade"],
    },
}

GRADE_ATTEMPTS = 2
# Room for the judge to think before it calls the tool: Opus 5.5 thinks by default, and on a
# harder answer 200 tokens ran out mid-thought (stop_reason max_tokens, no tool call).
JUDGE_MAX_TOKENS = 4000
GRADES = {str(g) for g in Grade}

type Complete = Callable[[str, str, "Answer"], Awaitable[str]]


def anthropic_complete(client: anthropic.AsyncAnthropic) -> Complete:
    """A ``Judge.complete`` that grades through ``client``: the rubric as the system prompt, the
    question, reference and answer as the message, and the ``grade`` tool. The tool choice is
    "auto" with a line asking for the call, as in ingestion: the 5.x models reject a forced tool
    with a 400. A reply without a valid grade is asked once more, then fails the run."""

    async def complete(model: str, prompt: str, item: "Answer") -> str:
        replies: list[str] = []
        for _ in range(GRADE_ATTEMPTS):
            response = await client.messages.create(
                model=model,
                max_tokens=JUDGE_MAX_TOKENS,
                system=f"{prompt}\n\nAnswer by calling the grade tool exactly once.",
                tools=[GRADE_TOOL],
                tool_choice={"type": "auto"},
                messages=[
                    {
                        "role": "user",
                        "content": f"Question: {item.question}\n\n"
                        f"Reference answer: {item.reference}\n\n"
                        f"Answer to grade: {item.answer}",
                    }
                ],
            )
            for block in response.content:
                if block.type == "tool_use" and block.name == "grade":
                    grade = block.input.get("grade") if isinstance(block.input, dict) else None
                    if grade in GRADES:
                        return str(grade)
            replies.append(
                f"stop_reason={response.stop_reason} content="
                + repr([b.model_dump() for b in response.content])[:600]
            )
        raise ValueError(
            "The judge did not call the grade tool with a valid grade; question "
            f"{item.question!r}: " + " | ".join(replies)
        )

    return complete


@dataclass(frozen=True)
class Answer:
    question: str
    reference: str
    answer: str


type Split = Literal["tune", "measure"]


@dataclass(frozen=True)
class OwnerGrade:
    """One hand-graded answer. ``owner`` is the reference grade; ``grader`` says who gave it
    (the owner unless the row says otherwise), and every results file names it."""

    id: str
    split: Split
    item: Answer
    owner: Grade
    grader: str = "owner"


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
    complete: Complete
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

    @property
    def prompt_sha256(self) -> str:
        return hashlib.sha256(self.prompt.encode()).hexdigest()

    def _write(
        self, base: Path, metrics: dict[str, object], judge: dict[str, object], lines: list[str]
    ) -> None:
        """``<base>.json`` (the metrics with the judge block) and ``<base>.md`` (the summary
        lines under a judge validation heading)."""
        data = json.dumps(
            {
                **metrics,
                "judge": {"model": self.model, "prompt_sha256": self.prompt_sha256, **judge},
            },
            indent=2,
            allow_nan=False,
        )
        heading = [
            "",
            "## Judge validation",
            "",
            f"Model `{self.model}`, prompt SHA-256 `{self.prompt_sha256}`.",
        ]
        base.parent.mkdir(parents=True, exist_ok=True)
        base.with_suffix(".json").write_text(data + "\n", encoding="utf-8")
        base.with_suffix(".md").write_text(
            "\n".join([lines[0], *heading, *lines[1:]]) + "\n", encoding="utf-8"
        )

    def write_unmeasured(
        self, *, base: Path, metrics: dict[str, object], summary: str, reason: str
    ) -> None:
        """Write the results with the judge block saying agreement was not measured (κ null),
        and why. Its grades are then not to be used for decisions."""
        if "judge" in metrics:
            raise ValueError("The judge key is reserved for validation results")
        judge: dict[str, object] = {"kappa": None, "accepted": False, "measured": False}
        judge["reason"] = reason
        lines = [
            summary.rstrip(),
            f"κ not measured: {reason}. Judge accepted = False; do not use the judged grades for "
            "decisions.",
        ]
        self._write(base, metrics, judge, lines)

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
        graders = sorted({row.grader for row in rows if row.split == "measure"})
        judge = {
            "measured": True,
            "n": 40,
            "graders": graders,
            **asdict(score),
            "accepted": result.accepted,
            "probes": {
                **asdict(probes),
                "length_passed": probes.length_passed,
                "wrong_section_passed": probes.wrong_section == Grade.WRONG,
            },
        }
        kappa = f"{score.kappa:.3f}" if score.kappa is not None else "undefined"
        lines = [
            summary.rstrip(),
            f"Linear weighted κ = {kappa} (n = 40). Judge accepted = {result.accepted}. Measured "
            f"afresh on 40 answers graded by {', '.join(graders)}, not on this run's.",
            "",
            "| Reference / judge | wrong | partial | correct |",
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
        self._write(base, metrics, judge, lines)
        return result
