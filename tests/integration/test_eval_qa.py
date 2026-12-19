"""The syllabus Q&A eval runner end to end (#75), on its own eval database, with the scripted
Anthropic fake standing in for the agent, the course detection and the judge, ``FakeVoyage`` for
the embeddings, and a built PDF standing in for a private syllabus.

It checks what a run promises: the syllabus is ingested once (detected, chunked, embedded), each
question is searched in every mode and scored for a hit at 5, answered by the agent as a fresh
owner holding the syllabus and judged, and the results carry the judge's agreement with the owner
(κ null until the owner's grades exist). Without the private files the run is skipped.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from evals.qa.runner import run_qa_eval
from tests.fakes import FakeVoyage, ScriptedAnthropic, call_tool, say
from tests.pdfs import text_pdf

pytestmark = pytest.mark.services

RUN_DATE = date(2026, 12, 19)
NOW = datetime(2026, 12, 19, 16, 0, tzinfo=UTC)

# No headings in a built PDF: each page is text under no heading, so references are by page.
QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "late",
        "pdf": "cs429.pdf",
        "question": "What's the late penalty?",
        "answer": "10% per day.",
        "reference": {"section": None, "page": 2},
    },
    {
        "id": "exams",
        "pdf": "cs429.pdf",
        "question": "How much are exams worth?",
        "answer": "60% of the grade.",
        "reference": {"section": None, "page": 1},
    },
    {
        "id": "gone",
        "pdf": "not-here.pdf",
        "question": "Anything?",
        "answer": "No.",
        "reference": {"section": None, "page": 1},
    },
]

DETECT = call_tool("report_course", {"code": "CS 429", "term": "Fall 2026"})
ANSWERS = [
    # "late": the agent searches, answers right, and the judge says correct.
    call_tool("search_syllabus", {"query": "late penalty", "course_code": "CS 429"}),
    say("Late work loses 10% per day (CS 429 syllabus, p. 2)."),
    call_tool("grade", {"grade": "correct"}),
    # "exams": the agent answers without searching, wrongly.
    say("Exams are 90% of the grade."),
    call_tool("grade", {"grade": "wrong"}),
]


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    questions = tmp_path / "qa.json"
    questions.write_text(
        json.dumps([dict(q, split="dev", source="claude") for q in QUESTIONS]), encoding="utf-8"
    )
    syllabi = tmp_path / "syllabi"
    syllabi.mkdir()
    (syllabi / "cs429.pdf").write_bytes(
        text_pdf(
            [
                "CS 429 Computer Organization and Architecture, Fall 2026\n"
                "Exams are 60% of the grade and homework is 40%.",
                "Late work loses 10% per day.",
            ]
        )
    )
    return questions, syllabi


async def test_a_run_scores_hits_per_mode_judges_answers_and_records_kappa(
    eval_database_url: str, model: ScriptedAnthropic, voyage: FakeVoyage, tmp_path: Path
) -> None:
    questions, syllabi = _inputs(tmp_path)
    results, private = tmp_path / "results", tmp_path / "private"
    voyage.relate("late penalty", "late work")  # the late question is near page 2 by meaning
    model.script([DETECT, *ANSWERS])

    result = await run_qa_eval(
        database_url=eval_database_url,
        questions=questions,
        syllabi=syllabi,
        owner_grades=tmp_path / "no-owner-grades.json",
        results_dir=results,
        private_dir=private,
        run_date=RUN_DATE,
        now=NOW,
    )

    assert result is not None
    assert result.skipped == ["gone"]
    # Keyword finds both pages by their words; vector only the late question (exams shares no
    # topic with any chunk, so nothing passes the similarity floor); hybrid fuses both.
    assert {mode: (r.hits, r.questions) for mode, r in result.hits.items()} == {
        "hybrid": (2, 2),
        "vector": (1, 2),
        "keyword": (2, 2),
    }
    assert result.grades == {"late": "correct", "exams": "wrong"}
    assert result.validation is None
    # Detection once, then each answer from its own owner: no question sees another's.
    agent_requests = [r for r in model.requests if "tools" in r and len(r["tools"]) > 1]
    assert [m["content"] for m in agent_requests[0]["messages"]][:1] == ["What's the late penalty?"]
    assert [m["content"] for m in agent_requests[-1]["messages"]] == ["How much are exams worth?"]
    # The judge got the reference answer with its section, and the agent's answer.
    judged = [r for r in model.requests if [t["name"] for t in r.get("tools", [])] == ["grade"]]
    assert len(judged) == 2
    assert all(r["tool_choice"] == {"type": "auto"} for r in judged)
    assert judged[0]["model"] != agent_requests[0]["model"]
    assert "10% per day. (Syllabus section: p. 2)" in judged[0]["messages"][0]["content"]
    assert "Late work loses 10% per day" in judged[0]["messages"][0]["content"]

    summary = (results / "qa-2026-12-19.md").read_text(encoding="utf-8")
    assert "Split: dev" in summary
    assert "| vector | 50.0% (1/2) [9.5, 90.5] |" in summary
    assert "| correct | 50.0% (1/2) [9.5, 90.5] |" in summary
    assert "k = 1 run per question" in summary
    assert "κ not measured" in summary
    aggregate = json.loads((results / "qa-2026-12-19.json").read_text(encoding="utf-8"))
    assert aggregate["split"] == "dev"
    assert aggregate["hit_rate_at_5"]["keyword"]["rate"] == 1.0
    assert aggregate["answers"] == {"wrong": 1, "partial": 0, "correct": 1}
    assert aggregate["k"] == 1
    assert aggregate["answer_intervals"]["partial"] == {
        "low": 0.0,
        "high": pytest.approx(0.6576, abs=1e-4),
    }
    assert aggregate["judge"]["kappa"] is None
    assert aggregate["judge"]["measured"] is False
    detail = [
        json.loads(line)
        for line in (private / "qa-2026-12-19.jsonl").read_text("utf-8").splitlines()
    ]
    assert [d["id"] for d in detail] == ["late", "exams"]
    assert detail[0]["hits"] == {"hybrid": True, "vector": True, "keyword": True}
    assert detail[1]["answer"] == "Exams are 90% of the grade."


async def test_with_the_owners_grades_kappa_is_measured_in_the_results(
    eval_database_url: str, model: ScriptedAnthropic, voyage: FakeVoyage, tmp_path: Path
) -> None:
    questions, syllabi = _inputs(tmp_path)
    results, private = tmp_path / "results", tmp_path / "private"
    owner = tmp_path / "qa-owner.json"
    item = {"question": "q", "reference": "r", "answer": "a"}
    rows = [
        {"id": f"t{n}", "split": "tune", "item": item, "owner": "correct"} for n in range(20)
    ] + [
        {"id": f"m{n}", "split": "measure", "item": item, "owner": "wrong" if n < 20 else "correct"}
        for n in range(40)
    ]
    owner.write_text(json.dumps(rows), encoding="utf-8")
    # The judge agrees on all 40 measured answers, then the three bias probes pass.
    agreeing = [call_tool("grade", {"grade": "wrong" if n < 20 else "correct"}) for n in range(40)]
    probes = [call_tool("grade", {"grade": g}) for g in ("correct", "correct", "wrong")]
    model.script([DETECT, *ANSWERS, *agreeing, *probes])

    result = await run_qa_eval(
        database_url=eval_database_url,
        questions=questions,
        syllabi=syllabi,
        owner_grades=owner,
        results_dir=results,
        private_dir=private,
        run_date=RUN_DATE,
        now=NOW,
    )

    assert result is not None and result.validation is not None
    assert result.validation.accepted
    aggregate = json.loads((results / "qa-2026-12-19.json").read_text(encoding="utf-8"))
    assert aggregate["judge"]["kappa"] == 1.0
    assert aggregate["judge"]["measured"] is True
    assert aggregate["hit_rate_at_5"]["hybrid"]["hits"] == 2
    summary = (results / "qa-2026-12-19.md").read_text(encoding="utf-8")
    assert "Linear weighted κ = 1.000 (n = 40)" in summary
    assert "| hybrid | 100.0% (2/2) [34.2, 100.0] |" in summary


@pytest.mark.parametrize("missing", ["questions", "pdfs"])
async def test_without_the_private_files_the_run_is_skipped(missing: str, tmp_path: Path) -> None:
    questions, syllabi = _inputs(tmp_path)
    if missing == "questions":
        questions.unlink()
    else:
        (syllabi / "cs429.pdf").unlink()
    results = tmp_path / "results"

    result = await run_qa_eval(
        database_url="postgresql+psycopg://course:course@nowhere.invalid:5432/course_eval",
        questions=questions,
        syllabi=syllabi,
        results_dir=results,
        private_dir=tmp_path / "private",
        run_date=RUN_DATE,
        now=NOW,
    )

    assert result is None
    assert not results.exists()
