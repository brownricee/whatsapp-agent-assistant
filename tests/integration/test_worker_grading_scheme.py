"""The grading scheme from a Syllabus, and reading or fixing it by text (#56).

The worker seam, as in ``test_worker_syllabus_deadlines.py``: a document message goes in, the
real ``process_message`` job runs against real Postgres and Redis, and only outside HTTP is mocked
(the Graph routes and the scripted model, which plays the forced detection and extraction calls
and the agent's turns). What is checked is the reply, the tool results the model is given and the
stored scheme.
"""

import uuid
from itertools import count
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine, text

from app.worker import process_message
from tests.fakes import FakeWhatsAppMedia, ScriptedAnthropic, call_tool, say, tool_result
from tests.integration.test_worker_course_match import answer, waiting_document
from tests.integration.test_worker_syllabus_deadlines import HW1
from tests.integration.test_worker_syllabus_intake import detect, send_pdf
from tests.integration.test_worker_whats_due import course
from tests.pdfs import syllabus_bytes
from tests.support import SEND_URL, receive_text, send_ok, sent_bodies

pytestmark = [pytest.mark.services, pytest.mark.usefixtures("linked_owner", "calendar")]

messages = count(1)

COMPONENTS = [
    {"name": "Exams", "weight": 0.4},
    {"name": "Final", "weight": 0.3},
    {"name": "Homework", "weight": 0.3},
]
BEST_10_HOMEWORKS = {"kind": "keep_best", "component": "Homework", "n": 10}
FINAL_REPLACES_EXAM = {
    "kind": "replace_lowest",
    "source": "Final",
    "targets": ["Exams"],
    "only_if_higher": True,
}
ATTENDANCE = {"kind": "uncomputed", "source_text": "Attendance can raise a borderline grade."}
SCALE = [
    {"letter": "A", "min_percent": 93},
    {"letter": "A-", "min_percent": 90},
    {"letter": "B+", "min_percent": 87},
]


def extract_with_scheme(
    components: list[dict[str, Any]],
    rules: list[dict[str, Any]] | None = None,
    scale: list[dict[str, Any]] | None = None,
) -> tuple[int, dict[str, Any]]:
    """The model's forced extraction call: Homework 1 and this grading scheme."""
    return call_tool(
        "report_syllabus",
        {
            "deadlines": [HW1],
            "grading_components": components,
            "grading_rules": rules or [],
            "grading_scale": scale or [],
        },
    )


@pytest.fixture(autouse=True)
def send(graph: Any) -> Any:
    replies = (send_ok(f"wamid.OUT{n}") for n in count(1))
    return graph.post(SEND_URL).mock(side_effect=lambda request: next(replies))


def stored_scheme(db: Engine) -> dict[str, list[Any]]:
    with db.connect() as conn:
        return {
            "components": [
                (r.name, r.weight)
                for r in conn.execute(
                    text("SELECT name, weight FROM grading_components ORDER BY position")
                )
            ],
            "rules": [
                ({"kind": r.kind, **r.params}, r.source_text)
                for r in conn.execute(
                    text("SELECT kind, params, source_text FROM grading_rules ORDER BY position")
                )
            ],
            "scale": [
                (r.letter, r.min_percent)
                for r in conn.execute(
                    text("SELECT letter, min_percent FROM grading_scale ORDER BY min_percent DESC")
                )
            ],
        }


async def test_a_syllabus_stores_its_grading_scheme_and_reads_it_back_in_plain_english(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    model.script(
        [
            detect(),
            extract_with_scheme(
                COMPONENTS, [BEST_10_HOMEWORKS, FINAL_REPLACES_EXAM, ATTENDANCE], SCALE
            ),
        ]
    )

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    assert sent_bodies(send) == [
        "Got the CS 429 (Fall 2026) syllabus. Found 1 deadline for CS 429.\n"
        "Grading: Exams 40%, Final 30%, Homework 30%.\n"
        "Rules: only the best 10 Homework grades count; Final replaces the lowest Exams grade "
        "if higher.\n"
        'A rule I can\'t compute: "Attendance can raise a borderline grade."\n'
        "Scale: A 93%, A- 90%, B+ 87%.\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    ]
    assert stored_scheme(db) == {
        "components": [("Exams", 0.4), ("Final", 0.3), ("Homework", 0.3)],
        "rules": [
            (BEST_10_HOMEWORKS, None),
            (FINAL_REPLACES_EXAM, None),
            ({"kind": "uncomputed"}, "Attendance can raise a borderline grade."),
        ],
        "scale": [("A", 93.0), ("A-", 90.0), ("B+", 87.0)],
    }


async def test_weights_that_do_not_add_up_to_100_are_stored_and_flagged(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    short = [{"name": "Exams", "weight": 0.5}, {"name": "Homework", "weight": 0.4}]
    model.script([detect(), extract_with_scheme(short)])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    assert sent_bodies(send) == [
        "Got the CS 429 (Fall 2026) syllabus. Found 1 deadline for CS 429.\n"
        "Grading: Exams 50%, Homework 40%.\n"
        "The weights add up to 90%, not 100%. Please check them.\n"
        "\n"
        "Add 1 deadline to your calendar? Reply yes or no."
    ]
    assert stored_scheme(db) == {
        "components": [("Exams", 0.5), ("Homework", 0.4)],
        "rules": [],
        "scale": [],
    }


async def test_a_later_syllabus_with_different_weights_leaves_the_scheme_and_says_so(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    model.script([detect(), extract_with_scheme(COMPONENTS, [BEST_10_HOMEWORKS], SCALE), detect()])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )
    before = stored_scheme(db)
    document_id, course_id = waiting_document(db)
    lab_handout = [{"name": "Labs", "weight": 0.6}, {"name": "Final", "weight": 0.4}]
    model.script(
        [
            call_tool(
                "assign_syllabus_course", {"document_id": document_id, "course_id": course_id}
            ),
            extract_with_scheme(lab_handout, [ATTENDANCE]),
            say("Done."),
        ]
    )

    await answer(client, db, worker_ctx, "same course")

    result = tool_result(model.requests[-1])
    assert result["outcome"] == (
        "Got the CS 429 (Fall 2026) syllabus. Found 1 deadline for CS 429: 0 new, 1 already "
        "known.\n"
        "Ignored a different grading scheme in this file."
    )
    assert stored_scheme(db) == before
    assert before["components"] == [("Exams", 0.4), ("Final", 0.3), ("Homework", 0.3)]


async def ask(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    body: str,
    tool: str,
    tool_input: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """The owner texts ``body`` and the model calls ``tool`` with ``tool_input``; its result,
    and whether it was an error."""
    model.script([call_tool(tool, tool_input), say("Done.")])
    before = len(model.requests)
    inbound_id = await receive_text(client, db, f"wamid.IN{next(messages)}", body)
    await process_message(worker_ctx, str(inbound_id))
    request = model.requests[before + 1]
    block = request["messages"][-1]["content"][0]
    return tool_result(request), bool(block.get("is_error"))


async def test_how_is_a_course_graded_lists_its_components_rules_and_scale(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    model.script(
        [
            detect(),
            extract_with_scheme(
                COMPONENTS, [BEST_10_HOMEWORKS, FINAL_REPLACES_EXAM, ATTENDANCE], SCALE
            ),
        ]
    )
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    result, is_error = await ask(
        client,
        db,
        worker_ctx,
        model,
        "How is CS 429 graded?",
        "get_grading_scheme",
        {"course_code": "cs429"},
    )

    assert not is_error
    assert result == {
        "course": "CS 429 (Fall 2026)",
        "components": [
            {"name": "Exams", "weight": "40%"},
            {"name": "Final", "weight": "30%"},
            {"name": "Homework", "weight": "30%"},
        ],
        "weights_add_up": True,
        "rules": [
            {"kind": "keep_best", "rule": "only the best 10 Homework grades count"},
            {"kind": "replace_lowest", "rule": "Final replaces the lowest Exams grade if higher"},
            {"kind": "uncomputed", "rule": '"Attendance can raise a borderline grade."'},
        ],
        "scale": [
            {"letter": "A", "min_percent": "93%"},
            {"letter": "A-", "min_percent": "90%"},
            {"letter": "B+", "min_percent": "87%"},
        ],
    }


async def test_a_course_with_no_scheme_says_so(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    course(db, linked_owner, "CS 429")

    result, is_error = await ask(
        client, db, worker_ctx, model, "How is CS 429 graded?", "get_grading_scheme",
        {"course_code": "CS 429"},
    )  # fmt: skip

    assert not is_error
    assert result["components"] == result["rules"] == result["scale"] == []
    assert result["message"] == (
        "No grading scheme is stored for CS 429 (Fall 2026). Its syllabus did not state one; "
        "the user can give it (set_grading_scheme, set_grading_scale)."
    )


async def _cs429_with_scheme(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    """CS 429 with the grading scheme its syllabus states: Exams, Final and Homework, best 10
    homeworks, and A, A- and B+."""
    model.script([detect(), extract_with_scheme(COMPONENTS, [BEST_10_HOMEWORKS], SCALE)])
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))


async def test_set_grading_scheme_replaces_the_components_and_rules(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    await _cs429_with_scheme(client, db, worker_ctx, media, model)

    result, is_error = await ask(
        client,
        db,
        worker_ctx,
        model,
        "CS 429 is actually midterm 50%, final 50%, and the final replaces the midterm always",
        "set_grading_scheme",
        {
            "course_code": "CS 429",
            "components": [{"name": "Midterm", "weight": 0.5}, {"name": "Final", "weight": 0.5}],
            "rules": [
                {
                    "kind": "replace_lowest",
                    "source": "final",
                    "targets": ["midterm"],
                    "only_if_higher": False,
                }
            ],
        },
    )

    assert not is_error
    assert result["updated"] is True
    assert result["rules"] == [
        {"kind": "replace_lowest", "rule": "Final always replaces the lowest Midterm grade"}
    ]
    assert stored_scheme(db) == {
        "components": [("Midterm", 0.5), ("Final", 0.5)],
        "rules": [
            (
                {
                    "kind": "replace_lowest",
                    "source": "Final",
                    "targets": ["Midterm"],
                    "only_if_higher": False,
                },
                None,
            )
        ],
        "scale": [("A", 93.0), ("A-", 90.0), ("B+", 87.0)],  # untouched
    }


async def test_set_grading_scheme_without_rules_keeps_the_stored_ones(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    await _cs429_with_scheme(client, db, worker_ctx, media, model)
    fixed = [
        {"name": "Exams", "weight": 0.5},
        {"name": "Final", "weight": 0.25},
        {"name": "Homework", "weight": 0.25},
    ]

    result, is_error = await ask(
        client, db, worker_ctx, model, "CS 429 exams are 50%, final and homework 25% each",
        "set_grading_scheme", {"course_code": "CS 429", "components": fixed},
    )  # fmt: skip

    assert not is_error
    scheme = stored_scheme(db)
    assert scheme["components"] == [("Exams", 0.5), ("Final", 0.25), ("Homework", 0.25)]
    assert scheme["rules"] == [(BEST_10_HOMEWORKS, None)]


async def test_set_grading_scale_replaces_the_scale(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    await _cs429_with_scheme(client, db, worker_ctx, media, model)

    result, is_error = await ask(
        client, db, worker_ctx, model, "CS 429: A is 90, B is 80, C is 70",
        "set_grading_scale",
        {
            "course_code": "CS 429",
            "letters": [
                {"letter": "A", "min_percent": 90},
                {"letter": "B", "min_percent": 80},
                {"letter": "C", "min_percent": 70},
            ],
        },
    )  # fmt: skip

    assert not is_error
    assert result["scale"] == [
        {"letter": "A", "min_percent": "90%"},
        {"letter": "B", "min_percent": "80%"},
        {"letter": "C", "min_percent": "70%"},
    ]
    assert stored_scheme(db)["scale"] == [("A", 90.0), ("B", 80.0), ("C", 70.0)]


@pytest.mark.parametrize(
    ("tool", "tool_input"),
    [
        pytest.param(
            "set_grading_scheme",
            {"components": [{"name": "Exams", "weight": -0.2}, {"name": "Final", "weight": 1}]},
            id="negative weight",
        ),
        pytest.param(
            "set_grading_scheme",
            {
                "components": COMPONENTS,
                "rules": [{"kind": "curve", "source_text": "Grades may be curved."}],
            },
            id="unknown rule kind",
        ),
        pytest.param(
            "set_grading_scheme",
            {
                "components": COMPONENTS,
                "rules": [{"kind": "drop_lowest", "component": "Labs", "n": 1}],
            },
            id="rule names a component the scheme lacks",
        ),
        pytest.param(
            "set_grading_scheme",
            {"components": [{"name": "Midterm", "weight": 0.6}, {"name": "Final", "weight": 0.4}]},
            id="the stored rules name a component it removes",
        ),
        pytest.param(
            "set_grading_scale",
            {"letters": [{"letter": "A", "min_percent": 90}, {"letter": "a", "min_percent": 85}]},
            id="a letter twice",
        ),
    ],
)  # fmt: skip
async def test_invalid_scheme_or_scale_is_refused_and_nothing_changes(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    tool: str,
    tool_input: dict[str, Any],
) -> None:
    await _cs429_with_scheme(client, db, worker_ctx, media, model)
    before = stored_scheme(db)

    result, is_error = await ask(
        client, db, worker_ctx, model, "fix the CS 429 grading", tool,
        {"course_code": "CS 429", **tool_input},
    )  # fmt: skip

    assert is_error
    assert "Unknown tool" not in result["error"]
    assert stored_scheme(db) == before


async def test_a_rule_naming_no_component_is_kept_word_for_word_and_the_deadlines_are_stored(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
    send: Any,
) -> None:
    misspelled = {
        "kind": "drop_lowest",
        "component": "Homeworks",
        "n": 1,
        "source_text": "Your lowest homework score is dropped.",
    }
    model.script([detect(), extract_with_scheme(COMPONENTS, [misspelled])])

    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))

    [reply] = sent_bodies(send)
    assert "Found 1 deadline for CS 429." in reply
    assert 'A rule I can\'t compute: "Your lowest homework score is dropped."' in reply
    assert stored_scheme(db)["rules"] == [
        ({"kind": "uncomputed"}, "Your lowest homework score is dropped.")
    ]


async def test_a_later_syllabus_with_different_weights_stores_none_of_its_scheme(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    media: FakeWhatsAppMedia,
    model: ScriptedAnthropic,
) -> None:
    model.script([detect(), extract_with_scheme(COMPONENTS), detect()])  # weights, no scale
    await send_pdf(client, db, worker_ctx, media, syllabus_bytes("ee306-fall2019.pdf"))
    await send_pdf(
        client, db, worker_ctx, media, syllabus_bytes("cs303e-fall2018.pdf"), wamid="wamid.PDF2"
    )
    document_id, course_id = waiting_document(db)
    lab_handout = [{"name": "Labs", "weight": 0.6}, {"name": "Final", "weight": 0.4}]
    model.script(
        [
            call_tool(
                "assign_syllabus_course", {"document_id": document_id, "course_id": course_id}
            ),
            extract_with_scheme(lab_handout, scale=SCALE),
            say("Done."),
        ]
    )

    await answer(client, db, worker_ctx, "same course")

    assert tool_result(model.requests[-1])["outcome"].endswith(
        "Ignored a different grading scheme in this file."
    )
    assert stored_scheme(db)["scale"] == []


async def test_every_rule_reads_in_plain_english(
    client: httpx.AsyncClient,
    db: Engine,
    worker_ctx: dict[str, Any],
    model: ScriptedAnthropic,
    linked_owner: uuid.UUID,
) -> None:
    course(db, linked_owner, "CS 429")
    components = [
        {"name": "Midterm 1", "weight": 0.2},
        {"name": "Midterm 2", "weight": 0.2},
        {"name": "Final", "weight": 0.3},
        {"name": "Quizzes", "weight": 0.2},
        {"name": "Homework", "weight": 0.1},
    ]
    rules = [
        {"kind": "drop_lowest", "component": "Quizzes", "n": 2},
        {"kind": "keep_best", "component": "Homework", "n": 10},
        {"kind": "replace_lowest", "source": "Final", "targets": ["Midterm 1", "Midterm 2"],
         "only_if_higher": True},
        {"kind": "replace_lowest", "source": "Final", "targets": ["Quizzes"],
         "only_if_higher": False},
        {"kind": "cap", "component": "Homework", "max_percent": 100},
        {"kind": "cap", "max_percent": 100},
        {"kind": "bonus", "points": 3, "cap": 100},
        {"kind": "minimum", "component": "Final", "percent": 60, "consequence": "fail"},
        {"kind": "minimum", "component": "Final", "percent": 50, "consequence": "C"},
        {"kind": "uncomputed", "source_text": "Attendance can raise a borderline grade."},
    ]  # fmt: skip
    _, is_error = await ask(
        client, db, worker_ctx, model, "set up", "set_grading_scheme",
        {"course_code": "CS 429", "components": components, "rules": rules},
    )  # fmt: skip
    assert not is_error

    result, is_error = await ask(
        client, db, worker_ctx, model, "How is CS 429 graded?", "get_grading_scheme",
        {"course_code": "CS 429"},
    )  # fmt: skip

    assert not is_error
    assert [r["rule"] for r in result["rules"]] == [
        "the 2 lowest Quizzes grades are dropped",
        "only the best 10 Homework grades count",
        "Final replaces the lowest of Midterm 1, Midterm 2 if higher",
        "Final always replaces the lowest Quizzes grade",
        "Homework is capped at 100%",
        "the course grade is capped at 100%",
        "up to 3% extra credit, up to a course grade of 100%",
        "at least 60% on Final is needed to pass",
        "under 50% on Final caps the grade at C",
        '"Attendance can raise a borderline grade."',
    ]
