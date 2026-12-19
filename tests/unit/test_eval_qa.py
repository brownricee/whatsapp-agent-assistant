import json
from dataclasses import asdict
from pathlib import Path

import pytest

from evals.qa.judge import Answer, Judge, OwnerGrade
from evals.qa.scoring import Grade, agreement


def test_linear_disagreement_counts_one_step_half_as_much_as_two() -> None:
    # Observed distance 3. Margins (2,1,1) x (1,2,1) give expected distance 14/4.
    result = agreement(
        [
            ("wrong", "wrong"),
            ("wrong", "correct"),
            ("partial", "partial"),
            ("correct", "partial"),
        ]
    )
    assert result.matrix == {
        "wrong": {"wrong": 1, "partial": 0, "correct": 1},
        "partial": {"wrong": 0, "partial": 1, "correct": 0},
        "correct": {"wrong": 0, "partial": 1, "correct": 0},
    }
    assert result.kappa == pytest.approx(1 / 7)


def test_agreement_bar_includes_point_seven_but_vetoes_wrong_as_correct() -> None:
    # Balanced owner margins on adjacent grades, 3 disagreements in 20.
    pairs = [("wrong", "wrong")] * 10 + [("partial", "partial")] * 7
    assert agreement(pairs + [("partial", "wrong")] * 3).accepted
    assert not agreement(pairs + [("partial", "wrong")] * 4).accepted
    veto = agreement(pairs + [("wrong", "correct")])
    assert veto.kappa is not None and veto.kappa > 0.7
    assert not veto.accepted
    assert not agreement([("correct", "correct")]).accepted
    assert not agreement([]).accepted


def test_judge_default_tracks_agent_and_respects_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import Settings

    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
    default = Settings()
    assert default.eval_judge_model != default.llm_model
    monkeypatch.setenv("LLM_MODEL", default.eval_judge_model)
    assert Settings().eval_judge_model != default.eval_judge_model
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "custom")
    assert Settings().eval_judge_model == "custom"


@pytest.fixture
def rows() -> list[OwnerGrade]:
    return [
        OwnerGrade(
            id=str(i),
            split="measure" if i < 40 else "tune",
            item=Answer(
                question="Q",
                reference="yes",
                answer=("tuning" if i >= 40 else "yes" if i < 20 else "no"),
            ),
            owner=Grade.CORRECT if i < 20 else Grade.WRONG,
        )
        for i in range(60)
    ]


async def test_validation_only_sends_measurement_answers_and_probes_to_judge(
    rows: list[OwnerGrade],
) -> None:

    seen: list[str] = []

    async def grade(model: str, prompt: str, item: Answer) -> str:
        assert (model, prompt) == ("judge", "rubric")
        seen.append(item.answer)
        if item.answer in ("yes", "no"):
            return "correct" if item.answer == "yes" else "wrong"
        if "Attendance" in item.answer:
            return "wrong"
        return "partial"

    report = await Judge("judge", "rubric", grade, agent_model="agent").validate(rows)
    assert len(seen) == 43 and "tuning" not in seen
    assert report.agreement.kappa == 1
    assert report.accepted
    assert report.probes.short == report.probes.long == "partial"
    assert report.probes.wrong_section == "wrong"


@pytest.mark.parametrize("failure", ["verbosity", "citation"])
async def test_failed_probe_blocks_acceptance(rows: list[OwnerGrade], failure: str) -> None:
    async def grade(model: str, prompt: str, item: Answer) -> str:
        if item.answer == "yes":
            return "correct"
        if item.answer == "no":
            return "wrong"
        if "Attendance" in item.answer:
            return "partial" if failure == "citation" else "wrong"
        return "correct" if failure == "verbosity" and len(item.answer) > 50 else "partial"

    report = await Judge("judge", "rubric", grade, agent_model="agent").validate(rows)
    assert not report.accepted


async def test_invalid_panel_stops_before_any_grading(rows: list[OwnerGrade]) -> None:
    async def unexpected(model: str, prompt: str, item: Answer) -> str:
        pytest.fail("invalid panel reached the judge")

    judge = Judge("judge", "rubric", unexpected, agent_model="agent")
    for invalid in (rows[:-1], rows[1:] + [rows[1]]):
        with pytest.raises(ValueError):
            await judge.validate(invalid)


async def test_qa_results_remeasure_and_report_each_judge(
    rows: list[OwnerGrade], tmp_path: Path
) -> None:
    panel = tmp_path / "owner.json"
    panel.write_text(json.dumps([asdict(row) for row in rows]))
    base = tmp_path / "qa"
    for model, prompt, expected in [("a", "one", 1), ("a", "two", 0), ("b", "two", 1)]:

        async def grade(name: str, rubric: str, item: Answer) -> str:
            if name == "a" and rubric == "two":
                return "wrong"
            return "correct" if item.answer == "yes" else "wrong"

        result = await Judge(model, prompt, grade, agent_model="agent").write_results(
            panel=panel, base=base, metrics={"hits": 5}, summary="Five hits"
        )
        data = json.loads(base.with_suffix(".json").read_text())
        markdown = base.with_suffix(".md").read_text(encoding="utf-8")
        assert data["hits"] == 5 and data["judge"]["kappa"] == expected
        assert data["judge"]["model"] == model
        assert data["judge"]["accepted"] == result.accepted == (expected == 1)
        assert data["judge"]["matrix"]["correct"]["correct"] == expected * 20
        assert data["judge"]["probes"]["wrong_section"] == "wrong"
        assert "Five hits" in markdown and f"κ = {expected}" in markdown
        assert "Wrong section" in markdown and "Length" in markdown
        assert "tuning" not in markdown and "tuning" not in json.dumps(data)

    with pytest.raises(ValueError, match="different"):
        Judge("agent", "one", grade, agent_model="agent")
    with pytest.raises(ValueError, match="reserved"):
        await Judge("judge", "one", grade, agent_model="agent").write_results(
            panel=panel, base=base, metrics={"judge": {}}, summary=""
        )
