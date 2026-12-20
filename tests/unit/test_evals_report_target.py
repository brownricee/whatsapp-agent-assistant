"""``make evals-report`` (#87): the Test Set at full k, tool calls k=5 and extraction k=3."""

from datetime import date
from pathlib import Path

import pytest

from evals.extraction.runner import REPORT_K as EXTRACTION_K
from evals.tool_calls.runner import REPORT_K as TOOL_CALL_K

MAKEFILE = Path(__file__).parent.parent.parent / "Makefile"


def _recipe(target: str) -> list[str]:
    """The target's recipe lines, tabs stripped."""
    lines = MAKEFILE.read_text(encoding="utf-8").splitlines()
    start = lines.index(f"{target}:") + 1
    recipe = []
    for line in lines[start:]:
        if not line.startswith("\t"):
            break
        recipe.append(line.strip())
    return recipe


def _python(recipe: list[str], module: str) -> str:
    [command] = [line for line in recipe if f"python -m {module} " in f"{line} "]
    return command


def test_evals_report_runs_the_test_set_at_the_report_k() -> None:
    recipe = _recipe("evals-report")
    command = _python(recipe, "evals.report")
    assert "EVAL_COMPARE=" in command and "EVAL_LABEL=" in command
    from evals.report import report_commands

    assert all("EVAL_SPLIT=$(EVAL_SPLIT)" in line for line in recipe if "python -m" in line)
    assert "EVAL_SPLIT ?= test" in MAKEFILE.read_text()
    for split in ("dev", "test"):
        commands = report_commands(date(2026, 12, 21), "baseline", split)
        assert len(commands) == 6
        for module, k, rule in (
            ("tool_calls", "5", "keyword-router"),
            ("extraction", "3", "regex"),
        ):
            stages = [c for c in commands if c[1] == f"evals.{module}"]
            assert {c[c.index("--variant") + 1] for c in stages} == {"production", "haiku", rule}
            for stage in stages:
                assert stage[stage.index("--split") + 1] == split
                assert stage[stage.index("--k") + 1] == k
                assert stage[stage.index("--report-date") + 1] == "2026-12-21"
                if module == "tool_calls":
                    assert "--label=baseline" in stage
    assert (TOOL_CALL_K, EXTRACTION_K) == (5, 3)


def test_evals_report_checks_the_whole_report_against_the_cost_cap_first() -> None:
    """Before anything else (the image is built by the same command), so the report never
    spends over the cap in total nor stops between the two evals."""
    first = _recipe("evals-report")[0]
    assert first.endswith("python -m evals.report_preflight")
    assert " --build " in first  # the preflight runs the code about to be run


def test_recipes_are_single_commands_with_no_shell_syntax() -> None:
    """Make runs them the same under sh and under cmd.exe."""
    for target in ("evals", "evals-report"):
        for line in _recipe(target):
            assert not any(token in line for token in ("&&", "||", ";", "|", "`", "$(shell")), line


def test_report_split_rejects_typos_and_dev_comparisons(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals.report_preflight import report_split

    monkeypatch.delenv("EVAL_SPLIT", raising=False)
    monkeypatch.delenv("EVAL_COMPARE", raising=False)
    assert report_split() == "test"
    monkeypatch.setenv("EVAL_SPLIT", "deev")
    with pytest.raises(ValueError, match="EVAL_SPLIT"):
        report_split()
    monkeypatch.setenv("EVAL_SPLIT", "dev")
    assert report_split() == "dev"
    monkeypatch.setenv("EVAL_COMPARE", "2026-12-18")
    with pytest.raises(ValueError, match="EVAL_COMPARE"):
        report_split()
