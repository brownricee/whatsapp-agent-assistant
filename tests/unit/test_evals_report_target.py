"""``make evals-report`` (#87): the Test Set at full k, tool calls k=5 and extraction k=3."""

from pathlib import Path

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
    for module in ("evals.tool_calls", "evals.extraction"):
        command = _python(recipe, module)
        assert "--split test" in command
        assert "--k" not in command  # the Test Set defaults to the runner's REPORT_K
    assert (TOOL_CALL_K, EXTRACTION_K) == (5, 3)
