"""Run both report stages with the same local date, even across midnight."""

import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from evals.failures import require_valid_run
from evals.harness import RESULTS, run_date
from evals.report_preflight import report_split
from evals.splits import Split, result_stem
from evals.stages import STAGES, TOOLS


def report_commands(day: date, label: str, split: Split = "test") -> list[list[str]]:
    commands = []
    for stage in STAGES.values():
        # Run production last so its database survives the tool runner's rebuilds.
        for variant in reversed(stage.variants):
            command = [
                "-m",
                f"evals.{stage.name}",
                "--split",
                split,
                "--k",
                str(stage.k),
                "--report-date",
                day.isoformat(),
                "--variant",
                variant,
            ]
            if stage == TOOLS:
                command.append(f"--label={label}")
            commands.append(command)
    return commands


def _rates(data: dict[str, Any]) -> dict[str, float | None]:
    if data["eval"] == TOOLS.name:
        return {
            "Correct tool": data["tool_accuracy"],
            "Correct arguments": data["args_accuracy"],
            "Exact call": data["exact_call_rate"],
            "Harmful Action": data["harmful_rate"],
            "Outcome": data["outcome_rate"],
            **{
                f"{metric} pass^k": value["pass_k"] if value else None
                for metric, value in data["metrics"].items()
                if metric != "harmful"
            },
        }
    return {
        **{
            f"{group} {metric}".replace("_", " "): value["value"]
            for group in ("pooled", "per_syllabus_mean")
            for metric, value in data["deadlines"][group].items()
        },
        "Grading": data["grading"]["share"],
    }


def summarize_report(directory: Path, name: str, day: date, split: Split) -> None:
    variants = STAGES[name].variants
    columns = []
    costs = []
    for variant in variants:
        path = directory / f"{result_stem(name, day, split, variant)}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        require_valid_run(variant, data.get("model_errors", 0))
        columns.append(_rates(data))
        costs.append(data["cost_usd"])
    rows = [
        f"\n## Baselines ({split})\n",
        "| Metric | " + " | ".join(variants) + " |",
        "|---|" + "---:|" * len(variants),
    ]
    for metric in columns[0]:
        cells = ["-" if c[metric] is None else f"{c[metric]:.1%}" for c in columns]
        rows.append(f"| {metric} | " + " | ".join(cells) + " |")
    rows.append("| Cost | " + " | ".join("$" + format(cost, ".4f") for cost in costs) + " |")
    table = "\n".join(rows)
    with (directory / f"{result_stem(name, day, split)}.md").open("a", encoding="utf-8") as output:
        print(table, file=output)
    print(table)


if __name__ == "__main__":
    day = run_date(datetime.now(UTC))
    split = report_split()
    for command in report_commands(day, os.getenv("EVAL_LABEL", ""), split):
        subprocess.run([sys.executable, *command], check=True)  # noqa: S603 - fixed modules, no shell
    for name in STAGES:
        summarize_report(RESULTS, name, day, split)
