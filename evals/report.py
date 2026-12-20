"""Run both report stages with the same local date, even across midnight."""

import os
import subprocess
import sys
from datetime import UTC, date, datetime

from evals.harness import run_date


def report_commands(day: date, label: str) -> tuple[list[str], list[str]]:
    options = ["--split", "test", "--report-date", day.isoformat()]
    return (
        ["-m", "evals.tool_calls", *options, f"--label={label}"],
        ["-m", "evals.extraction", *options],
    )


if __name__ == "__main__":
    day = run_date(datetime.now(UTC))
    for command in report_commands(day, os.getenv("EVAL_LABEL", "")):
        subprocess.run([sys.executable, *command], check=True)  # noqa: S603 - fixed modules, no shell
