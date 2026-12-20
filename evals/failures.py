"""One primary category per failed item per repeat (DECISIONS.md, #95)."""

from collections.abc import Iterable

CATEGORIES = (
    "wrong-tool",
    "ask-vs-act",
    "date-resolution",
    "entity-resolution",
    "harmful-extra-call",
    "extraction-miss",
    "extraction-spurious",
    "scorer-error",
    "label-error",
)


def failure_counts(categories: Iterable[str | None]) -> dict[str, int]:
    counts = dict.fromkeys(CATEGORIES, 0)
    for category in categories:
        if category is not None:
            counts[category] += 1
    return counts


def failure_table(counts: dict[str, int]) -> str:
    rows = "".join(f"| {name} | {n} |\n" for name, n in counts.items())
    return (
        "\n## Failure categories\n\n"
        "One proposal per failed item per repeat, subject to owner review.\n\n"
        "| Category | Count |\n|---|---:|\n" + rows
    )
