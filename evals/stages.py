"""Shared runner and report variant definitions."""

from dataclasses import dataclass
from pathlib import Path

from evals.config import HAIKU
from evals.splits import TEST_LABELS, TEST_TOOLS, Split

PAID_VARIANTS = ("production", "haiku")


@dataclass(frozen=True)
class Stage:
    name: str
    k: int
    test_data: Path
    offline: str
    ablations: tuple[str, ...]

    @property
    def variants(self) -> tuple[str, ...]:
        return (*PAID_VARIANTS, self.offline)

    def model(self, variant: str, split: Split, production: str) -> str:
        if variant not in self.variants + self.ablations:
            raise ValueError(f"Unknown variant {variant}")
        if variant in self.ablations and split != "dev":
            raise ValueError("Ablations require the Dev Set")
        if variant == self.offline:
            return "none"
        return HAIKU if variant == "haiku" else production


TOOLS = Stage(
    "tool_calls", 5, TEST_TOOLS, "keyword-router", ("no-rules", "no-history", "no-pending")
)
EXTRACTION = Stage("extraction", 3, TEST_LABELS, "regex", ("no-term-dating",))
STAGES = {stage.name: stage for stage in (TOOLS, EXTRACTION)}
