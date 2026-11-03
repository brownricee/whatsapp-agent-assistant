import os

import pytest


def is_ci() -> bool:
    return os.environ.get("CI", "").lower() == "true"


def require_or_skip(reason: str) -> None:
    """A real service is unreachable: fail in CI, skip on a developer machine."""
    if is_ci():
        pytest.fail(reason)
    pytest.skip(reason)
