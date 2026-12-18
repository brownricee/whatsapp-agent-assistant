"""The real syllabi are private: tests that need them skip when they are absent."""

import pytest

from tests.pdfs import syllabus_bytes


def test_a_missing_syllabus_skips_the_test_even_in_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI", "true")
    with pytest.raises(pytest.skip.Exception, match="private/fixtures/syllabi"):
        syllabus_bytes("not-a-real-syllabus.pdf")
