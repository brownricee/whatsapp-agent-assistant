"""The UT Austin term table: each term's first day of classes and last day of final exams.

Used for a Course whose Syllabus does not state its term dates. A term missing here is asked of
the owner (``set_term_start``). Taken from the Office of the Registrar's academic calendars
(registrar.utexas.edu/calendars, the 25-26 and 26-27 pages); add each new year as it is
published. Summer is the whole summer session (first and second terms together).
"""

from datetime import date

from app.core.dates import Term

UT_TERMS: dict[str, Term] = {
    "fall 2025": Term(date(2025, 8, 25), date(2025, 12, 15)),
    "spring 2026": Term(date(2026, 1, 12), date(2026, 5, 4)),
    "summer 2026": Term(date(2026, 6, 4), date(2026, 8, 17)),
    "fall 2026": Term(date(2026, 8, 24), date(2026, 12, 14)),
    "spring 2027": Term(date(2027, 1, 11), date(2027, 5, 3)),
}


def ut_term(name: str | None) -> Term | None:
    """The table's dates for a term named like "Fall 2026" (any case or spacing), if listed."""
    if not name:
        return None
    return UT_TERMS.get(" ".join(name.lower().split()))
