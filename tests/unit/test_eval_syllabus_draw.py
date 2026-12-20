"""The Test Set syllabus draw (#88): deterministic for a seed, stratified across colleges and
semesters, and redrawn only by the committed rules."""

import hashlib
import json
import re
from dataclasses import replace

from evals.syllabus_draw import PLAN, Plan, Redraw, Section, draw, load_plan
from evals.syllabus_draw.__main__ import MANIFEST
from tests.pdfs import syllabus_bytes

SEMESTERS = ("2023-spring", "2023-fall", "2024-spring", "2024-fall")
COLLEGES = {
    "Arts": ("ART", "MUS"),
    "Engineering": ("C E", "M E"),
    "Liberal Arts": ("HIS", "PHL"),
    "Sciences": ("BIO", "C S"),
    "Business": ("ACC",),
}
SEEDS = range(20)


def _plan(**changes: object) -> Plan:
    base = Plan(seed=1, picks=4, semesters=SEMESTERS, colleges=COLLEGES, max_attempts_per_college=3)
    return replace(base, **changes)  # type: ignore[arg-type]


def _listing(department: str, semester: str) -> list[Section]:
    """Every department lists three courses of two sections each, every one with a syllabus."""
    return [
        Section(
            course=f"{department} {number}",
            unique=f"{number}{section}",
            syllabus_url=f"https://example.test/{department}/{semester}/{number}/{section}",
        )
        for number in (301, 302, 303)
        for section in (1, 2)
    ]


def _keep(section: Section) -> Redraw | None:
    return None


def test_the_draw_is_the_same_for_the_same_seed() -> None:
    first = draw(_plan(), _listing, _keep)
    again = draw(_plan(), _listing, _keep)

    assert first == again
    assert len(first.picks) == 4
    assert [p.order for p in first.picks] == [1, 2, 3, 4]


def test_another_seed_draws_differently() -> None:
    picks = {
        tuple(p.section for p in draw(_plan(seed=seed), _listing, _keep).picks) for seed in range(5)
    }

    assert len(picks) > 1


def test_picks_are_spread_over_colleges_and_semesters() -> None:
    result = draw(_plan(picks=5), _listing, _keep)

    assert sorted(p.college for p in result.picks) == sorted(COLLEGES)
    semesters = [p.semester for p in result.picks]
    assert set(semesters) == set(SEMESTERS)
    assert semesters[4] == semesters[0]  # the fifth pick starts the semester cycle again
    for pick in result.picks:
        assert pick.department in COLLEGES[pick.college]
        assert pick.section.course.startswith(pick.department + " ")


def test_a_section_without_a_syllabus_is_redrawn_in_its_college_and_semester() -> None:
    def listing(department: str, semester: str) -> list[Section]:
        missing = Section(f"{department} 101", "1", None)
        return [missing, *_listing(department, semester)[:1]]

    result = draw(_plan(max_attempts_per_college=10), listing, _keep)

    redrawn = [a for a in result.attempts if a.redraw is not None]
    assert redrawn, "with half the courses lacking a syllabus, some attempt is redrawn"
    assert {a.redraw for a in redrawn} == {Redraw.NO_PDF}
    assert all(p.section.syllabus_url for p in result.picks)
    for attempt in redrawn:
        pick = next(p for p in result.picks if p.college == attempt.college)
        assert pick.semester == attempt.semester


def test_an_empty_listing_is_a_redraw() -> None:
    def listing(department: str, semester: str) -> list[Section]:
        return [] if department == "ART" else _listing(department, semester)

    empty = []
    for seed in SEEDS:
        result = draw(_plan(seed=seed, picks=5, max_attempts_per_college=10), listing, _keep)
        assert all(p.department != "ART" for p in result.picks)
        empty += [a for a in result.attempts if a.department == "ART"]

    assert empty, "some seed draws ART"
    assert all(a.section is None and a.redraw is Redraw.NO_PDF for a in empty)


def test_the_check_decides_redraws_and_awkward_syllabi_stay() -> None:
    def check(section: Section) -> Redraw | None:
        return Redraw.NO_TEXT if section.course.startswith("BIO ") else None

    scanned = []
    for seed in SEEDS:
        result = draw(_plan(seed=seed, picks=5, max_attempts_per_college=10), _listing, check)
        sciences = next(p for p in result.picks if p.college == "Sciences")
        assert sciences.department == "C S"
        scanned += [a for a in result.attempts if a.department == "BIO"]
        assert len(result.picks) == 5
        assert len(result.attempts) == 5 + sum(a.redraw is not None for a in result.attempts)

    assert scanned, "some seed draws BIO"
    assert all(a.redraw is Redraw.NO_TEXT for a in scanned)


def test_a_college_that_keeps_failing_gives_way_to_the_next_college() -> None:
    def listing(department: str, semester: str) -> list[Section]:
        return [] if department == "ACC" else _listing(department, semester)

    gave_way = 0
    for seed in SEEDS:
        result = draw(_plan(seed=seed, picks=4), listing, _keep)
        business = [a for a in result.attempts if a.college == "Business"]
        assert len(business) in (0, 3)  # never drawn, or given up after three attempts
        gave_way += len(business) == 3
        assert "Business" not in {p.college for p in result.picks}
        assert len({p.college for p in result.picks}) == 4

    assert gave_way, "some seed draws Business"


def test_a_redraw_continues_the_seeded_sequence() -> None:
    def no_302(section: Section) -> Redraw | None:
        return Redraw.DUPLICATE if section.course.endswith(" 302") else None

    first = draw(_plan(), _listing, no_302)

    assert first == draw(_plan(), _listing, no_302)
    assert all(not p.section.course.endswith(" 302") for p in first.picks)


def test_the_committed_plan_is_well_formed() -> None:
    plan = load_plan(PLAN)
    raw = json.loads(PLAN.read_text(encoding="utf-8"))

    assert plan.picks == 10 <= len(plan.colleges)
    assert len(plan.semesters) == len(set(plan.semesters)) == 8
    assert all(re.fullmatch(r"20\d\d-(spring|fall)", s) for s in plan.semesters)
    departments = [d for depts in plan.colleges.values() for d in depts]
    assert len(departments) == len(set(departments)), "each department is in one college"
    assert not set(departments) & set(raw["excluded_departments"])
    assert set(raw["search_codes"]) <= set(departments)


def test_the_manifest_lists_ten_picks_drawn_with_the_committed_plan() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    assert manifest["plan_sha256"] == hashlib.sha256(PLAN.read_bytes()).hexdigest()
    picks = manifest["picks"]
    assert [p["order"] for p in picks] == list(range(1, 11))
    assert len({p["college"] for p in picks}) == 10
    for pick in picks:
        assert pick["url"].startswith("https://utdirect.utexas.edu/")
        assert re.fullmatch(r"[0-9a-f]{64}", pick["sha256"])
        assert pick["fallback"] is False
        assert re.fullmatch(r"test-\d\d-[a-z0-9]+-20\d\d-(spring|fall)\.pdf", pick["pdf"])
    kept = [a for a in manifest["attempts"] if a["redraw"] is None]
    assert len(kept) == 10
    assert {a["redraw"] for a in manifest["attempts"]} <= {None, *(r.value for r in Redraw)}


def test_the_private_test_pdfs_match_the_manifest() -> None:
    for pick in json.loads(MANIFEST.read_text(encoding="utf-8"))["picks"]:
        data = syllabus_bytes(pick["pdf"])
        assert hashlib.sha256(data).hexdigest() == pick["sha256"], pick["pdf"]
