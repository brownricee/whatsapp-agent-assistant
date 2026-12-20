# Drawing the Test Set syllabi (#88)

The 10 Test Set syllabi are drawn at random from UT Austin's public syllabus search, as [ADR 0002](adr/0002-eval-protocol.md) requires. The seed, the redraw rules and the department-to-college listing are in [`evals/datasets/syllabus_draw.json`](../evals/datasets/syllabus_draw.json). They were committed before the draw code ran. The draw's output is the committed manifest, [`evals/datasets/syllabi.test.manifest.json`](../evals/datasets/syllabi.test.manifest.json).

## Site check (2026-12-20, by hand)

- **Search:** `https://utdirect.utexas.edu/apps/student/coursedocs/nlogon/` loads without a login. It is a GET form with year, semester (2 Spring, 6 Summer, 9 Fall), department, course number and a few other fields. The response is one HTML table listing every matching section: semester, course, unique number, section title, instructors, CV links and a syllabus link.
- **Syllabus links:** `/apps/student/coursedocs/courses/nlogon/download/<id>/` returns the file with no login (`200`, `application/pdf`, as an attachment). One test search (C S 429, Fall 2024) and one test download confirmed this. Several sections of one course can share a single syllabus file.
- **Crawling rules:** `https://utdirect.utexas.edu/robots.txt` redirects to the UT EID sign-in page, so the host publishes no `robots.txt`. With no published rules, the draw follows the limits in #88: only the drawn searches and syllabi are fetched, at least 5 seconds apart, with a hard stop at 40 requests. Responses are cached under `private/` so a rerun fetches nothing again.
- **Login fallback:** not needed. Every manifest entry has `fallback: false`.

## The course listing

The UT course catalog (`catalog.utexas.edu`) refused automated requests, so the owner pasted its course-prefix index (232 prefixes). Six of those prefixes are missing from the search's department list and are excluded (C T, CED, EMA, GPS, SEE, SLE). The search spells one more differently (N E is `NE`).

Claude assigned each of the remaining 226 departments to one of 16 colleges or schools, using its knowledge of UT's structure. Small units that teach few courses of their own (UGS, BDP, ROTC, the Graduate School, DEV, ESL) are grouped as "Other units". Some assignments are judgement calls, such as Civic Leadership for the School of Civic Leadership's prefixes and Natural Sciences for EVS and PBH. A wrong assignment changes which stratum a department falls in, not whether the draw is random.

Each college gets the same weight. The goal is to cover as many syllabus formats as possible, not to estimate a university-wide rate: with 10 picks and 16 colleges, 10 colleges get one pick each. The semesters are the eight long semesters from Spring 2023 to Fall 2026.

## Redraw rules

See the `rules` in the draw file. In short: redraw only when there is no PDF or no extractable text, or when the PDF duplicates a Dev Set syllabus or an earlier pick. A redraw continues the seeded sequence in the same college and semester. After three failed attempts, the pick moves to the next college in the seeded order.

## Outcome (2026-12-20)

The draw ran once, after the plan and code were committed. It used 22 requests and drew 10 syllabi in 13 attempts. All three redraws were in Public Affairs in Spring 2026: neither NSP nor PSF listed any sections. After the third attempt, the pick moved to Geosciences as the rules require. No PDF was redrawn for missing text or as a duplicate.

The ten picks come from Fine Arts, Social Work, Liberal Arts, Education, Business, Geosciences, Pharmacy, Nursing, Information and Architecture. The seeded college order left out Natural Sciences, Engineering, Communication, Civic Leadership, Public Affairs (all three of its attempts failed) and Other units. This means the Test Set has no computer science, engineering or math syllabus. The Dev Set has only those.

Two picks are awkward and stay in, as the rules require:

- Pick 1 is listed as ARH 321 (Spring 2025), but the PDF the site serves is headed ARH 372, "Spring 2024–25".
- Pick 3 (HDO 330) is a three-page week-by-week schedule.

## Rerunning

`python -m evals.syllabus_draw` (in the worker image, with `private/` mounted) runs the draw. Cached responses are reused, the picked PDFs are copied into `private/fixtures/syllabi/` as `test-NN-….pdf`, and the manifest is written. On a fresh checkout without the cache, it fetches again at the same pace. A file that has changed on the site since then shows up as a different SHA-256.
