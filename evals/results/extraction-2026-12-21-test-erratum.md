# Test Set reference correction, 2026-12-21 (#107)

Split: test

Variant: reference-erratum

The [original report](extraction-2026-12-21-test-regex.md) remains the record of the run at commit `60d7969`. The [dated erratum](../datasets/test_set.lock.json) adds 23 recurring assessments to a single syllabus, taking the reference from 106 to 129 deadlines. The extraction file's SHA-256 changed from `b10ec62ebee3d4595df43e99b44c1b3bddd4d95ee6dd2b5cdd71151c366675a6` to `51ef4ea3b5b8b4e24d8a2136805bbbe8c488f3f0290bcf5cc44544c313a0bc5c`. The private archive retains both versions.

Two fresh Astra sessions independently labelled the remaining eight PDFs once each before correction. They received separate copies verified against the manifest and the same neutral instructions. Isolation relied on instructions in a shared checkout. They matched each other on 105 of 110 proposals each. Both identified the recurring series. The source rule and dated calendar supported its inclusion. Conflicting dates and disputed scope remain unchanged pending owner review.

## Same predictions scored against both references

The [aggregate JSON](extraction-2026-12-21-test-erratum.json) includes counts and intervals for both references. Each new session still has 19 same-day pairs rejected on title or type and two additional proposals awaiting a scope decision.

| Sample | Reference | Pooled precision | Pooled recall | Exact among matches |
|---|---|---|---|---|
| Original Astra, two syllabi | Both | 7/27 (25.9%) | 7/21 (33.3%) | 7/7 |
| Each new Astra session, eight syllabi | Before | 66/110 (60.0%) | 66/85 (77.6%) | 66/66 |
| Each new Astra session, eight syllabi | After | 89/110 (80.9%) | 89/108 (82.4%) | 89/89 |
| Stored regex baseline, ten syllabi, k = 3 | Before | 6/48 (12.5%) | 6/318 (1.9%) | 6/6 |
| Stored regex baseline, ten syllabi, k = 3 | After | 6/48 (12.5%) | 6/387 (1.6%) | 6/6 |

The unchanged scorer evaluated the saved submissions and all 30 stored regex outputs. Regex found none of the additions. The original two-syllabus agreement and its intervals are unchanged. Date-exact is 100% among matches throughout, with both interval endpoints at 100%. Items rejected on date never enter that denominator.

## Descriptive 95% intervals

Bootstrap over syllabi with seed 80 and 10,000 resamples. Each cell gives the estimate and interval in percent. Per-syllabus means exclude undefined rates. One of the eight PDFs had no deadlines in any list.

| Sample | Metric | Pooled before | Pooled after | Mean before | Mean after |
|---|---|---|---|---|---|
| Session 1 | Precision | 60.0 [29.3, 89.6] | 80.9 [58.0, 97.4] | 66.7 [41.2, 90.1] | 79.3 [58.0, 95.7] |
| Session 1 | Recall | 77.6 [52.6, 97.2] | 82.4 [58.9, 98.3] | 80.4 [59.0, 96.4] | 80.4 [59.0, 96.4] |
| Session 2 | Precision | 60.0 [29.2, 90.9] | 80.9 [57.1, 98.3] | 66.9 [41.0, 90.9] | 79.5 [57.5, 96.4] |
| Session 2 | Recall | 77.6 [51.3, 99.1] | 82.4 [58.2, 99.3] | 80.6 [58.4, 96.9] | 80.6 [58.4, 96.9] |
| Regex | Precision | 12.5 [0.0, 44.4] | 12.5 [0.0, 44.4] | 12.5 [0.0, 40.0] | 12.5 [0.0, 40.0] |
| Regex | Recall | 1.9 [0.0, 5.5] | 1.6 [0.0, 4.8] | 1.1 [0.0, 3.6] | 1.1 [0.0, 3.6] |

The corrected syllabus already had full Astra recall and zero regex recall, so mean recall stayed constant. All gains come from one recurring rule. The same submissions helped uncover the omission, and both reviewers share a model family. These comparisons measure sensitivity to the reference. They cannot establish production accuracy or human agreement. Defer README claims and the #61 decision until adjudication and comparable runs on one approved lock.
