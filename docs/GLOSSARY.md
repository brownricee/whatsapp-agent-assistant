# WhatsApp Course Assistant

A WhatsApp agent that manages a student's Google Calendar and coursework: it turns course syllabi into tracked deadlines and grading schemes, and answers policy questions. It never messages first.

## Language

**Deadline**:
A dated obligation for a course (exam, assignment, quiz, project), stored by the assistant and extracted from a Syllabus or entered by the user. It is the source of truth for "what's due" answers.
_Avoid_: Due date, task, assignment (that is a Deadline type)

**Calendar Event**:
An entry in the user's primary Google Calendar. A Deadline may be projected onto one, but edits to the event never flow back to the Deadline.
_Avoid_: Appointment, calendar entry

**Bot-created Event**:
A Calendar Event the assistant created, marked as such on the event itself. Any unmarked event is user-owned and needs confirmation before being moved or deleted.
_Avoid_: Own event, managed event

**Busy**:
A Calendar Event counts as busy unless it is shown as Free or the user declined it. Free time and Conflicts go by this rule; listing and searching show every event.
_Avoid_: Blocked, occupied

**Conflict**:
A Busy Calendar Event that overlaps a time the user wants to book or move something to, or that falls inside the hours the user asks to be free in (the Conflicts in the way of "am I free Friday after 3?").
_Avoid_: Clash, overlap, double-booking

**User Timezone**:
The timezone of the user's primary Google Calendar, read from Google on every message. Dates are resolved and shown in it. The user changes it in Google Calendar, never by telling the assistant.
_Avoid_: Timezone preference, local time

**Pending Action**:
A proposed change (bulk add, delete, move of a user-owned event) waiting for the user's yes or no. At most one is open per user; a new proposal supersedes the old one.
_Avoid_: Proposal, confirmation, queued action

**Course**:
One class taken in one term, identified by code and term (e.g. CS 429, Fall 2026).
_Avoid_: Class, subject

**Current Term**:
The academic term a Course belongs to while it is still running. Courses from earlier terms are purged rather than kept, so search and answers only draw on current material.
_Avoid_: Active semester, live term

**Purge**:
The deletion of everything stored for a Course once its term is over: 14 days after its Term end, or later if the user said "keep" (each "keep" pushes it 30 days past that day). The user's Calendar Events are never touched. A Course whose Term end is unknown is never purged.
_Avoid_: Archive, cleanup, expiry (that is a Pending Action's)

**Purge warning**:
The fixed line an agent reply carries for a Course in its warning window, giving its Purge date and how to "keep" it. The warning window runs from the day after the Course's Term end through its Purge date; each Course is warned about at most once a day, and never outside a reply.
_Avoid_: Purge notice, deletion reminder

**Term start / Term end**:
A Course's first day of classes and its last day of finals. Taken from the Syllabus if it states them, else the UT term table, else asked of the user; the user's answer outranks both. Week 1 of the term is the Monday-to-Sunday week holding the term start.
_Avoid_: Semester start, first day (alone)

**Given by week**:
A Deadline whose Syllabus dates it as a week of the term and a weekday ("Week 6, Thursday") rather than a calendar date. It is dated from the Course's term start, and waits undated until that is known.
_Avoid_: Relative deadline, floating deadline

**Syllabus**:
A single uploaded course document. A Course can have several, each contributing Deadlines; the Course's grading scheme comes from the first one that states weights. If a new Syllabus matches the code and term of an existing Course, the assistant asks the user whether it belongs to that Course or a new one, and never assumes; a Syllabus for a clearly new Course creates that Course without asking.
_Avoid_: Document, file, outline

**Grading Component**:
A weighted part of a Course's grade (e.g. Midterm, 30%). A Course has one set of them, its grading scheme, taken from the first Syllabus that states weights; the user can correct or replace it, and a later Syllabus never changes it silently.
_Avoid_: Category, grade item

**Grading Rule**:
A Syllabus rule that changes how Grades combine beyond the weights, e.g. drop the lowest quiz, or the final replaces the lowest midterm if higher. A rule the assistant cannot compute is kept word for word and mentioned with every grade calculation for that Course, never silently ignored.
_Avoid_: Grading policy (a policy is syllabus text such as the late policy), curve

**Grading Scale**:
The minimum percent needed for each letter grade in a Course (e.g. A ≥ 90). Taken from the Syllabus, or asked of the user when the Syllabus omits it; never assumed.
_Avoid_: Cutoffs, curve

**Grade**:
A score the user reports for a Grading Component. Stored Grades are shown back to the user for confirmation and corrected when the user disagrees.
_Avoid_: Mark, result

**What-if**:
A hypothetical score used in a grade calculation. It is never stored.
_Avoid_: Simulation, projection

**Notice**:
A one-off WhatsApp message the assistant sends that answers no inbound message e.g. "Calendar connected." after Google sign-in. It is sent at most once.
_Avoid_: Notification, alert, system message

## Evaluation

**Dev Set**:
Eval items and syllabi that may be read, re-labelled and tuned against freely, including by prompt changes. Its scores are never the reported numbers.
_Avoid_: Training set, tuning set

**Test Set**:
Eval items and syllabi labelled before any run against them and never used to tune a prompt or fix a label after seeing results. Only its scores are reported or used to accept a change.
_Avoid_: Held-out set, eval set, benchmark

**Harmful Action**:
A state-changing tool call (a write, update or delete to a Deadline, Grade, Course, Syllabus or Calendar Event, or proposing, confirming or cancelling a Pending Action) that the user's message did not ask for. Which tools change state is the tool registry's split.
_Avoid_: Wrong call, side effect

## Operating modes

**Test Mode**:
The v1 operating mode: a single owner uses the assistant with their own Google Calendar and their own uploaded Syllabi. Other people cannot use it, so LLM spend stays bounded.
_Avoid_: Single-user mode, dev mode
