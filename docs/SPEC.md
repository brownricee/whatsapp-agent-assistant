# WhatsApp Course Assistant — Build Spec

## Overview

Build a WhatsApp-based AI agent that manages a college student's calendar and coursework. The user texts it in plain English; it reads and writes their Google Calendar, ingests course syllabi sent as PDFs, answers questions about them with citations, and tracks deadlines and grades. It only ever replies to messages the user sends first (no proactive messages, so it stays free to run).

This is a portfolio project meant to show production backend skills, not just an LLM wrapper. Code quality, tests, observability, and measured evals matter as much as features.

### Example interactions

- "Add CS 429 study session Thursday 7–9pm" → checks for conflicts, creates the event, confirms.
- "Add dentist appointment Oct 30 at 2pm" → works for any event, not just school.
- "What's on my calendar tomorrow?" → lists the day's events in order with times.
- "When's my dentist appointment?" → searches events by keyword and returns the date and time.
- "Am I free Friday after 3?" → checks availability and answers yes or no, naming any conflicts.
- "Move my gym block to tomorrow morning" → finds the event, proposes a new time, updates it after confirmation.
- User sends `CS429_syllabus.pdf` → "Found 14 deadlines for CS 429. Add them all to your calendar?" → "yes" → bulk-creates events.
- "What's the late policy for CS 429?" → answers from the syllabus and cites the section.
- "What do I need on the final to get an A?" → computes from stored grading weights and reported scores.
- "What's due this week?" → lists upcoming deadlines on request. There are no automatic reminders or digests.

### Instructions for the coding agent

- Build incrementally in the milestone order below. Each milestone must run end to end and pass its acceptance criteria before starting the next.
- Ask before adding dependencies or services not listed in the tech stack.
- Write tests alongside code, not at the end. Keep functions small and typed.
- Never commit secrets. All config comes from environment variables.
- When a design detail is unspecified, pick the simplest option that fits this spec and note it in `DECISIONS.md`.

## Tech stack

| Layer | Choice | Notes |
| --- | --- | --- |
| Language | Python 3.12 | Type hints everywhere; `ruff` + `mypy` |
| Web framework | FastAPI + Uvicorn | Webhook endpoint, OAuth callback, health check |
| Messaging | WhatsApp Cloud API (Meta) | Free test number for development |
| Queue | Redis + RQ (or arq) | Async job processing; also used for dedupe keys |
| Database | PostgreSQL 16 + pgvector | App data, conversation memory, embeddings |
| ORM / migrations | SQLAlchemy 2.0 + Alembic | All schema changes via migrations |
| LLM | Anthropic Claude API with native tool calling | Model name in config, not hardcoded |
| Embeddings | Voyage AI `voyage-3.5-lite` over `httpx` | 1024 dimensions (`EMBEDDING_DIM`); free tier covers one user; no torch in the image |
| PDF parsing | PyMuPDF (`fitz`) | Fallback to `pdfplumber` for tables |
| Calendar | Google Calendar API v3 via `google-api-python-client` | OAuth 2.0, offline access |
| Scheduling | arq cron jobs in the worker | Housekeeping only (stranded-message sweep, pending-action expiry, past-term purge); no separate scheduler process |
| Date parsing | `dateparser` + explicit timezone handling | In the User Timezone (the primary Google Calendar's timezone); `America/Chicago` only when none is known |
| Containers | Docker + docker-compose | Services: api, worker, postgres, redis |
| Deploy | Owner's own PC with docker-compose, exposed by a free tunnel (Tailscale Funnel) | Free to run; stable public HTTPS URL required for webhooks and the Google redirect. A paid host (Fly.io, Railway) remains an option |
| Testing | pytest, pytest-asyncio, respx/httpx mocks | No real API calls in unit tests |
| CI | GitHub Actions | Lint, type-check, test on every push |

## Architecture and message flow

Four processes run in docker-compose: `api` (FastAPI), `worker` (queue consumer running the agent and its cron housekeeping), `postgres`, and `redis`. The API never calls the LLM; it only validates, dedupes, and enqueues.

### Inbound message flow

1. User sends a WhatsApp message (text or PDF document).
2. Meta sends a `POST /webhook` to the `api` service.
3. `api` verifies the `X-Hub-Signature-256` header, parses the payload, and dedupes on the WhatsApp message ID (see next section).
4. `api` writes the raw inbound message to Postgres, enqueues a `process_message` job with the message ID, and returns `200` immediately.
5. `worker` picks up the job, loads the user and their last N messages from Postgres, and reads the User Timezone from Google Calendar.
6. If the message has a PDF attachment, `worker` downloads it from the WhatsApp media API and runs syllabus ingestion first.
7. `worker` runs the agent loop: the LLM chooses tools, the worker executes them, results go back to the LLM, repeat until a final reply (max 8 iterations).
8. `worker` sends the reply through the WhatsApp send API and stores it in Postgres.

### Outbound messages

The bot never messages first. Every outbound message answers an inbound one, so it is sent free-form inside the 24-hour window and no WhatsApp template is needed (see "WhatsApp 24-hour rule"). The one exception is the Notice ("Calendar connected."), sent right after the user clicks a link from a WhatsApp message.

### Account linking flow

1. First message from an unknown number creates a `users` row and replies with a one-time link: `https://<host>/auth/google/start?token=<signed, 15-min expiry>`.
2. The user signs in with Google; `/auth/google/callback` stores encrypted refresh and access tokens linked to that user.
3. Bot confirms over WhatsApp: "Calendar connected."

## Webhook server: signatures, dedupe, fast ack

The webhook must reject forged requests, process each WhatsApp message exactly once, and return `200` within a couple of seconds. Meta retries any delivery that fails or times out, sometimes over several days, so duplicates are normal, not an edge case.

### Endpoints

- `GET /webhook`: Meta's verification handshake. If `hub.mode == "subscribe"` and `hub.verify_token` equals `WHATSAPP_VERIFY_TOKEN`, return `hub.challenge` as plain text; otherwise `403`.
- `POST /webhook`: inbound messages and status updates.
- `GET /healthz`: liveness check for the host.

### Signature verification (every POST)

1. Read the raw request body as bytes before any JSON parsing. Re-serialized JSON will not match the signature.
2. Compute `HMAC-SHA256(key=WHATSAPP_APP_SECRET, msg=raw_body)` as hex.
3. Compare against the `X-Hub-Signature-256` header (format `sha256=<hex>`) using `hmac.compare_digest`, never `==`.
4. Missing or mismatched signature → return `401`, log a warning, do nothing else.

```python
async def verify_signature(request: Request) -> bytes:
    raw = await request.body()
    header = request.headers.get("X-Hub-Signature-256", "")
    expected = "sha256=" + hmac.new(
        settings.whatsapp_app_secret.encode(), raw, hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(header, expected):
        raise HTTPException(status_code=401)
    return raw
```

### Parsing

- A payload can hold several events: iterate `entry[].changes[].value.messages[]`.
- `value.statuses[]` (sent, delivered, read) → update the outbound message row if useful, otherwise ignore. Always return `200`.
- Unsupported message types (stickers, reactions, locations) → enqueue a short "I can handle text and PDFs" reply.

### Dedupe (two layers)

1. **Fast path in Redis:** `SET wa:msg:<message_id> 1 NX EX 604800` (7 days). If the key already exists, skip the message and still return `200`.
2. **Durable backstop in Postgres:** `messages.wa_message_id` has a `UNIQUE` constraint. Insert with `ON CONFLICT DO NOTHING`; enqueue only if a row was inserted. This covers Redis restarts or evictions.

Always return `200` for duplicates; an error status makes Meta retry again.

### Worker-side idempotency

- The job takes only the internal message ID and reloads state from Postgres.
- `messages.status` moves `received → processing → replied` (or `failed`). A job that finds `replied` exits without sending.
- Outbound replies store `reply_to_message_id`, so a retried job can see a reply was already sent.
- Per-user lock (`SET lock:user:<id> NX EX 120`) so two rapid messages from one user process in order, not in parallel. If the lock is held, re-enqueue with a short delay.

### Other protections

- Only accept messages whose `metadata.phone_number_id` equals `WHATSAPP_PHONE_NUMBER_ID`.
- Per-user rate limit (for example 20 messages per 10 minutes) to cap LLM spend.
- Cap PDF size (for example 10 MB) and page count (for example 40) before parsing.
- Log a structured line per request: message ID, user ID, duplicate flag, latency.

## Data model

All tables have `id` (UUID primary key), `created_at`, and `updated_at`. Every user-owned table has a `user_id` foreign key and every query filters by it.

| Table | Key columns | Notes |
| --- | --- | --- |
| `users` | `wa_phone` (unique), `timezone` (default `America/Chicago`), `last_inbound_at` | `timezone` is the last User Timezone read from Google, used only when Google cannot be reached. `last_inbound_at` records when the 24-hour window opened |
| `google_credentials` | `user_id` (unique), `refresh_token_enc`, `access_token_enc`, `expires_at`, `scopes` | Encrypted with Fernet using `TOKEN_ENCRYPTION_KEY` |
| `messages` | `wa_message_id` (unique, nullable for outbound), `direction` (in/out), `type` (text/document), `body`, `media_id`, `status`, `reply_to_message_id` | Conversation memory and dedupe backstop |
| `pending_actions` | `action_type`, `payload` (JSONB), `expires_at`, `status` | Holds proposed changes awaiting "yes" (bulk adds, deletes, moves) |
| `courses` | `code` (e.g. CS 429), `name`, `term`, `term_start_date`?, `term_end_date`?, `instructor` | Unique per user on (`code`, `term`) unless the user chose "new course". Term dates come from the Syllabus, else the UT term table, else the user (`set_term_start`) |
| `documents` | `course_id`?, `filename`, `sha256`, `page_count`, `raw_text`, `detected_course` (JSONB) | One per Syllabus; `sha256` unique per user prevents re-ingesting the same file. `course_id` is null while the Course-match question is open (see ingestion) |
| `deadlines` | `course_id`, `document_id`?, `title`, `type` (exam/assignment/quiz/project/other), `due_at`? (timestamptz), `time_assumed`, `due_time`?, `due_end_time`? (an exam's stated end), `week_number`?, `weekday`?, `date_text`, `source_text`, `confidence`, `needs_check`, `calendar_event_id`? | Structured extraction output or manual entry (`document_id` null). `due_at` is null only while the term start is unknown (`week_number`/`weekday` kept until it is) |
| `grading_components` | `course_id`, `name`, `weight` (0–1) | The Course's one grading scheme. Weights should sum to 1.0; flag if not |
| `grading_rules` | `course_id`, `kind`, `params` (JSONB), `source_text` | Grading Rules (see "Grading calculation"). `kind` is a computed primitive or `uncomputed` (verbatim caveat in `source_text`) |
| `grading_scale` | `course_id`, `letter`, `min_percent` | Letters exactly as the Syllabus lists them (A, A−, B+ ...); unique on (`course_id`, `letter`) |
| `grades` | `course_id`, `component_id`, `label`, `score`, `max_score` | Reported by the user over chat; unique on (`component_id`, `label`), so re-reporting corrects |
| `chunks` | `document_id`, `course_id`?, `section`?, `page_start`, `content`, `embedding` (vector), `tsv` (tsvector) | HNSW index on `embedding`, GIN index on `tsv`. `tsv` is generated by Postgres from `section` and `content` (`english`). `section` is null for text under no heading (cited by its page). `course_id` is null while the Syllabus waits for the Course-match answer, so it is not searched yet |
| `agent_runs` | `user_id`, `message_id`, `kind` (agent/ingestion), `model`, `iterations`, `tool_calls` (JSONB: name, input, ok, short result, full result length, latency), `input_tokens`, `cache_read_tokens`, `cache_write_tokens`, `output_tokens`, `latency_ms`, `error` | Observability and eval data; one row per run, including fallback and failed runs and each ingestion LLM call. `input_tokens` is every input token the model read (uncached + cache read + cache write); the two cache columns are its prompt-cache share |

## Agent loop and tools

Use native LLM tool calling in a hand-written loop (no agent framework required for v1). Each tool is a typed Python function with a Pydantic input schema; the schema is converted to the LLM's tool format automatically.

### Loop

1. Read the User Timezone from the primary Google Calendar (`calendars.get('primary').timeZone`, covered by the `calendar.readonly` scope) and store it on `users.timezone`; if Google cannot be reached, use the stored value. Build the system prompt: current date and time in the User Timezone, the user's courses, today's events summary, and rules (below).
2. Add the last 20 messages as conversation history.
3. Call the LLM with all tool schemas. Execute any tool calls, append results, call again.
4. Stop on a final text reply or after 8 iterations (then reply with a graceful fallback).
5. Log the run to `agent_runs`.

### System prompt rules

- Always resolve relative dates against the provided current date and the User Timezone, and state the absolute date back to the user ("Thursday, Oct 22, 7–9pm").
- Never invent deadlines, policies, or grades. If tools return nothing, say so.
- Destructive or bulk actions go through `propose_action`, never directly.
- Cite the course and section when answering from a syllabus.
- If the user says they are in a different timezone, tell them to change their Google Calendar's timezone; the assistant picks it up on the next message.
- Keep replies short and WhatsApp-friendly: plain text, no markdown tables, at most about 8 lines.

### Tools

| Tool | Inputs | Behavior |
| --- | --- | --- |
| `list_events` | `start`, `end` | Events in range from Google Calendar; at most 25, flagged `truncated` with a note to narrow when there are more |
| `search_events` | `query`, `start`?, `end`? | Keyword search over event titles and descriptions (Calendar API `q` parameter); defaults to the next 90 days; at most 25 events, flagged `truncated` like `list_events` |
| `find_free_time` | `start`, `end`, `duration_minutes`, `earliest_hour`?, `latest_hour`? | Free slots and the Conflicts in the way, computed from `events.list` with the Busy rule (one Calendar call); flags a truncated result |
| `create_event` | `title`, `start`, `end`, `description`?, `location`? | Checks for Conflicts first (Busy events only); returns them instead of creating if any exist |
| `update_event` | `event_id`, fields to change | Moves or edits one Bot-created Event after a Conflict check; a user-owned event is refused and needs `propose_action` (`update_event`) |
| `propose_action` | `action_type`, `payload` | Validates the payload against the action type's model, snapshots the target, supersedes any open action, stores a `pending_actions` row and returns the server-written summary and yes-or-no question to show the user. The only way to delete an event (`delete_event`), move or edit a user-owned event (`update_event`: old and new times in the summary, Conflicts checked on proposal and again on execution) or add more than 3 events (`bulk_create_events`: each created as a Bot-created Event; a partial failure is recorded and reported; `add_deadlines_to_calendar`: 1 to N Deadline ids, each projected onto a Bot-created Event by the Deadline projection rule and its `calendar_event_id` written back; a Deadline already on the calendar is skipped) |
| `confirm_action` | `pending_action_id`? | Executes a pending action after the user says yes; rejects expired (15 min), settled or superseded ones, and any confirm in the run that proposed it |
| `cancel_action` | `pending_action_id`? | Marks the open pending action cancelled when the user says no |
| `get_deadlines` | `course_code`?, `start`?, `end`?, `type`? | Query `deadlines` table; at most 25, flagged `truncated` with a note to narrow when there are more |
| `add_deadline` | `course_code`, `term`?, `title`, `due`, `end`?, `type`, `on_calendar`? | Manual deadline entry; `on_calendar` creates its Calendar Event directly (projection rule), with no Pending Action |
| `update_deadline` | `deadline_id`, `title`?, `due`?, `end`?, `type`? | Fixes a Deadline. Never touches its Calendar Event; the result says the calendar copy, if any, was not changed |
| `remove_deadline` | `deadline_id` | Deletes a Deadline; same calendar note as `update_deadline` |
| `set_term_start` | `course_code`, `term_start_date`, `term_end_date`? | Answers ingestion's term-start question; resolves the Course's pending relative-date Deadlines |
| `assign_syllabus_course` | `document_id`, `choice` (existing/new) | Answers ingestion's Course-match question and finishes that Syllabus's ingestion |
| `search_syllabus` | `query`, `course_code`? | Hybrid search over `chunks` (vector plus full-text, fused by RRF; keyword only when the question cannot be embedded); returns top 5 with course code, section, page and a ready citation, or a note to say "the syllabus doesn't say". An unknown course code is an error result |
| `get_grading_scheme` | `course_code` | Components, weights, Grading Rules (plain English), Grading Scale |
| `set_grading_scheme` | `course_code`, `components[]`, `rules[]`? | Corrects or replaces the Course's grading scheme |
| `set_grading_scale` | `course_code`, `letters[]` (letter, min_percent) | Stores or corrects the Grading Scale |
| `record_grade` | `course_code`, `component`, `label`, `score`, `max_score` | Upserts on (component, label); returns the stored Grade so the reply can confirm it |
| `remove_grade` | `course_code`, `component`, `label` | Deletes a Grade entered by mistake |
| `calculate_needed_score` | `course_code`, `target` (letter or percent), `component`?, `what_ifs[]`? | Deterministic Python (see "Grading calculation"); the LLM never does the arithmetic |
| `keep_course` | `course_code` | Delays a Purge: every Course with the code whose Term end has passed gets `purge_after` = today + 30 days (User Timezone); returns each new deletion date. A code whose Courses are all still running is "not due for deletion"; an unknown code is an error result |

### Confirmation flow

Deleting events, moving events not created by the bot, and any bulk change (more than 3 events) must go through `propose_action`. The bot shows a summary and asks for "yes" or "no". On the next user message, the agent sees open pending actions in its context and calls `confirm_action` or discards them.

## Syllabus ingestion and RAG

Syllabi are short (5–15 pages), so the system uses two paths: structured extraction into tables for exact facts (dates, weights), and hybrid search over chunks for fuzzy policy questions. The agent picks the right tool for each question.

### Ingestion pipeline (runs in the worker when a PDF arrives)

Ingestion is a deterministic pipeline inside the `process_message` job (under the renewed per-user lock), not an agent run. It stores everything it can, records any open question on the stored rows, and writes its own reply. The user's answer arrives as an ordinary message, and the agent passes it to a tool (`assign_syllabus_course`, `set_term_start`, `set_grading_scale`).

1. Download the media from the WhatsApp media API; check size and page limits; compute `sha256` and reply "Already have this one" if already ingested for this user.
2. Extract text page by page with PyMuPDF, keeping font size and bold flags to detect headings. Use `pdfplumber` for pages with tables (schedules are often tables).
3. Clean text: fix hyphenated line breaks, remove repeated headers and footers, normalize whitespace.
4. Identify the course: LLM call returns `code`, `name`, `term`, `instructor`. No course code → "This doesn't look like a syllabus", nothing stored. If a Course with the same code and term exists, store the document with `course_id` null and ask "Is this for CS 429 (Fall 2026), or a new course?"; ingestion finishes when `assign_syllabus_course` answers. Otherwise create the Course without asking.
5. Determine term dates: extract if stated; otherwise use the UT term table (config: start and end of each term); otherwise ask the user (`set_term_start`), keeping relative-date Deadlines unresolved until answered.
6. Chunk and embed (below; the embedding call runs after course detection, before any transaction opens), then run structured extraction (below).
7. Reply with a server-written summary ("Found 14 deadlines for CS 429"), the grading scheme in plain English (components, weights, Grading Rules, any uncomputed rule quoted), the "Please check these" list, any open question, and a `add_deadlines_to_calendar` Pending Action for the confident Deadlines.

Unreadable input gets a short reason and stores nothing: no text layer (scanned; no OCR in v1), encrypted, over the size or page cap.

When a Syllabus joins an existing Course, its Deadlines are deduplicated against the Course's by type, due date and fuzzy title ("3 new, 11 already known"). A Course has one grading scheme: the first Syllabus with weights sets it, and a later one with different weights is reported ("Ignored a different grading scheme in this file") and not stored. There is no "replace syllabus" in v1.

### Deadline projection onto the calendar

- Assignments, quizzes, projects and other: a zero-length Free (transparent) event at `due_at`, titled "CS 429: HW3 due".
- Exams with a stated time: a Busy timed event over the stated span. If only a start is stated, the event is 1 hour long and the exam is listed under "Please check these".
- Exams without a time: an all-day Free event.
- Every projected event is a Bot-created Event. Edits to it never flow back to the Deadline.

### Structured extraction

- One LLM call with a strict JSON schema: a single forced tool call whose input schema is the Pydantic model, on `LLM_MODEL` (validated by Pydantic; retry once on validation failure). Each call is logged as an `agent_runs` row with `kind = ingestion`.
- Output: `deadlines[]` with `title`, `type`, `date_text` (verbatim), `resolved_date`, `time`?, `end_time`? (an exam's stated end), `confidence`; `grading_components[]` with `name`, `weight`; `grading_rules[]` (a primitive with its params, or `uncomputed` with the verbatim sentence); `grading_scale[]` with `letter`, `min_percent`.
- Relative dates ("Week 6, Thursday", "two weeks after spring break") are resolved in Python, not by the LLM: the LLM returns `week_number` and `weekday`, and code computes the date from `term_start_date`.
- Deadlines without a time default to 11:59 PM in the User Timezone, flagged as assumed (`time_assumed`).
- `needs_check` Deadlines are stored, listed under "Please check these" in the summary, and left out of the bulk-add until the user asks ("add those too"). A Deadline needs checking when its confidence is below 0.7, its date falls outside the term, or it is an exam with an assumed time or with only a start stated (its span is assumed).
- Validate: grading weights must sum to roughly 1.0 (stored anyway, and flagged); dates must fall within the term.

### Chunking and embedding

- Split by detected section headings (Late Work, Grading, Academic Integrity). Sections longer than about 400 tokens are split further with 50-token overlap. A heading line right after another (a bold paragraph, a two-line title) is section text, unless it looks like a title itself (all capitals, or ending in a colon); one starting in lowercase never starts a section; a run of heading lines ends at a page break. Text before the first heading is named by its page.
- Each chunk stores `course_id`, `section` (heading text), `page_start` and `content`. With no detected headings, chunk by page; such a chunk has no `section` (null) and is named "p. N" wherever a section name is shown or embedded. Token counts are approximated by words (no tokenizer dependency).
- Embed `"<course code> — <section>: <content>"` so the course and section name influence retrieval: Voyage `voyage-3.5-lite`, `input_type` `document`, 1024 dimensions, batches of 128, into `chunks.embedding` (`vector(1024)`, HNSW index with `vector_cosine_ops`). `EMBEDDING_DIM` must equal the column size (startup fails otherwise).
- Embedding never fails ingestion: if Voyage fails (or `VOYAGE_API_KEY` is blank) the chunks are stored with a null embedding, the run is logged (error, chunk count, latency), and those chunks are found by keyword search only. No backfill in v1.
- Store the `tsvector` of the section and content for keyword search.

### Retrieval (`search_syllabus`)

1. Filter chunks by `user_id` and, if given, `course_id`.
2. Run vector search (top 20 by cosine distance) and full-text search (top 20 by `ts_rank`) in parallel: the full-text query runs on its own database session while the question is embedded (`input_type` `query`), and the vector query then runs on another. Vector search takes only chunks with an embedding at least 0.3 cosine-similar to the question (`MIN_SIMILARITY`), so an unrelated question finds nothing. Full-text search takes the chunks with every word of the question (`plainto_tsquery`), and only when none has them all, those with any of them (the same lexemes joined with OR), so "late penalty" still finds a section that never says "penalty". If the question cannot be embedded, the search is full-text only.
3. Merge with reciprocal rank fusion (`score = sum(1 / (60 + rank))`, rank from 1; ties keep the order first seen, reading the vector then the full-text ranking rank by rank); return the top 5. When both sides find nothing, the result carries a note to say "the syllabus doesn't say".
4. Each result includes the course code, section name and page so the agent can cite them ("CS 429 syllabus, Late Work (p. 3)").
5. Optional later improvement: add a reranker and measure whether it helps (see evals).

## Grading calculation

A Course has one grading scheme: Grading Components with weights, Grading Rules, and a Grading Scale. All of the math is Python.

### Grading Rules

Computed primitives, any number per Course:

| Primitive | Params | Example |
| --- | --- | --- |
| `drop_lowest` | `component`, `n` | Drop the 2 lowest quizzes |
| `keep_best` | `component`, `n` | Best 10 of 12 homeworks |
| `replace_lowest` | `source` (component), `targets` (the Grades of one component, or a list of components), `only_if_higher` | The final replaces the lowest midterm (if higher, or always) |
| `cap` | `component` or course, `max_percent` | Homework capped at 100% |
| `bonus` | `points`, `cap` | Up to 3% extra credit |
| `minimum` | `component`, `percent`, `consequence` (fail, or a letter cap) | At least 60% on the final to pass |

Anything else is stored as `uncomputed` with its verbatim sentence, and every calculator answer for that Course ends with "Note: this course also has a rule I can't compute: '…'". A new primitive later means a model, one scorer step and its tests.

### The scorer and the solver

- **Scorer:** takes the Course's components, rules, Grades and What-ifs and returns the course percent. A component's score is the mean percent of its Grades after its rules apply (a drop applies only once more Grades exist than it drops). A component with some Grades counts at its current average. A component with none is "remaining".
- **Solver:** every primitive can only help as a score rises, so the course percent never falls as the unknown score rises. `calculate_needed_score` binary-searches, to 0.1%, one uniform percent across the remaining weight. If a component is named ("on the final"), only that component is solved, and the others count at their current averages, or as remaining if they have no Grades. What-ifs fix specific scores and are never stored.
- **Answer:** the needed percent; "not reachable" above 100%; "already secured" at 0% or below. It says so when the weights do not sum to 100%. It asks for a letter's cutoff (`set_grading_scale`) when the Grading Scale lacks it, and never assumes one.

## Housekeeping jobs and the 24-hour rule

There is no scheduler process and no proactive messaging: no morning digest, no deadline reminders, no re-link nudges. WhatsApp charges for template messages sent outside the 24-hour window, and this project is meant to cost nothing to run. The user asks ("what's due this week?") and the bot answers.

### Cron jobs (arq, inside the worker)

| Job | Schedule | Logic |
| --- | --- | --- |
| Stranded-message sweep | Every 30 min | Re-enqueue messages stuck in `received` or stale `processing` (exists since #15) |
| Pending action cleanup | Every 15 min | Expire `pending_actions` older than 15 minutes |
| Past-term purge | Daily | Delete a Course's data 14 days after its term ends (ADR 0001). Nothing is sent; from the day after Term end to the Purge date, the user's agent replies carry a fixed warning line per Course, at most once a day (`purge_warned_on`), and the user can say "keep" |

A revoked or expired Google token is handled when the user next messages: the reply says so and carries a fresh re-link URL.

### WhatsApp 24-hour rule

Free-form messages can only be sent within 24 hours of the user's last inbound message. Every reply the bot sends answers an inbound message, so it is always inside the window and free. No templates are created or sent. If proactive messages are ever wanted, they would need approved templates, which Meta charges for outside the window; that would be a new decision.

## Repo structure, config, and deployment

### Layout

```
course-assistant/
  app/
    api/            # FastAPI routes: webhook.py, auth.py, health.py
    agent/          # loop.py, prompts.py, tools/ (calendar.py, syllabus.py, grades.py, actions.py)
    ingestion/      # pdf.py, extract.py, chunk.py, embed.py
    integrations/   # whatsapp.py, google_calendar.py, llm.py
    jobs/           # worker tasks: process_message.py
    db/             # models.py, session.py, crud.py
    core/           # config.py (pydantic-settings), security.py, logging.py, dates.py
  migrations/       # Alembic
  evals/            # datasets/, tool_calls/ (python -m evals.tool_calls), extraction/ (python -m evals.extraction; labels in private/datasets/), run_rag_evals.py; make evals runs them all
  tests/            # unit/ and integration/
  docker-compose.yml
  Dockerfile
  .env.example
  README.md
  DECISIONS.md
```

### Environment variables

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | Postgres connection |
| `REDIS_URL` | Redis connection |
| `WHATSAPP_ACCESS_TOKEN` | Send API and media download |
| `WHATSAPP_PHONE_NUMBER_ID` | Sender number; also used to validate inbound payloads |
| `WHATSAPP_APP_SECRET` | Webhook signature verification |
| `WHATSAPP_VERIFY_TOKEN` | Webhook setup handshake |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI` | Calendar OAuth |
| `ANTHROPIC_API_KEY`, `LLM_MODEL` | Agent and extraction |
| `VOYAGE_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_DIM` | Chunk embeddings (`voyage-3.5-lite`, 1024). The key is optional: blank means keyword-only syllabus search |
| `TOKEN_ENCRYPTION_KEY` | Fernet key for stored Google tokens |
| `LINK_SIGNING_SECRET` | Signs one-time account-link URLs |
| `PUBLIC_BASE_URL` | Used to build OAuth and link URLs |
| `DEFAULT_TIMEZONE` | `America/Chicago`; used only when Google cannot be reached and no User Timezone has been stored yet |

### Deployment

- One Docker image; `api` and `worker` are the same image with different start commands.
- Local development: `docker-compose up` plus a tunnel for the webhook URL.
- Production (free): run the same `docker-compose` stack on the owner's PC and publish the `api` port with a tunnel that gives a **stable** HTTPS URL, such as Tailscale Funnel (free on the personal plan). The URL goes into `PUBLIC_BASE_URL`, the Meta webhook setting and the Google redirect URI, so it must not change between restarts. Quick tunnels with random URLs (trycloudflare, ngrok without a reserved domain) are fine for a one-off test but would need both settings updated on every restart. Run `alembic upgrade head` on start.
- Keep the PC awake with Docker and the tunnel set to start at login. Postgres data lives in the `pgdata` volume; back it up, since there is no managed database.
- While the PC is off nothing is received. Meta retries failed webhook deliveries for a while, and the sweep (#15) picks up anything stranded, but a reply sent more than 24 hours after the user's message is refused by WhatsApp (no templates), so a long outage can lose replies. Acceptable for a single-owner project.
- If the project later needs an always-on host, a paid host (Fly.io, Railway) or an Oracle Cloud Always Free VM runs the same compose file.
- Google OAuth app stays in "testing" mode with the developer and a few friends added as test users.
- Scopes: `https://www.googleapis.com/auth/calendar.events` and `calendar.readonly` only.

## Milestones

Four milestones of about a week each. Do not start a milestone until the previous one meets its acceptance criteria.

### Milestone 1: Deployed echo bot and account linking

- [ ] Repo scaffold, Dockerfile, docker-compose, config, logging, CI (lint, type-check, test)
- [ ] Postgres models and first Alembic migration; Redis queue and worker
- [ ] `GET` and `POST /webhook` with signature verification, dedupe, and fast ack
- [ ] Worker echoes the message back via the send API
- [ ] Google OAuth link flow with encrypted token storage
- [ ] Deployed to a public HTTPS URL

Accept when: a real WhatsApp message gets an echo reply from the deployed app; replaying the same webhook payload produces no second reply; a payload with a bad signature gets `401`; the Google account links successfully.

### Milestone 2: Agent and calendar tools

- [ ] Agent loop with conversation memory and `agent_runs` logging
- [ ] Calendar tools: `list_events`, `find_free_time`, `create_event`, `update_event`
- [ ] `propose_action` and `confirm_action` flow
- [ ] `core/dates.py` with timezone-aware relative date handling and unit tests

Accept when: "add X Thursday 7–9pm", "what's on tomorrow?", "move X to Friday", and "find me 2 free hours this weekend", "when's my dentist appointment?", and "am I free Friday after 3?" work end to end; a conflicting create returns the conflict instead of double-booking; deletes require "yes".

### Milestone 3: Syllabus ingestion, RAG, grades

Three vertical slices, in order:

- [ ] **A. Syllabus to Deadlines:** PDF download, parsing, cleaning, course detection and the Course-match question; UT term table and `set_term_start`; structured extraction with relative-date resolution, validation, dedupe and grading-scheme storage; `add_deadlines_to_calendar` proposal; `get_deadlines`, `add_deadline`, `update_deadline`, `remove_deadline`
- [ ] **B. Syllabus Q&A:** chunking, Voyage embedding, hybrid search with RRF, `search_syllabus` with citations
- [ ] **C. Grades:** Grading Rules primitives, scorer and solver, `get_grading_scheme`, `set_grading_scheme`, `set_grading_scale`, `record_grade`, `remove_grade`, `calculate_needed_score`

Accept when: sending a real syllabus PDF yields an accurate deadline summary and calendar events after "yes"; policy questions return cited answers; the grade calculator matches hand-computed results.

### Milestone 4: Housekeeping, evals, polish

- [ ] Cron housekeeping jobs (pending-action expiry, past-term purge)
- [ ] Eval datasets and scripts (next section) with results written to `evals/results/`
- [ ] README with architecture diagram, setup steps, eval results, and a demo video link

Accept when: expired pending actions and past-term data are cleaned up without double runs; all eval scripts run with one command and produce a results table.

## Testing and evals

Tests prove the code works; evals measure how well the AI parts work and produce the numbers for the README and resume. Report real measured numbers only.

### Tests

- Unit: signature verification (valid, invalid, missing), dedupe (Redis hit, Postgres conflict), date resolution (relative dates, DST changes, end-of-term edges), grade math (table-driven, hand-computed: final replaces the lowest midterm if higher; final replaces the lowest exam always; drop the 2 lowest of 12 quizzes; and each other primitive), RRF merging.
- Integration: webhook → queue → worker → send, with WhatsApp, Google, and LLM APIs mocked.
- Fixtures: sample webhook payloads (text, document, status update, duplicate) saved under `tests/fixtures/`.

### Evals

Follow [ADR 0002](adr/0002-eval-protocol.md). Use the Dev Set for tuning and the locked Test Set for published numbers and acceptance decisions.

- `make evals` runs everyday checks on the Dev Set at k=1.
- `make evals-report` runs the Test Set with baselines at production temperature, repeating tool calls k=5 times and extraction k=3 times. Report n, k, 95% confidence intervals and tool-call pass^k.
- `make evals-ablations` runs separate Dev Set experiments at k=3.

| Eval | Dataset | Metric |
| --- | --- | --- |
| Tool-call accuracy | 109 Dev Set messages and about 150 Test Set messages with expected calls and key arguments (JSONL) | Correct tool, correct arguments, exact-call match, Harmful Action rate and full-loop outcome correctness with a fake calendar |
| Deadline extraction | Five Dev Set syllabi and ten randomly sampled Test Set syllabi with owner-approved labels | Precision, recall and date-exact match, pooled and averaged per syllabus |
| Grading extraction | Same syllabi, hand-labeled weights | % of courses with all weights correct |
| Syllabus Q&A | About 50 questions with reference answers and source sections | Compare retrieval hit rate at 5 for hybrid, vector-only and keyword-only search. Judge answer correctness (correct, partial or wrong) for hybrid only. |
| Latency and cost | The tool-call runs (agent) and extraction runs (ingestion), reported apart | Median and p95 latency, tokens and dollars per message; dollars from a per-model price table (uncached input, cache read, cache write, output) |

Set `EVAL_JUDGE_MODEL` to a different model from `LLM_MODEL`, with a different default. The owner grades about 60 answers blind to the judge's verdicts. Use 20 grades to tune the judge and 40 to measure agreement. Require weighted Cohen's κ ≥ 0.7 and no owner-rated wrong answer judged correct. Revalidate after model or prompt changes and report κ with Q&A results.

Read invented data from `evals/datasets/` and syllabus-derived data from gitignored `private/datasets/`. Use the other evals' `agent_runs` rows in the eval database for latency and cost. Write dated JSON and Markdown summaries to `evals/results/` with the split and variant.

## Constraints, risks, and non-goals

### Constraints

- Security: verify every webhook; encrypt OAuth tokens at rest; scope every database query by `user_id`; never log message bodies or tokens at info level.
- Cost: no proactive messages or templates (WhatsApp charges for them outside the 24-hour window); per-user rate limit; cap agent iterations at 8; cap PDF size and pages.
- Correctness: the LLM never does arithmetic or date math; Python does.

### Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Wrong dates from relative syllabus wording | Python date resolution, confidence scores, user confirmation before calendar writes |
| Duplicate or racing webhook deliveries | Two-layer dedupe, per-user lock, status machine on `messages` |
| Google token expiry or revocation | Detected when the user next messages; the reply carries a re-link URL |
| Scope creep | Stretch goals only after milestone 4 passes |

### Non-goals for v1

- Proactive messages: morning digests, deadline reminders, WhatsApp templates
- iMessage or SMS support
- Multi-user group chats
- A web dashboard (only the OAuth pages)
- Gmail scanning and voice notes (stretch goals: Gmail announcements, Whisper transcription)
- Agent frameworks (LangGraph and similar); revisit only if the hand-written loop becomes limiting
