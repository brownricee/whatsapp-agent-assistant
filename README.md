# WhatsApp Agent Assistant

A WhatsApp-based AI agent that manages a college student's calendar and coursework. Text it in plain English: it reads and writes your Google Calendar, ingests course syllabi sent as PDFs, answers policy questions with citations, and tracks deadlines and grades. It only replies to your messages and never sends reminders or digests, so it costs nothing in WhatsApp fees.

> **Mode:** Test Mode. v1 serves a single owner (one allowlisted phone number, one linked Google account) to keep LLM spend bounded. Multi-user access comes later.

This is a portfolio project meant to show production backend skills, not an LLM wrapper: signed webhooks, exactly-once processing, a queue-backed worker, hybrid retrieval, deterministic math, tests, observability and measured evals.

## What it does

- "Add CS 429 study session Thursday 7–9pm" checks for conflicts, creates the event and confirms.
- "What's on my calendar tomorrow?", "Am I free Friday after 3?", "When's my dentist appointment?"
- "Move my gym block to tomorrow morning" proposes a change and applies it after you say yes.
- Send `CS429_syllabus.pdf` and the bot reports "Found 14 deadlines for CS 429. Add them all to your calendar?" and bulk-creates events after "yes".
- "What's the late policy for CS 429?" is answered from the syllabus, citing the section.
- "I got 90% on midterm 1 and 2, what do I need for an A?" is computed in Python from the stored grading scale and your reported scores.
- "What's due this week?" lists upcoming deadlines on request. There are no automatic reminders or digests.

## Architecture

Four processes run in docker-compose: `api`, `worker`, `postgres`, `redis`. The API never calls the LLM; it only validates, dedupes, stores and enqueues.

```mermaid
flowchart LR
    user(["WhatsApp user"])
    meta["Meta WhatsApp Cloud API"]
    google["Google Calendar API<br/>and OAuth"]
    anthropic["Anthropic Claude<br/>tool calling"]
    voyage["Voyage AI<br/>embeddings"]

    subgraph compose["docker compose"]
        api["api<br/>FastAPI"]
        worker["worker<br/>arq"]
        redis[("redis<br/>queue, dedupe keys, user locks")]
        postgres[("postgres + pgvector<br/>messages, courses, chunks")]
    end

    user -->|"message or PDF"| meta
    meta -->|"POST /webhook (signed)"| api
    api -->|"verify, dedupe, store raw message"| postgres
    api -->|"enqueue, dedupe key"| redis
    api -->|"OAuth link and callback"| google
    redis -->|"job"| worker
    worker <-->|"history, courses, deadlines, grades, chunks"| postgres
    worker -->|"agent loop (at most 8 tool iterations)"| anthropic
    worker -->|"embed chunks and questions"| voyage
    worker -->|"read and write events"| google
    worker -->|"reply, download PDFs"| meta
    meta -->|"reply"| user
```

The worker also runs two arq crons: every 15 minutes it marks dead Pending Actions `expired`, and daily it Purges Courses that are due.

### Key design points

- **Exactly-once processing.** HMAC signature check on the raw body, a Redis fast-path dedupe key, a unique constraint in Postgres as the durable backstop, a message status machine (`received → processing → replied | failed`) and a per-user lock.
- **Agent loop.** A hand-written loop over native tool calling, with typed tools (Pydantic schemas). The LLM never does arithmetic or date math; Python does.
- **Calendar tools.** The agent calls typed tools: `list_events`, `search_events`, `find_free_time`, `create_event` (with a conflict check against Busy events) and `update_event` (moves and edits of Bot-created events). Calendar access goes through one `UserCalendar` module, and the user's timezone syncs from Google Calendar.
- **Confirmation flow.** Deletes, moves of user-owned events and bulk changes (more than 3 events) go through a single open Pending Action that the user confirms with "yes".
- **Syllabus ingestion.** Structured extraction (deadlines, grading components, grading scale) plus hybrid retrieval (vector + full-text, merged with reciprocal rank fusion) for policy questions.
- **Past-term purge.** A Course's data is deleted 14 days after its term ends. Replies warn about a due Course at most once a day, and "keep CS 429" pushes the Purge back 30 days. There is no archive and the Google Calendar is never touched ([ADR 0001](docs/adr/0001-purge-past-term-data.md)).
- **Private syllabus data.** Syllabus PDFs, the labels taken from them and the Q&A questions live in the gitignored `private/` folder, never on GitHub. Only invented data and aggregate results are committed.
- **WhatsApp 24-hour rule.** The bot only replies to inbound messages, so every send is free-form inside the window and no paid templates are used.

## Tech stack

| Layer | Choice |
| --- | --- |
| Language | Python 3.12, typed (`ruff`, `mypy`) |
| Web | FastAPI + Uvicorn |
| Messaging | WhatsApp Cloud API (Meta) |
| Queue | Redis + arq |
| Database | PostgreSQL 16 + pgvector |
| ORM / migrations | SQLAlchemy 2.0 + Alembic |
| LLM | Anthropic Claude API, native tool calling (model set in config) |
| Embeddings | Voyage AI (`voyage-3.5-lite`, 1024 dimensions; optional, without a key search is keyword-only) |
| PDF parsing | PyMuPDF, with `pdfplumber` for tables |
| Calendar | Google Calendar API v3, OAuth 2.0 offline access, primary calendar only |
| Scheduling | arq cron jobs in the worker (housekeeping only) |
| Dates | `dateparser` + explicit timezones (default `America/Chicago`) |
| Containers | Docker + docker-compose |
| Deploy | Own PC with docker-compose + Tailscale Funnel (free); a paid host is optional |
| Testing / CI | pytest, pytest-asyncio, respx; GitHub Actions (lint, types, tests) |

## Milestones

Progress is tracked in [GitHub Issues](https://github.com/brownricee/whatsapp-agent-assistant/issues).

1. Deployed bot and Google account linking
2. Agent loop and calendar tools, pending actions
3. Syllabus ingestion, RAG, grades
4. Housekeeping jobs, evals, polish

## Repo layout

```
app/
  api/            # webhook, auth, health routes
  agent/          # loop, prompt, tools, pending actions
  core/           # config, signature, token cipher, dates, logging
  db/             # models
  integrations/   # whatsapp, google calendar and oauth
  intake.py       # inbound message intake
  worker.py       # arq worker, with the housekeeping crons
  purge.py        # daily Purge of past-term Courses
migrations/       # Alembic
evals/            # eval runners and scorers, invented datasets, committed result summaries
private/          # gitignored: syllabus PDFs, syllabus-derived datasets, per-item eval detail
scripts/          # acceptance check
tests/            # unit and integration
docs/             # spec, glossary, ADRs
```

## Configuration

All config comes from environment variables; [.env.example](.env.example) lists every one. Required variables must be filled in or the app refuses to start. Never commit secrets. Key variables: `DATABASE_URL`, `REDIS_URL`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_APP_SECRET`, `WHATSAPP_VERIFY_TOKEN`, `OWNER_WA_PHONE`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`, `ANTHROPIC_API_KEY`, `LLM_MODEL`, `VOYAGE_API_KEY` (optional), `EMBEDDING_MODEL`, `EMBEDDING_DIM`, `TOKEN_ENCRYPTION_KEY`, `LINK_SIGNING_SECRET`, `PUBLIC_BASE_URL`, `DEFAULT_TIMEZONE`, `RATE_LIMIT_MESSAGES`, `RATE_LIMIT_WINDOW_SECONDS`.

## Setup

You need Git and Docker Desktop (Compose v2). Everything below runs from a fresh clone.

1. Clone the repo and copy the config template:

   ```
   git clone https://github.com/brownricee/whatsapp-agent-assistant.git
   cd whatsapp-agent-assistant
   cp .env.example .env        # Windows cmd: copy .env.example .env
   ```

2. Fill in `.env`. Every variable without a default must be non-blank or the api and worker refuse to start and name the missing one. Generate the two secrets this app owns with the images you are about to build, so no local Python is needed:

   ```
   docker compose build
   docker compose run --rm --no-deps api python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"   # TOKEN_ENCRYPTION_KEY
   docker compose run --rm --no-deps api python -c "import secrets; print(secrets.token_urlsafe(48))"                                  # LINK_SIGNING_SECRET
   ```

   The WhatsApp, Google and Anthropic values come from their consoles; [Deploying on your own PC](#deploying-on-your-own-pc-free) lists where each goes. To only see the stack boot, any non-blank placeholder works for those.

3. Start the stack:

   ```
   docker compose up -d --build   # api, worker, postgres, redis; migrations run on every api start
   ```

   Check `http://localhost:8000/healthz`. Messages need a public HTTPS URL for Meta's webhook, which the deploy section sets up.

4. Stop it with `docker compose down`. Your data stays in the `pgdata` volume; `docker compose down -v` deletes it.

Without Docker, for development and tests:

```
python -m venv .venv && .venv/bin/pip install -e ".[dev]"   # Windows: .venv\Scripts\pip
ruff check . && ruff format --check . && mypy && pytest
```

Tests that need real Postgres and Redis are marked `services`. They skip when the services are unreachable and fail when `CI=true`. To run them locally, start both (`docker compose up postgres redis`) and point `DATABASE_URL` and `REDIS_URL` at them.

## Deploying on your own PC (free)

The same compose stack runs on the owner's PC, published through Tailscale Funnel (a stable free HTTPS URL). Secrets live only in `.env`, which is never committed.

1. Install Docker Desktop (WSL 2) and turn on "Start Docker Desktop when you sign in".
2. Install Tailscale, log in, enable MagicDNS and HTTPS certificates in the admin console, then run `tailscale funnel --bg 8000`. The config persists across reboots; check it with `tailscale funnel status`. Set the PC's sleep timeout to Never.
3. `cp .env.example .env` and fill it in. `PUBLIC_BASE_URL` is the Funnel URL; `GOOGLE_REDIRECT_URI` is `<url>/auth/google/callback`. Generate `TOKEN_ENCRYPTION_KEY` and `LINK_SIGNING_SECRET` with the commands in `.env.example`.
4. `docker compose up -d --build`. Migrations run on every api start, and all services restart automatically (`restart: unless-stopped`). Check `https://<your-url>/healthz`.
5. Meta: WhatsApp > Configuration, callback URL `<url>/webhook`, verify token = `WHATSAPP_VERIFY_TOKEN`, subscribe to `messages`.
6. Google Cloud: enable the Calendar API, keep the consent screen in Testing with the owner as a test user, create a Web client with redirect URI `<url>/auth/google/callback`.

The PC must be on. Messages sent while it is off are received late (Meta retries and the sweep recovers them), and WhatsApp refuses a reply sent more than 24 hours after the user's message.

### Backing up Postgres

```
docker compose exec -T postgres pg_dump -U course course > backup-$(date +%F).sql
```

Restore into a fresh stack with `docker compose exec -T postgres psql -U course course < backup.sql`. The data lives in the `pgdata` Docker volume, so `docker compose down` keeps it but `docker compose down -v` deletes it.

Small implementation decisions are recorded in [DECISIONS.md](DECISIONS.md).

## Testing and evals

- **Tests** run against the app's HTTP boundary with real Postgres and Redis and only external APIs mocked. CI runs lint, type checks and tests, and never calls paid APIs.
- **Evals** measure tool-call accuracy, deadline and grading extraction, syllabus Q&A retrieval (hybrid vs vector-only vs keyword-only) and latency and cost. They call the paid APIs (the 2026-12-21 Test Set report cost $7.34), so they are manual and never run in CI. Each eval is a runner (real API calls) plus a pure scorer (unit-tested), and runs on its own `course_assistant_eval` database that is rebuilt every run, so your real data is never touched.

```
make evals          # Dev Set at k=1; needs GNU make, Docker and ANTHROPIC_API_KEY in .env
make evals-report                 # Locked Test Set, tool calls k=5 and extraction k=3
make evals-report EVAL_SPLIT=dev  # Paid verification on the Dev Set at the same k
make evals-ablations              # Dev Set only, k=3, including production controls
```

Reports compare production with Haiku and a model-free baseline for each task. The keyword router predicts a tool name with empty arguments and leaves state unchanged. The regex extractor pairs assessment words and dates on the same line and looks for percentages under grading headings. Each variant writes separate results. Preflight checks both paid variants together against the cost cap in `evals/config.py`. Dev reports require `private/datasets/extraction.json` and all listed PDFs in `private/fixtures/syllabi/`. Only Test Set reports accept `EVAL_COMPARE`.

Ablations require the same private files as a Dev report. The cost cap covers all four variants and both production controls together. The table in `evals/results/ablations/YYYY-MM-DD/ablations.md` compares each variant with production on the same items. `no-history` and `no-pending` use only items with that context. `no-rules` keeps the dynamic system context. `no-term-dating` asks for calendar dates without term or week fields and disables term lookup and week dating.

The Q&A eval also needs `VOYAGE_API_KEY`. During `make evals`, extraction and Q&A read private syllabus data and skip, successfully, when it is absent. The protocol is in [ADR 0002](docs/adr/0002-eval-protocol.md).

> **Back up `private/` yourself.** Syllabus PDFs, their labels and the Q&A questions are gitignored, so git does not keep them.

### Latest eval results

**Tool calls and extraction are Test Set numbers**: inputs locked before either model ran on them, run once on 2026-12-21 with `claude-sonnet-5-5` at the production temperature. The extraction labels were corrected once after locking: a [dated erratum](evals/results/extraction-2026-12-21-test-erratum.md) added 23 Deadlines to one syllabus after the regex baseline and an AI labeller had run, but before Sonnet or Haiku did. This run is also the baseline for #61. Each cell gives the rate and its 95% interval, over items for tool calls and bootstrapped over syllabi for extraction.

**Tool calls** (n = 166 messages, k = 5 runs each; [full results](evals/results/tool_calls-2026-12-21-test.md))

| Metric | Production | Haiku | Keyword router (no model) |
| --- | --- | --- | --- |
| Exact call (right call, no unexpected change) | 85.3% [79.1, 89.9] | 82.4% [75.9, 87.4] | 7.8% [4.6, 12.9] |
| Exact call in all 5 runs | 82.5% [76.0, 87.6] | 77.1% [70.1, 82.8] | 7.8% [4.6, 12.9] |
| Harmful Action (an unexpected change; lower is better) | 9.3% [5.7, 14.7] | 10.5% [6.7, 16.1] | 27.1% [20.9, 34.3] |
| Outcome (the stored end state is right) | 96.7% [92.8, 98.6] | 93.6% [88.8, 96.4] | 53.0% [45.4, 60.5] |

**The Harmful Action rate overstates harm, and exact call is understated with it.** 71 of the 77 flagged production runs are scorer errors. In 61, the message asked for two things ("show today's calendar first then add ...") and the agent did both at once, but the scorer expects only the first. The same thing accounts for 55 of Haiku's 87 flagged runs. In the other 10, the event was right under an equivalent title ("CS homework" for "CS HW"). The scores stand as measured, because the scorer is not changed after seeing Test Set results.

**Deadline and grading extraction** (n = 10 syllabi with 129 labelled Deadlines, k = 3 runs each; [full results](evals/results/extraction-2026-12-21-test.md))

| Metric | Production | Haiku | Regex (no model) |
| --- | --- | --- | --- |
| Deadline precision, pooled | 64.8% [45.5, 77.5] | 53.0% [40.6, 65.1] | 12.5% [0.0, 44.4] |
| Deadline recall, pooled | 44.2% [21.5, 69.1] | 42.9% [24.9, 61.0] | 1.6% [0.0, 4.8] |
| Deadline precision, mean per syllabus* | 67.7% [48.1, 86.5] | 58.3% [36.3, 78.8] | 12.5% [0.0, 40.0] |
| Deadline recall, mean per syllabus* | 49.5% [29.2, 70.5] | 47.3% [26.7, 68.2] | 1.1% [0.0, 3.6] |
| Grading weights all correct | 90.0% [70.0, 100.0] | 86.7% [66.7, 100.0] | 10.0% [0.0, 30.0] |

\* Over the syllabi where the rate is defined. One syllabus has no Deadlines, so production's means are over 9.

Recall is low mainly because of recurring work. Of 216 missed Deadlines over the 3 runs, 123 belong to two quiz series. One (69 misses, the 23 added by the erratum) is stated only as a rule about every class. The other (54 misses) is listed week by week, with the due weekday given separately, and the model did not work out the dates. Another 74 have an extracted Deadline on the same day that did not match on title or type. All 171 matched Deadlines had the exact day, but the scorer only matches within one day, so that says little about dates it missed.

**Failure categories** (production, one per failed item or syllabus per run, confirmed by the owner; categories with no failures are left out)

| Category | Tool calls | Extraction |
| --- | ---: | ---: |
| Failed runs | 123 of 830 | 24 of 30 |
| `scorer-error` | 71 | 0 |
| `ask-vs-act` | 35 | 0 |
| `wrong-tool` | 10 | 0 |
| `entity-resolution` | 7 | 0 |
| `extraction-miss` | 0 | 24 |

**Latency and cost** (production, from the same run: 830 agent messages and 30 syllabus ingestions; [full results](evals/results/latency_cost-2026-12-22.md)). The whole report cost $7.34.

| Metric | Agent message | Syllabus ingestion |
| --- | --- | --- |
| Latency, median / p95 | 2.8 s / 5.2 s | 16.6 s / 25.8 s |
| Tokens, median / p95 | 26,410 / 40,244 | 19,111 / 23,003 |
| Dollars, median / p95 | $0.0057 / $0.0106 | $0.0562 / $0.0796 |

**Ablations.** What the prompt rules, conversation history, Pending Action context and term dating each contribute is measured on the Dev Set, in the [ablation table](evals/results/ablations/2026-12-20/ablations.md).

#### Syllabus Q&A (Dev Set only)

There are no Test Set questions yet, so these are **not Test Set results**: 50 private questions from the five Dev Set syllabi, k = 1 ([full results](evals/results/qa-2026-12-21.md)). A hit at 5 means one of the top 5 results is in the section (or page) that holds the answer.

| Search mode | Hit rate at 5 [95% CI] |
| --- | --- |
| Hybrid (vector + keyword, RRF) | 96.0% (48/50) [86.5, 98.9] |
| Vector only | 100.0% (50/50) [92.9, 100.0] |
| Keyword only | 94.0% (47/50) [83.8, 97.9] |

`claude-opus-5-5` judged 96.0% (48/50) [86.5, 98.9] of the agent's hybrid answers correct, with 1 partial and 1 wrong. **Judge agreement: linear weighted Cohen's κ = 0.820 on 40 answers** (1.000 on an earlier run with the same inputs), above the 0.7 bar. This is weak evidence: the reference grades came from another Claude Opus session, not a person, and only 3 of the 40 were partial or wrong ([DECISIONS.md](DECISIONS.md)).

#### Limitations

AI drafted 153 of the 166 tool-call messages (Codex) and all the syllabus labels (Claude), and the owner reviewed them. The owner wrote the other 13 messages. The syllabi all come from one university, and n = 10 is small, so the extraction intervals are wide. The calendar is one fake, in-memory one. Some reference Deadlines are disputed: for example, ten weekly reflections in one syllabus could be due on the Wednesday it lists or the following Friday, and a wrong label can move the scores either way. No second person has labelled the syllabi, so human agreement is unmeasured. An AI labeller matched only 7 of the 21 reference Deadlines on two of them (33.3% [18.8, 80.0]).

## Demo

https://github.com/user-attachments/assets/167419a1-a39f-49e3-ace2-a36c16ebb1d9

## Docs

- [Build spec](docs/SPEC.md): full design and milestones
- [Glossary](docs/GLOSSARY.md): the project's domain language
- [ADRs](docs/adr/): recorded architectural decisions
- [Agent setup](docs/agents/): issue tracker, triage labels, domain-doc conventions

## Non-goals (v1)

Other messaging channels, group chats, a web dashboard, OCR for scanned PDFs, multiple calendars, Gmail scanning, voice notes, agent frameworks.
