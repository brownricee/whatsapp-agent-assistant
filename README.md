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

```
WhatsApp user
     │  message / PDF
     ▼
Meta Cloud API ──POST /webhook──▶  api (FastAPI)
                                     │ verify signature · dedupe · store raw message
                                     ▼
                                   Redis (arq queue, dedupe keys, user locks)
                                     ▼
                                   worker ── load history + prefs ──▶ Postgres (+pgvector)
                                     │  PDF? → syllabus ingestion
                                     │  agent loop (≤ 8 tool iterations)
                                     ├──▶ Anthropic Claude (tool calling)
                                     ├──▶ Google Calendar API
                                     └──▶ WhatsApp send API ──▶ user

```

### Key design points

- **Exactly-once processing.** HMAC signature check on the raw body, a Redis fast-path dedupe key, a unique constraint in Postgres as the durable backstop, a message status machine (`received → processing → replied | failed`) and a per-user lock.
- **Agent loop.** A hand-written loop over native tool calling, with typed tools (Pydantic schemas). The LLM never does arithmetic or date math; Python does.
- **Calendar tools.** The agent calls typed tools: `list_events`, `search_events`, `find_free_time`, `create_event` (with a conflict check against Busy events) and `update_event` (moves and edits of Bot-created events). Calendar access goes through one `UserCalendar` module, and the user's timezone syncs from Google Calendar.
- **Confirmation flow.** Deletes, moves of user-owned events and bulk changes (more than 3 events) go through a single open Pending Action that the user confirms with "yes".
- **Syllabus ingestion.** Structured extraction (deadlines, grading components, grading scale) plus hybrid retrieval (vector + full-text, merged with reciprocal rank fusion) for policy questions.
- **Past-term purge.** A Course's data is deleted 14 days after its term ends. There is no archive ([ADR 0001](docs/adr/0001-purge-past-term-data.md)).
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
| Embeddings | Hosted API or `sentence-transformers` (dimension set in config) |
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
  worker.py       # arq worker
migrations/       # Alembic
scripts/          # acceptance check
tests/            # unit and integration
docs/             # spec, glossary, ADRs
```

## Configuration

All config comes from environment variables; [.env.example](.env.example) lists every one. Required variables must be filled in or the app refuses to start. Never commit secrets. Key variables: `DATABASE_URL`, `REDIS_URL`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_APP_SECRET`, `WHATSAPP_VERIFY_TOKEN`, `OWNER_WA_PHONE`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`, `ANTHROPIC_API_KEY`, `LLM_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIM`, `TOKEN_ENCRYPTION_KEY`, `LINK_SIGNING_SECRET`, `PUBLIC_BASE_URL`, `DEFAULT_TIMEZONE`, `RATE_LIMIT_MESSAGES`, `RATE_LIMIT_WINDOW_SECONDS`.

## Running locally

```
cp .env.example .env        # fill in the values; never commit .env
docker compose up --build   # api + postgres + redis; GET http://localhost:8000/healthz
```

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
- **Evals** (`make evals` on the Dev Set, `make evals-report` on the Test Set at full k; manual, capped at an estimated cost in `evals/config.py`) measure tool-call accuracy, deadline and grading extraction, syllabus Q&A retrieval (hybrid vs vector-only vs keyword-only), and latency and cost. Only real measured numbers are reported; results will be reported here once they exist.

## Docs

- [Build spec](docs/SPEC.md): full design and milestones
- [Glossary](docs/GLOSSARY.md): the project's domain language
- [ADRs](docs/adr/): recorded architectural decisions
- [Agent setup](docs/agents/): issue tracker, triage labels, domain-doc conventions

## Non-goals (v1)

Other messaging channels, group chats, a web dashboard, OCR for scanned PDFs, multiple calendars, Gmail scanning, voice notes, agent frameworks.
