# WhatsApp Agent Assistant

A WhatsApp-based AI agent that manages a college student's calendar and coursework. Text it in plain English: it reads and writes your Google Calendar, ingests course syllabi sent as PDFs, answers policy questions with citations, and tracks deadlines and grades. It only replies to your messages and never sends reminders or digests, so it costs nothing in WhatsApp fees.

> **Mode:** Test Mode. v1 serves a single owner (one allowlisted phone number, one linked Google account) to keep LLM spend bounded. Multi-user access comes later.

## Demo

https://github.com/user-attachments/assets/167419a1-a39f-49e3-ace2-a36c16ebb1d9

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

## Docs

- [Build spec](docs/SPEC.md): full design and milestones
- [Glossary](docs/GLOSSARY.md): the project's domain language
- [ADRs](docs/adr/): recorded architectural decisions
- [Agent setup](docs/agents/): issue tracker, triage labels, domain-doc conventions

## Non-goals (v1)

Other messaging channels, group chats, a web dashboard, OCR for scanned PDFs, multiple calendars, Gmail scanning, voice notes, agent frameworks.
