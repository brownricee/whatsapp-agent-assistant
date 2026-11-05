# Decisions

Small calls made while building, where the spec left a detail open. Newest last within each milestone. Architectural decisions that are hard to reverse go in `docs/adr/` instead.

## Milestone 1

### Scaffold (#2)

- **Stdlib logging, no logging library.** A small JSON formatter with key-based redaction covers the need, and the spec's stack lists no logging dependency. Secrets (any key containing `token`, `secret`, `password`, ...) are redacted at every level. Message bodies (`body`, `text`, ...) are redacted at info level and above.
- **`httpx` and `httpcore` loggers capped at WARNING.** Their info lines include full request URLs.
- **uvicorn runs with `--no-access-log`.** Access logs print request URLs, and the OAuth callback and link URLs carry codes and signed tokens. The webhook writes its own structured line instead (ticket 4).
- **App factory, no module-level `app`.** Run with `uvicorn app.main:create_app --factory`. Importing the module needs no configuration, so tests control the environment.
- **Settings read the real environment only (no `.env` loading in code).** docker-compose passes `.env` to the containers. This keeps tests independent of a developer's local `.env`.
- **Required settings have no defaults.** A bad deploy fails at startup naming the missing variable. Optional with defaults: `LOG_LEVEL`, `DEFAULT_TIMEZONE`, and the LLM and embedding variables, which Milestone 1 does not use. `EMBEDDING_DIM` defaults to 1024 as a placeholder until an embedding model is chosen in Milestone 3.
- **`/healthz` is liveness only.** It does not touch Postgres or Redis, so a dependency blip cannot make the host restart a healthy process. Real-service connectivity is covered by the `services`-marked tests.
- **`services` tests skip locally, fail in CI.** They skip when Postgres or Redis is unreachable on a developer machine and fail when `CI=true` (set by GitHub Actions), so a broken service container can never make CI quietly pass.
- **Postgres image is `pgvector/pgvector:pg16`** in compose and CI so the extension is available from Milestone 3 without changing images.
- **Ruff and mypy cover `app/` and `tests/`; `docs/` is excluded** from ruff because the formatter would reformat code blocks in the spec.
- **Required settings must be non-blank, not just present.** `.env.example` ships `NAME=` lines, and without this check an unedited copy would boot with empty secrets. Whitespace-only counts as blank. The optional LLM and embedding variables may stay empty.
- **Log redaction is by key and recurses into dicts and lists in `extra=`.** It cannot see inside free text. Never interpolate a body or token into the log message, and exception text is written as-is. Any key containing `token` is masked, so a counter such as `token_count` would be hidden too. Name usage counters without that word (for example `input_usage`) or add an allowlist when the agent loop needs to log them.
- **Dependencies beyond the spec's tech-stack table, for review.** (The spec says to ask before adding these; recorded here because the scaffold was built unattended.)
  - `psycopg[binary]` (v3): SQLAlchemy 2.0 needs a Postgres driver, and psycopg 3 is its recommended modern one. Pure-Python `psycopg2` was the alternative.
  - `uvicorn[standard]`: the extras add `httptools`, `uvloop` (Linux/macOS only) and `watchfiles`. Plain `uvicorn` would also work; revisit if image size matters.
  - `pydantic-settings` is named in the spec's repo layout (`core/config.py`), so it is not an addition.
  - `sqlalchemy`, `psycopg` and `redis` are runtime dependencies from day one but only the `services` tests import them so far. Ticket #4 (inbound intake) is the first runtime user.
- **Python is pinned to `>=3.12,<3.13`** to match the spec's "Python 3.12" and the Docker image.
- **Ruff `S` (security) rules are enabled**, with `S101`, `S105` and `S106` ignored under `tests/` (asserts and fake secrets are expected there).
- **Dev database credentials (`course` / `course`) are committed** in `docker-compose.yml` and the CI workflow. They protect nothing real: local containers and ephemeral CI services only. Production uses managed Postgres with its own secrets.

### Webhook handshake and signature verification (#3)

- **Signature check lives in `app/core/signature.py`, not `core/security.py`.** The spec's layout lists `security.py`, but that name is broader than this one pure function. Move it there if more security helpers arrive.
- **Verification is split in two.** `verify_signature(raw_body, header, app_secret)` is a pure function (unit-tested with an openssl-derived reference value). The `signed_body` dependency in `app/api/webhook.py` reads the raw bytes, calls it, and raises 401 with a warning. The spec's snippet did both in one function.
- **Comparison is on bytes.** `hmac.compare_digest` raises `TypeError` on a non-ASCII `str`, and the header is attacker-controlled, so both sides are encoded first. A hostile header gets a 401, not a 500.
- **The digest is compared as lowercase hex, exactly as the spec's `expected` string.** Uppercase hex is rejected (tested). Meta sends lowercase.
- **Handshake failures are always a bare 403, including missing parameters.** The `hub.*` query parameters are optional in the route so FastAPI cannot answer 422. A missing `hub.challenge` is also a 403. The verify token is compared in constant time.
- **The 401 warning logs only `signature_present` and `body_bytes`.** Never the header value, the body or the secret.
- **Fixtures in `tests/fixtures/` are unsigned raw JSON.** `tests.support.sign()` produces the header at test time, because a stored signature would be tied to one app secret. `duplicate_delivery.json` is deliberately byte-identical to `text_message.json` (a Meta retry has the same bytes and message ID).
- **Known gap: the request body is not size-capped before the HMAC check.** `request.body()` buffers the whole body. The spec sets no webhook body limit; put a cap at the host/proxy or add one before going public (ticket 10).

### Inbound intake (#4)

- **Queue is arq** (spec allows RQ or arq). The API is asyncio, and arq enqueues without blocking the event loop. The contract is documented in `app/queue.py`: job `process_message`, one argument (the internal `messages.id` as a string), job id `process_message:<id>`, default `arq:queue`. The worker (#5) registers `async def process_message(ctx, message_id: str)`. Delivery is at-least-once.
- **New dependencies:** `alembic` (migrations, per spec), `arq` (queue), and the `asyncio` extra on `sqlalchemy` (adds `greenlet`, required by `create_async_engine`). Driver stays `psycopg` v3, used in async mode by the API and sync by Alembic.
- **Dedupe ordering and failure handling.** Redis `SET NX EX 604800` first, then Postgres insert with `ON CONFLICT (wa_message_id) DO NOTHING RETURNING id`, then enqueue only if a row came back. The row is committed before the job is enqueued so the worker always finds it. If the insert or enqueue fails, the Redis key is deleted and the request errors (500) so Meta's retry is not mistaken for a duplicate; if only the enqueue fails, the just-inserted row is also deleted for the same reason. These failure paths are not covered by tests (no seam to inject a Redis or Postgres outage at the HTTP boundary).
- **Redis outage means 500, not a Postgres-only fallback.** Without Redis there is no queue, so accepting the message would lose it. Meta retries.
- **Unsupported types (stickers, reactions, locations) are stored and enqueued** with their raw WhatsApp `type` (for example `sticker`) and no body. The worker sends the "I can handle text and PDFs" reply. `messages.type` is a plain string, not an enum, for this reason.
- **Documents store the caption in `body`** and the WhatsApp media id in `media_id`.
- **`last_inbound_at` is the server time of acceptance** (`now()` in Postgres), not the WhatsApp timestamp, and is only advanced when a row was actually inserted, so a replay never moves it. Meta retries can arrive days late; the 24-hour window is about when we last heard from the user.
- **Test Mode filters** run before any storage: phone number ID must equal `WHATSAPP_PHONE_NUMBER_ID`, sender must equal `OWNER_WA_PHONE` (digits only compared, so a leading `+` in the setting is harmless). Dropped payloads are acknowledged with 200 and leave no Redis key.
- **Signed but non-JSON bodies get 200** with a warning (no content logged); a 4xx would only make Meta retry.
- **Log lines.** `app.api.webhook` writes one info line per accepted-or-duplicate message (`wa_message_id`, `user_id`, `duplicate`, `latency_ms`; latency is from request start) and one line, with null ids, for a request that contained no owner message. `user_id` is null for duplicates caught by Redis, which never reaches the database. No body, phone number or caption is logged.
- **Schema.** Migration `0001` is hand-written (no autogenerate) and is the only way the schema is created. `gen_random_uuid()` (built in since Postgres 13) is the id default. `updated_at` is maintained by the ORM (`onupdate`), not a trigger; revisit if a table is ever updated outside SQLAlchemy. `messages` has an index on `(user_id, created_at)` for the worker's "last N messages" query.
- **Request-scoped resources live on `app.state`** (async engine, session factory, arq client), created lazily connecting in `create_app` and closed in the lifespan. `/healthz` still needs neither service.
- **Test infrastructure.** `tests/conftest.py` builds the schema with `alembic downgrade base` then `upgrade head` once per session and truncates per test; it refuses to run unless the database name ends in `_test` and the Redis database is 15. On Windows the tests switch to the selector event loop, which psycopg's async mode requires (CI on Linux is unaffected). The old 200-for-every-fixture test was narrowed to the status update because message payloads now need real services; `test_webhook_intake.py` covers them.
- **Docker image** now includes `alembic.ini` and `migrations/`. Run `alembic upgrade head` on release (not yet wired into compose startup; ticket 10).

### Worker echo (#5)

- **Worker is `arq app.worker.WorkerSettings`**, a `worker` service in compose from the same image (no Dockerfile or CI change needed: arq is already a dependency and CI runs the same checks). `WorkerSettings.redis_settings` is read from `REDIS_URL` in the environment at import, because arq needs it before `on_startup` runs and the full `Settings` object is only built there.
- **No migration.** `messages.status` and `reply_to_message_id` from `0001` already cover this. There is no error column: a failure is visible as `status = 'failed'` plus an error log line (status code or exception class only).
- **Claiming.** `UPDATE messages SET status='processing' WHERE id=... AND direction='in' AND status <> 'replied' RETURNING ...` is the atomic claim. `received`, `failed` and a stuck `processing` (crashed worker) are all re-processable; only `replied` exits. If a `sent` outbound row already references the inbound, the job heals the status to `replied` and sends nothing; if a `sending` intent does, see "Send intent before send (#14)".
- **Send before record** (superseded by #14). Originally the WhatsApp send happened first and the outbound row was written afterwards, so a crash between send and commit could double-send on retry. #14 replaced this with a send-intent row committed before the send; see "Send intent before send (#14)".
- **Send errors are swallowed after marking `failed`** (the job returns normally), so arq does not auto-retry a message that may have been half-delivered. No retry policy yet.
- **Only `text` is echoed.** Documents and unsupported types are left in `processing` with an info log until their tickets land.
- **Google linked or not** was irrelevant to the echo here; #8 changed that (see "Google link prompt").
- **24-hour window not checked.** The echo answers an inbound message, so it is inside the window; the template fallback arrives with proactive sends.
- **Send client** (`app/integrations/whatsapp_client.py`): Graph API v21.0, `POST /{phone_number_id}/messages`, bearer token from `SecretStr`. `WhatsAppSendError` messages never include the text or token.
- **Tests** run the job inline: the job name/argument are read from the real queue after the webhook POST, then `process_message(ctx, id)` is awaited with the worker's own `startup`/`shutdown`. Only the Graph API is mocked (respx).
- **`_claim`'s first UPDATE is the one query not scoped by `user_id`.** The job carries only the message ID, so the owner is learned from the claim's `RETURNING`. Every query after it (the reply-exists check, the heal to `replied`, status updates, the user lookup) filters by that `user_id`. Noted in a code comment too.
- **`Direction` and `MessageStatus` are `StrEnum`s** in `app/db/models.py`, used by intake and the worker. The columns stay plain strings with the same values, so no migration.
- **Phone numbers are stored as digits only.** `normalize_phone` (in `app/integrations/whatsapp_payload.py`) is used for the owner comparison and for `users.wa_phone`, so the stored value is exactly what the send client expects.
- **Connect timeouts:** 5 s on the Postgres (`connect_timeout`) and Redis (`socket_connect_timeout`) clients the API and worker create, so a dead or blackholed service fails a request instead of hanging it. Test fixtures already used 3 s.
- **Known gaps in the intake and worker crash windows (deliberately not changed):**
  - Intake crashes after the row commits but before the job is enqueued: the row exists with no job, and the Redis key stays set, so Meta's retry is treated as a duplicate and the message is never processed.
  - If `_discard` itself fails after an enqueue failure, an orphaned `received` row remains; the retry then hits the `ON CONFLICT` path and is dropped as a duplicate.
  - A database error after a successful send (while recording the reply) leaves the inbound in `processing`; since #14 the retry finds the `sending` intent and marks it `failed` without resending (the reply is not lost to the user, only its record is incomplete).
  - Non-text messages stay in `processing` until #7 handles them.
  - Overlapping workers are not guarded against until #6.

### Google link prompt (#8)

- **Signed tokens are hand-rolled stdlib HMAC-SHA256** (`app/core/link_token.py`), not a library, to avoid a new dependency. Payload is base64url JSON `{uid, purpose, exp}`; 15-minute TTL. The `purpose` claim (`link` vs `oauth-state`) stops a link token being replayed as an OAuth `state`. Signatures are compared as bytes (a non-ASCII `str` makes `compare_digest` raise).
- **"One-time" means sent once, not single-use**: nothing marks a token used, so it works repeatedly for 15 minutes. Revisit with the callback (#9) if that matters.
- **`/auth/google/start`** answers any bad, expired, tampered, unsigned or missing token with a bare 403 before any redirect. The `state` is a fresh signed `oauth-state` token for the user; the callback (#9) must verify it. It has no nonce, so it is not bound to a browser session.
- **Link prompt rate limit**: while the user has no `google_credentials` row, a reply (echo, PDF ack or unsupported reply) gets the link appended at most once per hour (`LINK_PROMPT_WINDOW_SECONDS`, an unspecified-by-the-ticket value), held as Redis `link_prompt:user:<id>` via `SET NX EX`. The key is deleted if the send fails (`WhatsAppSendError`). A hard crash between taking the slot and sending still uses the window up.
- **`google_credentials` table added now** (migration `0002`, spec columns) so "no credentials stored" is checkable; nothing writes to it until #9.
- **Existing worker tests** get an autouse fixture that links the owner, so their exact-body assertions stay about replies; the prompt has its own tests (`test_google_link_prompt.py`).
- **Not run locally**: the `services` tests (Postgres/Redis unavailable on the dev machine); they run in CI.

### Per-user lock renewal and real-worker tests (#16)

- **The lock is renewed, not left to expire.** After `process_message` takes `lock:user:<id>`, a background task (`_renew_lock`) runs every `LOCK_TTL_SECONDS / 3` (40 s) and resets the expiry to the full TTL with an owner-checked Lua `PEXPIRE` (same pattern as release). It is cancelled and awaited in the job's `finally`, before the lock is released. The 120 s TTL stays as the bound on how long a crashed worker can block a user.
- **A lost lock is logged and the job carries on.** If renewal finds the key no longer holds our token (it expired and another job took it), it logs a warning (`per-user lock lost while processing`) and stops renewing; the job is not aborted, since it may already have sent. A Redis error during renewal is logged as a warning (exception class only) and the next renewal is tried; it does not fail the job.
- **Real-worker tests** (`tests/integration/test_worker_lock.py`): an in-process arq `Worker` built from `WorkerSettings.functions`/`max_tries` and the real `startup` hook, burst mode, against the test Redis. They show a `Retry` is rescheduled by arq and re-run to completion, and that two concurrent jobs for one user never send at the same time and reply in the order received. `RETRY_DELAY_SECONDS` is patched to 0.05 s there to keep the suite fast. The renewal tests patch `LOCK_TTL_SECONDS` to 1 s and call `process_message` directly.
- **The test worker is not `close()`d**: arq's `Worker.close()` raises `SIGUSR1` when signals are not handled, which does not exist on Windows; the fixture calls the worker's `shutdown` hook instead, and the Redis pool belongs to the `redis_client` fixture.

### Send intent before send (#14)

- **At-most-once replies** (maintainer decision, option 1). Before the WhatsApp send the worker commits the outbound row with `status='sending'`, `reply_to_message_id` set and `wa_message_id` NULL. After a successful send, one transaction sets the row's `wa_message_id` and `status='sent'` and marks the inbound `replied`.
- **Outbound statuses are `sending` -> `sent`**, new `MessageStatus` values. Outbound rows used to be stored as `replied`; `sent` matches the WhatsApp status vocabulary (sent/delivered/read) the status-update webhook may later write. Existing rows are not rewritten (none in production yet); the heal path treats any non-`sending` reply as delivered, so an old `replied` outbound still heals.
- **Retry that finds a `sending` intent** marks the inbound `failed` and logs a warning (`message_id` only), without sending. That covers both a hard crash after the send and a crash while sending (the request may have reached Meta). A crash can lose a reply, never duplicate it. Nothing re-drives these `failed` messages yet.
- **Send error (`WhatsAppSendError`) deletes the intent** and marks the inbound `failed` in one transaction, and releases the link-prompt key, so a later retry is not blocked. Deleted rather than marked failed, so "an outbound row exists" keeps meaning "a reply was or may have been sent", and the unique index below allows the next intent. A send that raises anything else (an unwrapped crash) leaves the intent `sending`, so it is treated as possibly delivered.
- **Migration `0003`**: a partial unique index `uq_messages_reply_to_message_id` on `messages(reply_to_message_id) WHERE reply_to_message_id IS NOT NULL`. Status is a plain string column, so the new values need no schema change; the index makes "at most one reply or intent per inbound" a database guarantee, a backstop for the case the per-user lock (#6, renewed since #16) is still lost, e.g. a renewal that cannot reach Redis for a full TTL, and a second job reaches the send step. That second job's insert fails and the job errors; its arq retry then sees the first job's row.
- **The intent is committed in its own transaction after the claim**, not inside it, because the reply body (with the optional link prompt) is built after the claim. A crash between the claim and the intent commit leaves `processing` with no outbound row, which a retry processes normally: nothing was sent.
- **Tests** simulate "crash after send" as a send that raises an exception the client does not wrap (the worker never sees a response), then rerun the job with a working Graph mock and assert the single send call. The intent is observed from inside the mocked send.
- **Ran the `services` tests locally** for this ticket against an embedded Postgres (`pgserver`) and a fakeredis TCP server in a throwaway venv, since Docker is not installed here. CI remains the reference. Two of the real-worker tests from #16 (`test_worker_lock.py`: the arq-rescheduled `Retry` and the two-concurrent-jobs test) fail there with "Connection closed by server" from fakeredis, identically with and without this change, so they were not verified locally.
