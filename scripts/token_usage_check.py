"""Input tokens per message against the running stack (issue #59's before/after numbers).

Run from the repo root with the stack up:  python scripts/token_usage_check.py [label]

Sends a fixed set of read-only owner messages through the signed webhook, one at a time, waits
for each run's ``agent_runs`` row, and prints every run's tokens and the medians. Each message
makes real Anthropic calls and sends a real WhatsApp reply to the owner's phone. None of them
asks for a change to the calendar, Deadlines or Grades.

Works on a database with or without #59's cache columns (the row is read as JSON).
"""

import hashlib
import hmac
import json
import shutil
import statistics
import subprocess  # noqa: S404
import sys
import time
import urllib.request
from pathlib import Path

MESSAGES = [
    "what's on my calendar tomorrow?",
    "am I free friday after 3pm?",
    "what's due in the next two weeks?",
    "when is my next exam?",
    "find me 2 free hours to study on saturday",
    "what's the late work policy for my courses?",
    "what's the grading scheme for my courses?",
    "what's on monday?",
    "do I have anything next week?",
    "thanks!",
]
GAP_SECONDS = 20  # between a reply and the next message, as in a short real conversation
TIMEOUT_SECONDS = 120
# Claude Sonnet 5.5, $ per million tokens: input, cache read ($0.10 on Sonnet 5.5, not 0.1x),
# cache write (1.25x input), output.
PRICE = {"input": 2.00, "cache_read": 0.10, "cache_write": 2.50, "output": 10.00}

DOCKER = shutil.which("docker") or "docker"
ENV = {}
for line in Path(".env").read_text(encoding="utf-8").splitlines():
    if "=" in line and not line.lstrip().startswith("#"):
        key, _, value = line.partition("=")
        ENV[key.strip()] = value.strip()

URL = ENV["PUBLIC_BASE_URL"].rstrip("/") + "/webhook"
SECRET = ENV["WHATSAPP_APP_SECRET"].encode()
OWNER = "".join(c for c in ENV["OWNER_WA_PHONE"] if c.isdigit())


def send(wa_id: str, body: str) -> int:
    payload = json.dumps(
        {
            "object": "whatsapp_business_account",
            "entry": [
                {
                    "id": "0",
                    "changes": [
                        {
                            "field": "messages",
                            "value": {
                                "messaging_product": "whatsapp",
                                "metadata": {"phone_number_id": ENV["WHATSAPP_PHONE_NUMBER_ID"]},
                                "messages": [
                                    {
                                        "id": wa_id,
                                        "from": OWNER,
                                        "type": "text",
                                        "timestamp": str(int(time.time())),
                                        "text": {"body": body},
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
        }
    ).encode()
    signature = "sha256=" + hmac.new(SECRET, payload, hashlib.sha256).hexdigest()
    request = urllib.request.Request(  # noqa: S310
        URL,
        data=payload,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": signature},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310
        return int(response.status)


def agent_run(wa_id: str) -> dict[str, object] | None:
    """The agent run for the message, as JSON; the message id is a psql variable, not SQL."""
    query = (
        "select to_jsonb(r) from agent_runs r join messages m on r.message_id = m.id "
        "where m.wa_message_id = :'id' and r.kind = 'agent';"
    )
    result = subprocess.run(  # noqa: S603
        [DOCKER, "compose", "exec", "-T", "postgres", "psql", "-U", "course", "-d", "course"]
        + ["-v", f"id={wa_id}", "-tA"],
        input=query,
        capture_output=True,
        text=True,
        check=True,
    )
    out = result.stdout.strip()
    return json.loads(out) if out else None


def cost(run: dict[str, int]) -> float:
    uncached = run["input_tokens"] - run["cache_read_tokens"] - run["cache_write_tokens"]
    dollars = (
        uncached * PRICE["input"]
        + run["cache_read_tokens"] * PRICE["cache_read"]
        + run["cache_write_tokens"] * PRICE["cache_write"]
        + run["output_tokens"] * PRICE["output"]
    )
    return dollars / 1_000_000


label = sys.argv[1] if len(sys.argv) > 1 else "run"
stamp = int(time.time())
runs: list[dict[str, int]] = []
for n, body in enumerate(MESSAGES):
    wa_id = f"wamid.TOKENS{stamp}N{n}"
    status = send(wa_id, body)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    row = None
    while row is None and time.monotonic() < deadline:
        time.sleep(3)
        row = agent_run(wa_id)
    if row is None:
        print(f"{n}: no agent run after {TIMEOUT_SECONDS}s (webhook {status})")
        continue
    run = {
        key: int(row.get(key) or 0)  # type: ignore[call-overload]
        for key in (
            "iterations",
            "input_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "output_tokens",
        )
    }
    runs.append(run)
    print(
        f"{n}: calls={run['iterations']} input={run['input_tokens']} "
        f"cache_read={run['cache_read_tokens']} cache_write={run['cache_write_tokens']} "
        f"output={run['output_tokens']} cost=${cost(run):.4f} error={row.get('error')}"
    )
    time.sleep(GAP_SECONDS)

if runs:
    print(
        f"\n{label}: {len(runs)} runs, median input tokens per message "
        f"{statistics.median(r['input_tokens'] for r in runs):.0f}, median cache read "
        f"{statistics.median(r['cache_read_tokens'] for r in runs):.0f}, median cost per message "
        f"${statistics.median(cost(r) for r in runs):.4f}, total ${sum(cost(r) for r in runs):.4f}"
    )
