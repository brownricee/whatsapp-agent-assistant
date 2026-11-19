"""Milestone 1 acceptance checks against the running stack (issue #12).

Run from the repo root with the stack up:  python scripts/acceptance_check.py

Checks, using the real public URL and the secrets in .env (never printed):
  1. A payload with a bad signature, and one with no signature, get 401.
  2. A signed owner message gets one reply; replaying the same payload adds no second reply.

Check 2 sends one real WhatsApp message to the owner's phone (the echo reply).
"""

import hashlib
import hmac
import json
import subprocess  # noqa: S404
import time
import urllib.error
import urllib.request
from pathlib import Path

ENV = {}
for line in Path(".env").read_text(encoding="utf-8").splitlines():
    if "=" in line and not line.lstrip().startswith("#"):
        key, _, value = line.partition("=")
        ENV[key.strip()] = value.strip()

URL = ENV["PUBLIC_BASE_URL"].rstrip("/") + "/webhook"
SECRET = ENV["WHATSAPP_APP_SECRET"].encode()


def post(body: bytes, signature: str | None) -> int:
    headers = {"Content-Type": "application/json"}
    if signature is not None:
        headers["X-Hub-Signature-256"] = signature
    request = urllib.request.Request(URL, data=body, headers=headers, method="POST")  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def sign(body: bytes) -> str:
    return "sha256=" + hmac.new(SECRET, body, hashlib.sha256).hexdigest()


def sql(query: str) -> str:
    result = subprocess.run(  # noqa: S603
        ["docker", "compose", "exec", "-T", "postgres", "psql", "-U", "course", "-d", "course",
         "-tA", "-c", query],  # noqa: S607
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


wa_id = f"wamid.ACCEPTANCE{int(time.time())}"
payload = json.dumps({
    "object": "whatsapp_business_account",
    "entry": [{"id": "0", "changes": [{"field": "messages", "value": {
        "messaging_product": "whatsapp",
        "metadata": {"phone_number_id": ENV["WHATSAPP_PHONE_NUMBER_ID"]},
        "messages": [{
            "id": wa_id, "from": "".join(c for c in ENV["OWNER_WA_PHONE"] if c.isdigit()),
            "type": "text", "timestamp": str(int(time.time())),
            "text": {"body": "acceptance check"},
        }],
    }}]}],
}).encode()

results = []

bad = post(payload, "sha256=" + "0" * 64)
none = post(payload, None)
results.append(("bad signature returns 401", bad == 401, f"bad={bad}, missing={none}"))
results.append(("missing signature returns 401", none == 401, ""))

first = post(payload, sign(payload))
time.sleep(12)  # let the worker send the reply
second = post(payload, sign(payload))
time.sleep(12)
inbound = sql(f"select count(*) from messages where wa_message_id = '{wa_id}'")  # noqa: S608
replies = sql(  # noqa: S608
    "select count(*) from messages r join messages i on r.reply_to_message_id = i.id "
    f"where i.wa_message_id = '{wa_id}' and r.direction = 'out'"
)
statuses = sql(  # noqa: S608
    "select string_agg(r.status, ',') from messages r join messages i "
    f"on r.reply_to_message_id = i.id where i.wa_message_id = '{wa_id}'"
)
results.append(("signed message accepted (200)", first == 200, f"first={first}"))
results.append(("replay accepted as a no-op (200)", second == 200, f"second={second}"))
results.append(("one inbound row, not two", inbound == "1", f"rows={inbound}"))
results.append(("exactly one reply", replies == "1", f"replies={replies}, status={statuses}"))

for name, ok, detail in results:
    print(("PASS" if ok else "FAIL"), "-", name, f"({detail})" if detail else "")
raise SystemExit(0 if all(ok for _, ok, _ in results) else 1)
