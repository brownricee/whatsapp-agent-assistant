"""The Pending Action expiry cron (#66): dead ``open`` actions are marked ``expired`` in storage.

The cron is called directly with the worker's own context against real Postgres, with "now" set
through the context's clock. "Now" is years from the real date, so a cron that read the
database's clock instead would get these cases wrong.
"""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, text

from app.worker import WorkerSettings, expire_pending_actions

pytestmark = pytest.mark.services

NOW = datetime(2031, 3, 4, 12, 0, tzinfo=UTC)


def _user(db: Engine, phone: str) -> uuid.UUID:
    with db.begin() as conn:
        user_id: uuid.UUID = conn.execute(
            text("INSERT INTO users (wa_phone) VALUES (:p) RETURNING id"), {"p": phone}
        ).scalar_one()
    return user_id


def _action(db: Engine, user_id: uuid.UUID, status: str, expires_at: datetime) -> uuid.UUID:
    with db.begin() as conn:
        action_id: uuid.UUID = conn.execute(
            text(
                "INSERT INTO pending_actions (user_id, action_type, payload, summary, status, "
                "expires_at) VALUES (:u, 'create_event', '{}', 'Lunch', :s, :e) RETURNING id"
            ),
            {"u": user_id, "s": status, "e": expires_at},
        ).scalar_one()
    return action_id


def _rows(db: Engine) -> dict[uuid.UUID, tuple[Any, ...]]:
    with db.connect() as conn:
        return {
            row[0]: tuple(row)
            for row in conn.execute(text("SELECT * FROM pending_actions ORDER BY id"))
        }


def _statuses(db: Engine) -> dict[uuid.UUID, str]:
    with db.connect() as conn:
        return {
            row.id: row.status
            for row in conn.execute(text("SELECT id, status FROM pending_actions"))
        }


@pytest.fixture
def actions(db: Engine) -> dict[str, uuid.UUID]:
    """One action of each kind, across users (each user may have only one ``open`` action)."""
    alice, bob, carol = (_user(db, p) for p in ("15550000001", "15550000002", "15550000003"))
    past, future = NOW - timedelta(minutes=1), NOW + timedelta(minutes=1)
    return {
        "expired_alice": _action(db, alice, "open", past),
        "expired_bob": _action(db, bob, "open", NOW),  # expiry is inclusive, as on read
        "live": _action(db, carol, "open", future),
        "executed": _action(db, alice, "executed", past),
        "cancelled": _action(db, bob, "cancelled", past),
        "superseded": _action(db, carol, "superseded", past),
    }


async def test_open_actions_past_their_expiry_are_marked_expired_for_every_user(
    db: Engine, worker_ctx: dict[str, Any], actions: dict[str, uuid.UUID]
) -> None:
    worker_ctx["clock"] = lambda: NOW

    await expire_pending_actions(worker_ctx)

    statuses = _statuses(db)
    assert {name: statuses[action_id] for name, action_id in actions.items()} == {
        "expired_alice": "expired",
        "expired_bob": "expired",
        "live": "open",
        "executed": "executed",
        "cancelled": "cancelled",
        "superseded": "superseded",
    }


async def test_a_second_run_changes_nothing(
    db: Engine, worker_ctx: dict[str, Any], actions: dict[str, uuid.UUID]
) -> None:
    worker_ctx["clock"] = lambda: NOW
    await expire_pending_actions(worker_ctx)
    after_first = _rows(db)

    await expire_pending_actions(worker_ctx)

    assert _rows(db) == after_first


def test_the_cron_is_registered_every_15_minutes() -> None:
    jobs = [job for job in WorkerSettings.cron_jobs if job.coroutine is expire_pending_actions]
    assert len(jobs) == 1
    (job,) = jobs
    assert job.minute == {0, 15, 30, 45}
    assert job.second == 0
    assert job.unique
