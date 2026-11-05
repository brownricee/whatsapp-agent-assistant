"""The worker's arq registration: the stranded-message sweep runs on its cadence (#15)."""

from datetime import datetime

from app.worker import WorkerSettings, sweep_stranded


def test_the_sweep_is_registered_to_run_every_30_seconds() -> None:
    [job] = [j for j in WorkerSettings.cron_jobs if j.coroutine is sweep_stranded]

    runs = []
    at = datetime(2026, 1, 1, 12, 0, 1)
    for _ in range(4):
        job.calculate_next(at)
        assert job.next_run is not None
        runs.append(job.next_run.replace(microsecond=0))  # arq offsets runs by a fixed 123456 µs
        at = job.next_run

    assert runs == [
        datetime(2026, 1, 1, 12, 0, 30),
        datetime(2026, 1, 1, 12, 1, 0),
        datetime(2026, 1, 1, 12, 1, 30),
        datetime(2026, 1, 1, 12, 2, 0),
    ]
