import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from notecast.jobs import AlreadyRunning, JobContext, JobManager, JobStatus, instance_lock

TIMEOUT_S = 5


@pytest.fixture
def manager() -> Iterator[JobManager]:
    jobs = JobManager()
    yield jobs
    jobs.shutdown()


def test_progress_reaches_one(manager: JobManager) -> None:
    seen: list[float] = []

    def work(ctx: JobContext) -> str:
        for step in range(1, 5):
            ctx.report(step / 4, f"krok {step}")
            seen.append(manager.get(ctx.job_id).progress)
        return "ok"

    job = manager.wait(manager.submit("test", work), TIMEOUT_S)
    assert job.status is JobStatus.DONE
    assert job.progress == 1.0
    assert job.result == "ok"
    assert job.message == "krok 4"
    assert seen == [0.25, 0.5, 0.75, 1.0]


def test_report_merges_structured_data_into_snapshots(manager: JobManager) -> None:
    snapshots = []

    def work(ctx: JobContext) -> None:
        ctx.report(0.1, "linia", data={"line": 1, "lines": 3, "cached": 0})
        snapshots.append(manager.get(ctx.job_id))
        ctx.report(0.9, "encoding", data={"phase": "encoding", "line": 3})
        snapshots.append(manager.get(ctx.job_id))
        ctx.report(0.95)  # no data: keeps what is there

    job = manager.wait(manager.submit("test", work), TIMEOUT_S)
    assert snapshots[0].data == {"line": 1, "lines": 3, "cached": 0}
    assert job.data == {"line": 3, "lines": 3, "cached": 0, "phase": "encoding"}
    snapshots[1].data["line"] = 99  # a snapshot is a copy
    assert manager.get(job.id).data["line"] == 3
    assert manager.get(job.id).message == "encoding"


def test_new_job_has_empty_data(manager: JobManager) -> None:
    job = manager.wait(manager.submit("test", lambda ctx: None), TIMEOUT_S)
    assert job.data == {}


def test_cancel_running_job(manager: JobManager) -> None:
    started = threading.Event()

    def work(ctx: JobContext) -> None:
        started.set()
        while True:
            ctx.check()
            threading.Event().wait(0.01)

    job_id = manager.submit("test", work)
    assert started.wait(TIMEOUT_S)
    assert manager.cancel(job_id)
    assert manager.wait(job_id, TIMEOUT_S).status is JobStatus.CANCELLED
    assert not manager.cancel(job_id)


def test_cancel_queued_job_never_runs(manager: JobManager) -> None:
    release = threading.Event()
    ran: list[str] = []
    first = manager.submit("block", lambda ctx: release.wait(TIMEOUT_S))
    second = manager.submit("queued", lambda ctx: ran.append("second"))
    assert manager.cancel(second)
    release.set()
    assert manager.wait(first, TIMEOUT_S).status is JobStatus.DONE
    assert manager.wait(second, TIMEOUT_S).status is JobStatus.CANCELLED
    third = manager.wait(manager.submit("after", lambda ctx: "x"), TIMEOUT_S)
    assert third.status is JobStatus.DONE
    assert ran == []


def test_exception_marks_failed_and_worker_survives(manager: JobManager) -> None:
    def boom(ctx: JobContext) -> None:
        raise ValueError("zła wartość")

    failed = manager.wait(manager.submit("test", boom), TIMEOUT_S)
    assert failed.status is JobStatus.FAILED
    assert failed.error == "ValueError: zła wartość"
    assert manager.wait(manager.submit("next", lambda ctx: 1), TIMEOUT_S).result == 1


def test_fifo_order_and_snapshots(manager: JobManager) -> None:
    order: list[int] = []

    def append(n: int) -> Callable[[JobContext], None]:
        return lambda ctx: order.append(n)

    ids = [manager.submit("n", append(n)) for n in range(5)]
    for job_id in ids:
        manager.wait(job_id, TIMEOUT_S)
    assert order == [0, 1, 2, 3, 4]
    assert [job.id for job in manager.list()] == ids
    snapshot = manager.get(ids[0])
    snapshot.status = JobStatus.FAILED
    assert manager.get(ids[0]).status is JobStatus.DONE


def test_unknown_job_raises(manager: JobManager) -> None:
    with pytest.raises(KeyError):
        manager.get("missing")


def test_submit_after_shutdown_raises() -> None:
    jobs = JobManager()
    jobs.shutdown()
    with pytest.raises(RuntimeError):
        jobs.submit("late", lambda ctx: None)


def test_second_instance_lock_raises(tmp_path: Path) -> None:
    lock_path = tmp_path / "data" / "notecast.lock"
    with instance_lock(lock_path):
        with pytest.raises(AlreadyRunning):
            with instance_lock(lock_path):
                pass
    with instance_lock(lock_path):  # released after the block
        pass
