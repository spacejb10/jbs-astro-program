"""Runs that did not reach their end: the process, the application or the computer stopped. No astronomy here."""

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from jbvbs.core.models import Measurement, RunStatus
from jbvbs.reporting import content
from jbvbs.worker.jobs import AnalysisJob, EventKind, JobEvent, ReportJob

SRC = Path(__file__).resolve().parent.parent / "src"


def test_unfinished_runs_are_closed_and_finished_ones_left_alone(store):
    ds = store.create_dataset("d")
    done = store.start_run(ds, "forensics", "1", {})
    store.finish_run(done, RunStatus.COMPLETED, summary=[Measurement("m", 1)])
    parent = store.start_run(ds, "combined", "1", {"n": 2})
    child = store.start_run(ds, "satellite", "1", {}, parent)
    assert store.close_unfinished_runs(RunStatus.INTERRUPTED, "why") == 2
    for i in (parent, child):
        r = store.run(i)
        assert (r.status, r.error) == ("interrupted", "why") and r.finished
    assert store.run(parent).params == {"n": 2}
    assert store.run(done).status == "completed" and store.run(done).summary[0].value == 1
    assert store.close_unfinished_runs(RunStatus.INTERRUPTED, "again") == 0
    assert store.run(child).error == "why"
    assert sum(h.action == "analysis interrupted" for h in store.history(ds)) == 2


@pytest.fixture
def jobs(store, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    from jbvbs.ui.jobs import JobManager

    class NoProcess:
        def __init__(self, job):
            self.events = []

        def start(self): ...

        def poll(self):
            out, self.events = self.events, []
            return out

        def cancel(self): ...

        def shutdown(self): ...

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QCoreApplication.instance() or QApplication([])
    monkeypatch.setattr("jbvbs.ui.jobs.JobHandle", NoProcess)
    manager = JobManager(store=store)
    yield manager
    manager.shutdown()
    del app


@pytest.mark.parametrize(
    ("kind", "run_status", "running", "waiting"),
    [(EventKind.FAILED, "interrupted", "interrupted", "not_run"), (EventKind.CANCELLED, "cancelled", "cancelled", "cancelled")],
)
def test_a_dead_process_does_not_leave_a_running_run(store, jobs, kind, run_status, running, waiting):
    ds = store.create_dataset("d")
    info = jobs.submit(AnalysisJob(ds, ["a", "b"]), "x")
    run = store.start_run(ds, "a", "1", {})
    seen = []
    jobs.finished.connect(lambda _i: seen.append(store.run(run).status))
    info.handle.events = [JobEvent(EventKind.MODULE_STARTED, module="a"), JobEvent(kind, message="exit code 9")]
    jobs._poll()
    assert seen == [run_status]  # already right when the pages are told to refresh
    assert info.modules["a"].status == running and info.modules["b"].status == waiting


def test_closing_the_application_ends_its_run(store, jobs):
    ds = store.create_dataset("d")
    jobs.submit(AnalysisJob(ds, ["a"]), "x")
    run = store.start_run(ds, "a", "1", {})
    jobs.shutdown()
    assert store.run(run).status == "cancelled"


def test_a_report_keeps_the_completed_result_of_an_earlier_run(store, tmp_path):
    ds = store.create_dataset("d")
    good = store.start_run(ds, "satellite", "1", {})
    store.finish_run(good, RunStatus.COMPLETED)
    store.start_run(ds, "satellite", "1", {})
    only = store.start_run(ds, "transit", "1", {})
    store.close_unfinished_runs(RunStatus.INTERRUPTED, "power cut")
    d = content.gather(store, ReportJob(ds, str(tmp_path / "r.html"), "html"), lambda _f, _m: None)
    assert [r.id for r in d.runs] == [good, only]
    assert "Interrupted. power cut" in " ".join(getattr(b, "text", "") for b in content._results(d, content.PDF_LIMITS))


MIDDLE = """
import multiprocessing as mp, sys, time
from pathlib import Path
from jbvbs.core.parent import on_parent_exit

def child(path):
    on_parent_exit(lambda: Path(path).write_text("gone"))
    Path(path + ".up").write_text("up")
    time.sleep(30)

if __name__ == "__main__":
    mp.get_context("spawn").Process(target=child, args=(sys.argv[1],)).start()
    time.sleep(30)
"""


def test_a_background_process_notices_that_its_starter_was_killed(tmp_path):
    script, flag = tmp_path / "middle.py", tmp_path / "flag"
    script.write_text(MIDDLE, encoding="utf-8")
    root = psutil.Process(subprocess.Popen([sys.executable, str(script), str(flag)], env={**os.environ, "PYTHONPATH": str(SRC)}).pid)

    def until(path):
        end = time.monotonic() + 15
        while not path.exists() and time.monotonic() < end:
            time.sleep(0.05)
        return path.exists()

    try:
        assert until(tmp_path / "flag.up")
        family = [root, *root.children(recursive=True)]
        # The venv launcher starts the real interpreter, which starts the child: kill all but the child.
        child = max(family, key=lambda p: p.create_time())
        for p in family:
            if p != child and p != child.parent():
                p.kill()
        starter = child.parent()
        if starter and starter in family:
            starter.kill()
        assert until(flag)
    finally:
        for p in [root, *locals().get("family", [])]:
            if p.is_running():
                p.kill()
