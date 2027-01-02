"""Job descriptions, events and the handle the interface uses. No heavy imports: the UI loads this."""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


@dataclass(slots=True)
class ImportJob:
    dataset_id: int
    paths: list[str]  # files and/or folders
    recursive: bool = True
    calibration: dict[str, list[str]] = field(default_factory=dict)  # {"dark" | "flat" | "bias": files and/or folders}
    calibrate: bool = False  # clean the dataset's exposures with the calibration frames that fit


@dataclass(slots=True)
class AnalysisJob:
    dataset_id: int
    engines: list[str]
    combined: bool = False  # group under one parent run, then merge duplicates
    params: dict[str, dict[str, Any]] = field(default_factory=dict)
    session_id: int | None = None  # limit to one observing session


@dataclass(slots=True)
class ReportJob:
    dataset_id: int
    out_path: str
    fmt: str  # "html" | "pdf" | "csv"
    run_id: int | None = None
    candidate_ids: list[int] | None = None
    exact: bool = False  # CSV only: the exact observing site and full file paths


@dataclass(slots=True)
class CatalogueJob:
    candidate_ids: list[int]


@dataclass(slots=True)
class PlateSolveJob:
    dataset_id: int  # only exposures without a usable plate solution are solved


Job = ImportJob | AnalysisJob | ReportJob | CatalogueJob | PlateSolveJob


class EventKind(StrEnum):
    PROGRESS = "progress"  # overall fraction + message
    MODULE_STARTED = "module_started"
    MODULE_PROGRESS = "module_progress"
    MODULE_FINISHED = "module_finished"  # payload: status, run_id, n_candidates, error
    WARNING = "warning"
    LOOKUP = "lookup"  # names are looked up after the modules; fraction and message of that part alone
    MEMORY = "memory"  # payload: rss_mb, free_mb
    DONE = "done"  # payload: job result
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL = {EventKind.DONE, EventKind.FAILED, EventKind.CANCELLED}


@dataclass(slots=True)
class JobEvent:
    kind: str
    fraction: float = 0.0
    message: str = ""
    module: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


class JobHandle:
    """Starts one job in its own process so a crash or memory spike cannot take down the interface."""

    def __init__(self, job: Job):
        self.id = uuid.uuid4().hex[:8]
        self.job = job
        self.finished = False
        ctx = mp.get_context("spawn")
        self._queue = ctx.Queue()
        self._cancel = ctx.Event()
        from .main import run_job  # light module; heavy imports happen inside the child

        # Not daemonic: the job may create its own pool of frame workers.
        self._process = ctx.Process(target=run_job, args=(job, self._queue, self._cancel), name=f"jbvbs-{self.id}")
        self._cancelled_at: float | None = None
        self._exit_seen: float | None = None

    def start(self) -> None:
        self._process.start()

    def cancel(self) -> None:
        """Ask politely; poll() force-stops the process if it does not respond within 20 s."""
        if self._cancelled_at is None:
            self._cancelled_at = time.monotonic()
            self._cancel.set()

    def poll(self, limit: int = 200) -> list[JobEvent]:
        """Events since the last call. Always ends with exactly one terminal event."""
        out: list[JobEvent] = []
        while len(out) < limit and not self.finished:
            try:
                event = self._queue.get_nowait()
            except (queue.Empty, OSError, EOFError):
                break
            out.append(event)
            if event.kind in TERMINAL:
                self._finish()
        if self.finished or out:
            return out
        if self._process.is_alive():
            if self._cancelled_at is not None and time.monotonic() - self._cancelled_at > 20:
                self._kill_tree()
                self._finish()
                out.append(JobEvent(EventKind.CANCELLED, message="Stopped. Results saved before this point are kept."))
        elif self._process.exitcode is not None:
            # Exited without a terminal event. Allow the queue a moment to drain first.
            if self._exit_seen is None:
                self._exit_seen = time.monotonic()
            elif time.monotonic() - self._exit_seen > 1.0:
                self._finish()
                out.append(
                    JobEvent(
                        EventKind.FAILED,
                        message=f"The analysis process stopped unexpectedly (exit code {self._process.exitcode}). "
                        "This can happen when memory runs out. Results saved before this point are kept.",
                    )
                )
        return out

    def _kill_tree(self) -> None:
        import psutil

        try:
            parent = psutil.Process(self._process.pid)
            procs = [*parent.children(recursive=True), parent]
        except psutil.Error:
            return
        for p in procs:
            try:
                p.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(procs, timeout=3)  # nothing may write to the database after this

    def _finish(self) -> None:
        self.finished = True
        self._queue.cancel_join_thread()

    def shutdown(self) -> None:
        """Application exit: stop now."""
        if not self.finished and self._process.pid is not None and self._process.is_alive():
            self._cancel.set()
            self._process.join(3)
            if self._process.is_alive():
                self._kill_tree()
        self.finished = True
