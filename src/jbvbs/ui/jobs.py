"""Queue of background jobs. One runs at a time, in its own process, so the laptop stays usable."""

from __future__ import annotations

import logging
import sqlite3
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from ..core.models import RunStatus
from ..core.store import Store
from ..worker.jobs import TERMINAL, AnalysisJob, EventKind, ImportJob, Job, JobEvent, JobHandle, PlateSolveJob

log = logging.getLogger("jbvbs.ui")

POLL_MS = 120
NAMED = {"variable_star", "transit", "moving_object"}  # after these modules the worker looks names up
MODULES_SHARE = 0.85  # of the bar, when names may be looked up after the modules


@dataclass
class ModuleState:
    """Latest news from one analysis module of the running job."""

    status: str = "waiting"  # waiting | running | then a RunStatus value
    fraction: float = 0.0
    message: str = ""
    run_id: int | None = None
    n_candidates: int = 0
    error: str | None = None


@dataclass
class JobInfo:
    id: int
    job: Job
    label: str
    fraction: float = 0.0
    message: str = "Waiting"
    warnings: list[str] = field(default_factory=list)
    modules: dict[str, ModuleState] = field(default_factory=dict)
    outcome: str | None = None  # EventKind value of the terminal event
    payload: dict[str, Any] = field(default_factory=dict)
    handle: JobHandle | None = None
    cancelling: bool = False
    looking_up: bool = False  # the modules are done, names are being looked up

    @property
    def dataset_id(self) -> int | None:
        return getattr(self.job, "dataset_id", None)

    @property
    def modules_share(self) -> float:
        """The part of the bar that belongs to the modules."""
        return MODULES_SHARE if NAMED & self.modules.keys() else 1.0


class JobManager(QObject):
    """Signals carry the JobInfo, which always holds the complete current state."""

    started = Signal(object)  # JobInfo
    progress = Signal(object)  # JobInfo: overall fraction or message changed
    module_changed = Signal(object, str)  # JobInfo, module key
    memory = Signal(int, int)  # job memory MB, free RAM MB
    warning = Signal(object, str)
    finished = Signal(object)  # JobInfo with outcome and payload set
    queue_changed = Signal()

    def __init__(self, parent: QObject | None = None, store: Store | None = None):
        super().__init__(parent)
        self._store = store
        self.current: JobInfo | None = None
        self.last: JobInfo | None = None
        self._queue: deque[JobInfo] = deque()
        self._next_id = 1
        self._timer = QTimer(self, interval=POLL_MS)
        self._timer.timeout.connect(self._poll)

    @property
    def waiting(self) -> list[JobInfo]:
        return list(self._queue)

    @property
    def busy(self) -> bool:
        return self.current is not None or bool(self._queue)

    def active(self, job_type: type | None = None, dataset_id: int | None = None) -> list[JobInfo]:
        """Running and waiting jobs, optionally of one type and dataset."""
        jobs = ([self.current] if self.current else []) + list(self._queue)
        return [
            j
            for j in jobs
            if (job_type is None or isinstance(j.job, job_type))
            and (dataset_id is None or j.dataset_id == dataset_id)
        ]

    def submit(self, job: Job, label: str) -> JobInfo:
        info = JobInfo(self._next_id, job, label)
        self._next_id += 1
        if isinstance(job, AnalysisJob):
            info.modules = {k: ModuleState() for k in job.engines}
        self._queue.append(info)
        self.queue_changed.emit()
        self._start_next()
        return info

    def cancel(self, info: JobInfo | None = None) -> None:
        """Cancel one job: the running one by default. A waiting job is simply dropped."""
        info = info or self.current
        if info is None:
            return
        if info in self._queue:
            self._queue.remove(info)
            info.outcome, info.message = EventKind.CANCELLED, "Removed from the queue."
            self.queue_changed.emit()
            self.finished.emit(info)
        elif info is self.current and info.handle is not None:
            info.cancelling = True
            info.message = "Stopping. Finished results are kept."
            info.handle.cancel()
            self.progress.emit(info)

    def shutdown(self) -> None:
        self._timer.stop()
        self._queue.clear()
        if self.current and self.current.handle:
            self.current.handle.shutdown()
            self._close_runs(self.current, RunStatus.CANCELLED, "Stopped because the application was closed.")
        self.current = None

    def _close_runs(self, info: JobInfo, status: str, reason: str) -> None:
        """A process that was killed or crashed cannot record its own end, so it is done here.

        Only one job runs at a time and only one copy of the application is open, so once a job has ended, no run
        can still be going.
        """
        if self._store is None or not isinstance(info.job, AnalysisJob):
            return
        try:
            n = self._store.close_unfinished_runs(status, reason)
        except sqlite3.Error:
            log.exception("could not close unfinished runs; the next job or start does it")
            return
        if n:
            log.warning("marked %d unfinished runs as %s: %s", n, status, reason)

    # ------------------------------------------------------------------------------------------
    def _start_next(self) -> None:
        if self.current is not None or not self._queue:
            return
        info = self.current = self._queue.popleft()
        info.message = "Starting"
        try:
            info.handle = JobHandle(info.job)
            info.handle.start()
        except Exception as exc:
            log.exception("could not start job")
            self._finish(
                info, JobEvent(EventKind.FAILED, message=f"The background process could not start: {exc}")
            )
            return
        self._timer.start()
        self.queue_changed.emit()
        self.started.emit(info)

    def _poll(self) -> None:
        info = self.current
        if info is None or info.handle is None:
            self._timer.stop()
            return
        for event in info.handle.poll():
            self._handle(info, event)
            if event.kind in TERMINAL:
                break

    def _handle(self, info: JobInfo, e: JobEvent) -> None:
        if e.kind in TERMINAL:
            self._finish(info, e)
        elif e.kind == EventKind.PROGRESS:
            info.fraction = max(info.fraction, e.fraction * info.modules_share)
            if e.message and not info.cancelling and not info.modules:
                info.message = e.message
            self.progress.emit(info)
        elif e.kind == EventKind.LOOKUP:
            info.looking_up = True
            info.fraction = max(info.fraction, info.modules_share + (1 - info.modules_share) * min(e.fraction, 0.99))
            if e.message and not info.cancelling:
                info.message = e.message
            self.progress.emit(info)
        elif e.kind == EventKind.MEMORY:
            self.memory.emit(int(e.payload.get("rss_mb", 0)), int(e.payload.get("free_mb", 0)))
        elif e.kind == EventKind.WARNING:
            info.warnings.append(e.message)
            self.warning.emit(info, e.message)
        elif e.module:
            self._handle_module(info, e, e.module)

    def _handle_module(self, info: JobInfo, e: JobEvent, key: str) -> None:
        state = info.modules.setdefault(key, ModuleState())
        if e.kind == EventKind.MODULE_STARTED:
            state.status, state.message = "running", "Starting"
        elif e.kind == EventKind.MODULE_PROGRESS:
            state.status, state.fraction = "running", e.fraction
            state.message = e.message or state.message
        elif e.kind == EventKind.MODULE_FINISHED:
            state.status, state.fraction = str(e.payload.get("status", "completed")), 1.0
            state.run_id = e.payload.get("run_id")
            state.n_candidates = int(e.payload.get("n_candidates") or 0)
            state.error = e.payload.get("error")
            state.message = state.error or ""
        # The overall fraction is derived here because the worker rate-limits its overall events.
        done = sum(
            1.0 if m.status not in ("waiting", "running") else m.fraction for m in info.modules.values()
        )
        info.fraction = max(info.fraction, done / len(info.modules) * info.modules_share)
        if not info.cancelling:
            info.message = state.message
        self.module_changed.emit(info, key)
        self.progress.emit(info)

    def _finish(self, info: JobInfo, e: JobEvent) -> None:
        info.outcome, info.payload = e.kind, e.payload
        info.message = e.message
        if e.kind == EventKind.DONE:
            info.fraction = 1.0
        for m in info.modules.values():  # nothing may look as if it were still going
            if m.status in ("waiting", "running"):
                if e.kind != EventKind.FAILED:
                    m.status = "cancelled"
                elif m.status == "running":
                    m.status, m.error = "interrupted", e.message
                else:
                    m.status = "not_run"
        if e.kind == EventKind.CANCELLED:
            self._close_runs(info, RunStatus.CANCELLED, "Stopped by the user before it finished.")
        else:
            self._close_runs(info, RunStatus.INTERRUPTED, e.message or "The analysis process ended without a result.")
        self.current, self.last = None, info
        info.handle = None
        self._timer.stop()
        self.finished.emit(info)
        self.queue_changed.emit()
        self._start_next()


def import_summary(info: JobInfo) -> str:
    """One sentence describing a finished import."""
    from .format import count

    p = info.payload
    parts = [f"{count(p.get('added', 0), 'exposure')} added"]
    if p.get("duplicates"):
        parts.append(f"{p['duplicates']:,} already present")
    if p.get("relinked"):
        parts.append(f"{p['relinked']:,} found at a new location")
    if p.get("failed"):
        parts.append(f"{count(len(p['failed']), 'file')} could not be used")
    return ", ".join(parts) + "." + calibration_summary(p)


def calibration_summary(payload: dict[str, Any]) -> str:
    """How far the calibration frames could be used. Empty when there are none."""
    from .format import count

    c = payload.get("calibrated") or {}
    words = {"dark": "darks", "flat": "flats", "bias": "bias frames"}
    if c.get("used"):
        kinds = [words[k] for k in words if k in c["kinds"]]
        listed = " and ".join([", ".join(kinds[:-1]), kinds[-1]] if len(kinds) > 1 else kinds)
        return f" {count(c['used'], 'exposure')} will be cleaned with {listed} when an analysis runs."
    return " The calibration frames could not be used." if c.get("messages") else ""


def solve_summary(info: JobInfo) -> str:
    from .format import count

    p = info.payload
    failed = p.get("failed") or []
    parts = [f"Sky positions worked out for {count(p.get('solved', 0), 'exposure')}"]
    if p.get("already"):
        parts.append(f"{p['already']:,} already had one")
    if failed:
        parts.append(f"{count(len(failed), 'exposure')} could not be solved ({failed[0][1]})")
    text = ", ".join(parts) + "."
    return text + " Run the analysis again to use them." if p.get("solved") else text


def outcome_text(info: JobInfo) -> str:
    if info.outcome == EventKind.DONE:
        if isinstance(info.job, ImportJob):
            return import_summary(info)
        if isinstance(info.job, PlateSolveJob):
            return solve_summary(info)
        from .format import count

        looked_up, sky = info.payload.get("identified") or {}, info.payload.get("sky") or {}
        parts = ["Finished."]
        if sky.get("solved"):
            parts.append(f"Sky positions worked out for {count(sky['solved'], 'exposure')}.")
        if sky.get("missing"):
            parts.append(f"{count(sky['missing'], 'exposure')} still without a sky position. {sky.get('why', '')}".strip())
        if looked_up.get("errors"):
            parts.append("Some catalogues could not be asked: " + " ".join(map(str, looked_up["errors"])))
        return " ".join(parts)
    return info.message
