"""The slim bar at the foot of the window: running job, progress, memory and Cancel. Hidden when there is nothing to say."""

from __future__ import annotations

from PySide6.QtCore import QSize, QTimer
from PySide6.QtWidgets import QProgressBar, QWidget

from ..worker.jobs import EventKind, ImportJob
from . import format as fmt
from . import theme
from .context import AppContext
from .jobs import JobInfo, outcome_text
from .widgets import ElidedLabel, button, column, hline, inform, label, row, set_prop, tool

LINGER_MS = 20_000  # a job that went well is announced this long; a problem stays until it is dismissed


class ActivityBar(QWidget):
    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self.setFixedHeight(41)
        self.name = label()
        self.message = ElidedLabel()
        self.message.setProperty("role", "faint")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.bar.setFixedWidth(140)
        self.bar.setAccessibleName("Job progress")
        self.percent = label(role="dim")
        self.percent.setFont(theme.ui_font(12, tabular=True))
        self.percent.setMinimumWidth(36)
        self.waiting = label(role="faint")
        self.details = button("Details", self._show_details, "link")
        self.cancel = button("Cancel", self._cancel)
        self.cancel.setMaximumHeight(28)
        self.cancel.setStyleSheet("min-height: 24px; padding: 0 10px;")
        self.memory = label(role="faint")
        self.memory.setFont(theme.ui_font(12, tabular=True))
        self.memory.setToolTip("Memory used by the running job, and memory still free on this computer")
        self.dismiss = tool("close", "Hide this message", self.hide)
        lay = row(self.name, self.message, self.details, self.waiting, self.memory, self.bar, self.percent, self.cancel,
                  self.dismiss, spacing=theme.S3, margins=(theme.S5, 0, theme.S4, 0))  # fmt: skip
        lay.setStretch(1, 1)
        outer = column(hline(), spacing=0)
        outer.addLayout(lay, 1)
        self.setLayout(outer)
        jobs = ctx.jobs
        jobs.started.connect(self._update)
        jobs.progress.connect(self._update)
        jobs.finished.connect(self._finished)
        jobs.queue_changed.connect(self._queue_changed)
        jobs.memory.connect(self._show_memory)
        self._timer = QTimer(self, interval=LINGER_MS, singleShot=True)
        self._timer.timeout.connect(self._fade)
        self._set_running(False)
        self.details.hide()
        self.waiting.hide()
        self.hide()
        if jobs.current:  # built again while a job runs, after a change of theme
            self._queue_changed()

    def minimumSizeHint(self) -> QSize:
        return QSize(300, 41)

    def _fade(self) -> None:
        if self.ctx.jobs.current is None:
            self.hide()

    def _set_running(self, on: bool) -> None:
        for w in (self.bar, self.percent, self.cancel, self.memory):
            w.setVisible(on)
        self.dismiss.setVisible(not on)

    def _update(self, info: JobInfo) -> None:
        if info is not self.ctx.jobs.current:
            return
        self._timer.stop()
        self.show()
        self._set_running(True)
        self.details.hide()
        self.name.setText(info.label)
        set_prop(self.name, "role", None)
        self.message.setText(info.message)
        self.bar.setValue(round(info.fraction * 1000))
        self.percent.setText(f"{info.fraction:.0%}")
        self.cancel.setEnabled(not info.cancelling)
        self.cancel.setText("Stopping" if info.cancelling else "Cancel")

    def _finished(self, info: JobInfo) -> None:
        self._set_running(False)
        self.name.setText(info.label)
        set_prop(self.name, "role", "dim")
        text = outcome_text(info)
        self.message.setText(f"Failed. {text}" if info.outcome == EventKind.FAILED else text)
        set_prop(self.message, "role", "error" if info.outcome == EventKind.FAILED else "faint")
        self.details.setVisible(bool(details_of(info)))
        self.memory.setText("")
        self.show()
        if info.outcome != EventKind.FAILED and not details_of(info):
            self._timer.start()

    def _queue_changed(self) -> None:
        n = len(self.ctx.jobs.waiting)
        self.waiting.setVisible(n > 0)
        self.waiting.setText(f"{n} waiting")
        self.waiting.setToolTip("\n".join(j.label for j in self.ctx.jobs.waiting))
        if self.ctx.jobs.current:
            set_prop(self.message, "role", "faint")
            self._update(self.ctx.jobs.current)

    def _cancel(self) -> None:
        self.ctx.jobs.cancel()

    def _show_details(self) -> None:
        info = self.ctx.jobs.last
        if info:
            inform(self.window(), info.label, outcome_text(info), details_of(info))

    def _show_memory(self, rss_mb: int, free_mb: int) -> None:
        used, free = (mb * 1e6 / 1024**3 for mb in (rss_mb, free_mb))  # same GB as the operating system shows
        low = free < self.ctx.settings.min_free_ram_gb
        self.memory.setText("Low memory, new images wait" if low else f"Memory {used:.1f} GB, {free:.1f} GB free")
        set_prop(self.memory, "role", "warn" if low else "faint")


def details_of(info: JobInfo) -> str:
    """Files that failed and warnings, one per line. Empty when there is nothing to add."""
    lines: list[str] = []
    if isinstance(info.job, ImportJob):
        lines += [f"{path}\n    {reason}" for path, reason in info.payload.get("failed", [])]
    lines += [str(w) for w in [*info.payload.get("warnings", []), *info.warnings]]
    if lines and isinstance(info.job, ImportJob) and info.payload.get("failed"):
        lines.insert(0, f"{fmt.count(len(info.payload['failed']), 'file')} could not be read:")
    return "\n".join(lines)
