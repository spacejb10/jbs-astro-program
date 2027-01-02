"""What stands above the exposures: how an import is going or how it ended, and exposures without a sky position."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QWidget

from ..worker.jobs import EventKind, ImportJob, PlateSolveJob
from . import format as fmt
from . import theme
from .activity import details_of
from .context import AppContext
from .jobs import JobInfo, import_summary
from .kit import Banner, recall, remember
from .widgets import column, inform

GOOD_NEWS_MS = 20_000  # how long a message stays that asks for nothing


class DatasetMessages(QWidget):
    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self._dataset: int | None = None
        self._lost = 0  # exposures of that dataset without a sky position
        self._import_shown: tuple[Any, ...] = ()
        self.imports, self.sky = Banner(), Banner()
        self.imports.dismissed.connect(self._import_dismissed)
        self.sky.dismissed.connect(self._sky_dismissed)
        self._good_news = QTimer(self, singleShot=True, interval=GOOD_NEWS_MS)
        self._good_news.timeout.connect(self._import_dismissed)
        self.setLayout(column(self.imports, self.sky, spacing=theme.S2))
        for signal in (ctx.jobs.started, ctx.jobs.progress, ctx.jobs.finished, ctx.jobs.queue_changed):
            signal.connect(self.update_messages)
        self.update_messages()  # a page built again while an import runs must show it

    def set_lost(self, dataset_id: int | None, lost: int) -> None:
        self._dataset, self._lost = dataset_id, lost
        self.update_messages()

    def update_messages(self, *_: Any) -> None:
        self._show_import()
        self._show_sky()
        self.setVisible(not (self.imports.isHidden() and self.sky.isHidden()))

    # ---- importing -----------------------------------------------------------------------------
    def _show_import(self) -> None:
        active = self.ctx.jobs.active(ImportJob)
        info = active[0] if active else self.ctx.jobs.last
        if info is None or not isinstance(info.job, ImportJob) or info.payload.get("dismissed"):
            self.imports.hide()
            self._import_shown = ()
            return
        shown = (info.id, info.cancelling, info.outcome)
        if active:
            waiting = info is not self.ctx.jobs.current
            text = f"{info.label}: " + ("waiting for another job to end" if waiting else f"{info.fraction:.0%}. {info.message}")
            if self._import_shown == shown:  # only the words, so that Cancel does not vanish under the pointer
                self.imports.text.setText(text)
            else:
                self._good_news.stop()
                actions = [] if info.cancelling else [("Cancel", self._cancel_import)]
                self.imports.show_message("info", text, *actions, closable=False)
        elif self._import_shown != shown:
            self._show_outcome(info)
        self._import_shown = shown

    def _show_outcome(self, info: JobInfo) -> None:
        if info.outcome == EventKind.FAILED:
            self.imports.show_message("error", f"The import stopped. {info.message}", ("Try again", self._repeat_import))
        elif info.outcome == EventKind.CANCELLED:
            self.imports.show_message("info", f"Import cancelled. {info.message}", ("Import again", self._repeat_import))
        elif info.payload.get("failed") or (info.payload.get("calibrated") or {}).get("messages"):
            failed = info.payload.get("failed") or []
            why = f" {Path(failed[0][0]).name}: {failed[0][1]}" if failed else ""
            self.imports.show_message("warn", f"{info.label}: {import_summary(info)}{why}", ("Show details", self.show_files))
        elif not info.payload.get("added") and not info.payload.get("relinked") and not info.payload.get("calibrated"):
            known = info.payload.get("duplicates")
            self.imports.show_message("info" if known else "warn", f"{info.label}: {'Nothing new. ' if known else 'Nothing was found to import. '}{import_summary(info)}")
        else:
            self.imports.show_message("good", f"{info.label}: {import_summary(info)}")
            self._good_news.start()

    def _cancel_import(self) -> None:
        for info in self.ctx.jobs.active(ImportJob)[:1]:
            self.ctx.jobs.cancel(info)

    def _repeat_import(self) -> None:
        info = self.ctx.jobs.last
        if info and isinstance(info.job, ImportJob) and self.ctx.store.dataset(info.job.dataset_id):
            self.ctx.jobs.submit(info.job, info.label)

    def show_files(self) -> None:
        info = self.ctx.jobs.last
        if info:
            inform(self, info.label, import_summary(info), details_of(info))

    def _import_dismissed(self) -> None:
        """Kept with the job, so that the message does not return when the page is built again."""
        info = self.ctx.jobs.last
        if info and isinstance(info.job, ImportJob) and not self.ctx.jobs.active(ImportJob):
            info.payload = {**info.payload, "dismissed": True}
        self.update_messages()

    # ---- sky positions -------------------------------------------------------------------------
    def _show_sky(self) -> None:
        active = self.ctx.jobs.active(PlateSolveJob, self._dataset) if self._dataset is not None else []
        if active:
            text = f"Finding sky positions: {active[0].fraction:.0%}. {active[0].message}"
            self.sky.show_message("info", text, closable=False)
        elif self._lost and recall(f"datasets.sky.{self._dataset}") != self._lost:
            does = "does" if self._lost == 1 else "do"
            self.sky.show_message(
                "warn",
                f"{fmt.count(self._lost, 'exposure')} {does} not say where in the sky the picture is, so stars in them "
                "have pixel positions only and cannot be looked up. The positions can be worked out from the pattern of the stars.",
                ("Find sky positions", self.find_sky),
            )
        else:
            self.sky.hide()

    def _sky_dismissed(self) -> None:
        remember(f"datasets.sky.{self._dataset}", self._lost)  # returns when the number changes
        self.update_messages()

    def find_sky(self) -> None:
        if self._dataset is not None and not self.ctx.jobs.active(PlateSolveJob, self._dataset):
            self.ctx.jobs.submit(PlateSolveJob(self._dataset), "Finding sky positions")
