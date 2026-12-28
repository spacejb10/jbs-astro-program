"""The side panel of the Analysis page: one module, what it does, its last result, how it works and its settings."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import QProgressBar, QWidget

from . import format as fmt
from . import run_facts, theme
from .engine_info import EngineInfo
from .jobs import JobInfo
from .kit import Fold, Tag
from .params import ParamForm
from .widgets import NoteList, button, column, label, plain_tip, row, set_prop

if TYPE_CHECKING:
    from .analysis import AnalysisPage


def progress_bar(name: str) -> QProgressBar:
    b = QProgressBar()
    b.setTextVisible(False)
    b.setRange(0, 1000)
    b.setAccessibleName(name)
    return b


class ModulePanel(QWidget):
    def __init__(self, page: AnalysisPage, settings_changed: Callable[[], Any]):
        super().__init__()
        self.page, self._announce = page, settings_changed
        self.info: EngineInfo | None = None
        self.summary = label(wrap=True)
        self.needs = label(role="dim", wrap=True)
        self.problem = NoteList()
        self.run_button = button("Run only this module", self.start)
        self.cancel_button = button("Cancel", self._cancel)
        self.message = label(role="dim", wrap=True)
        self.bar = progress_bar("Progress of this module")
        self.runner = QWidget()
        self.runner.setLayout(column(row(self.run_button, self.cancel_button, None), self.bar, self.message, spacing=theme.S2))
        self.state = Tag()
        self.when = label(role="faint", wrap=True)
        self.error = label(role="error", wrap=True)
        self.last = button("Open results", self._open_last)
        self.result = QWidget()
        self.result.setLayout(column(label("Last result", "section"), self.state, self.when, self.error, row(self.last, None),
                                     spacing=theme.S1))  # fmt: skip
        self.method = Fold("How it works", memory="analysis.method")
        self.description = label(role="dim", wrap=True, selectable=True)
        self.version = label(role="faint")
        self.method.add(self.description)
        self.method.add(self.version)
        self.settings = Fold("Advanced settings", memory="analysis.settings")
        self.settings.add(label(
            "They apply to the next run of this module, alone or in the combined analysis. Stored results keep the "
            "settings they were made with.", "faint", wrap=True))  # fmt: skip
        self.form = ParamForm()
        self.form.changed.connect(self._store_params)
        self.settings.add(self.form)
        self.reset = button("Reset to defaults", self.form.reset)
        self.settings.box.addLayout(row(self.reset, None))
        self.setLayout(column(self.summary, self.needs, self.problem, self.runner, self.result, self.method, self.settings,
                              spacing=theme.S4))  # fmt: skip

    def set_engine(self, info: EngineInfo) -> None:
        self.info = info
        self.summary.setText(info.summary)
        self.summary.setVisible(bool(info.summary))
        text, technical = run_facts.plain_error(info.error)
        self.problem.set_texts([text] if text else [], "error")
        self.problem.setToolTip(plain_tip(technical))
        for w in (self.runner, self.method, self.needs):
            w.setVisible(info.error is None)
        self.description.setText(info.description)
        self.version.setText(f"Module version {info.version}")
        self.settings.setVisible(bool(info.params))
        self.form.set_params(info.params, self.page.ctx.settings.engine_params.get(info.key, {}))
        self._show_changed()
        self.update_state()

    def update_state(self) -> None:
        """Everything that depends on the dataset or on a running job."""
        if self.info is None:
            return
        need, have = self.info.min_exposures, self.page.usable()
        self.needs.setText(f"Needs at least {fmt.count(need, 'light exposure')}. You have {have:,}.")
        job = self.page.job_with(self.info.key)
        blocker = self.page.blocker(need)
        self.run_button.setVisible(job is None)
        self.run_button.setEnabled(blocker is None)
        self.cancel_button.setVisible(job is not None and not job.job.combined)  # type: ignore[union-attr]
        self.bar.setVisible(job is not None)
        self.message.setText(self._job_text(job) if job else blocker or "")
        self.message.setVisible(bool(self.message.text()))
        if job:
            self.cancel_button.setEnabled(not job.cancelling)
            live = job.modules.get(self.info.key)
            self.bar.setValue(round(1000 * (live.fraction if live else 0)))
        last = self.page.latest_runs.get(self.info.key)
        self.result.setVisible(last is not None and last.status != "running")
        if last:
            icon, color, word = run_facts.look(last.status)
            n = self.page.state.counts.get(last.id, 0)
            self.state.set(f"{word}, {fmt.count(n, 'candidate') if n else 'no candidates'}" if last.status == "completed" else word,
                           icon, color)  # fmt: skip
            took = run_facts.took(last)
            self.when.setText(run_facts.when(last.started) + (f", took {took}" if took else ""))
            text, technical = run_facts.plain_error(last.error)
            self.error.setText(text)
            set_prop(self.error, "role", "error" if run_facts.went_wrong(last.status) else "dim")
            self.error.setToolTip(plain_tip(technical))
            self.error.setVisible(bool(text))

    def _job_text(self, job: JobInfo) -> str:
        live = job.modules.get(self.info.key) if self.info else None
        where = "Part of the combined analysis that is running. " if job.job.combined else ""  # type: ignore[union-attr]
        if job is not self.page.ctx.jobs.current:
            return f"{where}Waiting for another job to end."
        if live is None or live.status == "waiting":
            return f"{where}Waiting for its turn."
        return f"{where}{live.fraction:.0%}. {live.message}"

    def start(self) -> None:
        if self.info and self.page.blocker(self.info.min_exposures) is None:
            self.page.submit([self.info.key], combined=False)

    def _cancel(self) -> None:
        if self.info and (job := self.page.job_with(self.info.key)):
            self.page.ctx.jobs.cancel(job)

    def _open_last(self) -> None:
        if self.info and (r := self.page.latest_runs.get(self.info.key)):
            self.page.open_run(r.id)

    def _store_params(self) -> None:
        if self.info is None:
            return
        cfg, changed = self.page.ctx.settings, self.form.overrides()
        if changed:
            cfg.engine_params[self.info.key] = changed
        else:
            cfg.engine_params.pop(self.info.key, None)
        cfg.save()
        self._show_changed()
        self._announce()

    def _show_changed(self) -> None:
        n = len(self.form.overrides())
        self.reset.setEnabled(bool(n))
        self.settings.set_title("Advanced settings", f"{n} changed" if n else "All at their defaults")
