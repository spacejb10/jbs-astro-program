"""Analysis page: run all modules or one, watch progress, read stored results.

Three views: the modules, the previous runs, and one opened run (run_view.py). A module's details are in the side panel
(module_panel.py).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QMouseEvent, QPainter
from PySide6.QtWidgets import QCheckBox, QComboBox, QFrame, QStackedWidget, QVBoxLayout, QWidget

from ..core.filters import is_narrowband
from ..core.models import Candidate, Run, Session
from ..engines.registry import OPTIONAL
from ..worker.jobs import AnalysisJob, EventKind
from . import background, engine_info, icons, run_facts, theme
from . import format as fmt
from .candidates_table import CandidatesTable
from .context import AppContext
from .engine_info import EngineInfo, default_title
from .jobs import JobInfo, ModuleState
from .kit import Banner, ChipRow, PanelHost, SidePanel, Tag, reading_column
from .module_panel import ModulePanel, progress_bar
from .page import Page
from .params import guard_wheel
from .registry import PageEntry
from .run_facts import COMBINED
from .run_view import RunView
from .state_list import StateList
from .widgets import (
    EmptyState,
    NoteList,
    Section,
    button,
    clear_layout,
    column,
    hline,
    label,
    row,
    set_prop,
    tool,
)

MODULES, RUNS = "modules", "runs"
NARROWBAND = (
    "look like narrowband subs. Stars are fainter through these filters, so results may be less accurate. "
    "For variable stars, planets and asteroids, broadband (L, R, G, B or no filter) works better."
)


@dataclass
class DatasetState:
    """What the views need to know about the chosen dataset."""

    lights: Counter = field(default_factory=Counter)  # session id (None = whole dataset) -> usable light exposures
    narrow: Counter = field(default_factory=Counter)  # the same, only those whose filter looks like a narrowband one
    sessions: list[Session] = field(default_factory=list)
    runs: list[Run] = field(default_factory=list)
    counts: dict[int, int] = field(default_factory=dict)  # run id -> candidates, each counted once


class AnalysisPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.engines: list[EngineInfo] = []
        self.state = DatasetState()
        self.latest_runs: dict[str, Run] = {}
        self._after_load: dict[str, Any] | None = None
        self._loading_engines = False
        self._came_from = MODULES

        self.chooser = ChipRow("View")
        self.chooser.set_chips([(MODULES, "Modules", None), (RUNS, "All runs of this dataset", None)], MODULES)
        self.chooser.chosen.connect(self.show_view)
        self.tool_row.addWidget(self.chooser, 1)

        self.banner = Banner()
        self.views = QStackedWidget()
        self.notice = EmptyState()
        self.combined = ModulesView(self)
        self.panel = SidePanel("", 372)
        self.module = ModulePanel(self, self.combined.update_job)
        self.panel.add("module", "Module", self.module)
        self.panel.changed.connect(lambda _key: self.combined.mark(self.shown_module))
        self.host = PanelHost(self.combined, self.panel, replace_below=940)
        self.history = RunsView(self)
        self.results = RunView(ctx, self._leave_run)
        for v in (self.notice, self.host, self.history, self.results):
            self.views.addWidget(v)
        holder = QWidget()
        holder.setLayout(column(self.banner, margins=(theme.S5, theme.S3, theme.S5, 0)))
        self._banner_holder = holder
        self.banner.dismissed.connect(holder.hide)
        holder.hide()
        self.body.addWidget(holder)
        self.body.addWidget(self.views, 1)

        for signal in (ctx.jobs.started, ctx.jobs.progress, ctx.jobs.module_changed, ctx.jobs.queue_changed):
            signal.connect(self._job_news)
        ctx.jobs.finished.connect(self._job_done)

    # ---- loading -------------------------------------------------------------------------------
    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self._set_state(DatasetState())
        self._banner_holder.hide()
        if self.views.currentWidget() is self.results:
            self.show_view(MODULES)
        self.combined.forget()
        self.refresh()

    def refresh(self) -> None:
        ds, store = self.ctx.dataset_id, self.ctx.store
        if not self.engines and not self._loading_engines:
            self._load_engines()
        if ds is None:
            self._set_state(DatasetState())
            return

        def load(_wanted: Any) -> DatasetState:
            lights: Counter = Counter()
            narrow: Counter = Counter()
            for e in store.exposures(ds, include_excluded=False, lights_only=True):
                lights[None] += 1
                lights[e.session_id] += e.session_id is not None
                if is_narrowband(e.filter):
                    narrow[None] += 1
                    narrow[e.session_id] += e.session_id is not None
            return DatasetState(lights, narrow, store.sessions(ds), store.runs(ds, limit=2000), run_facts.run_counts(store, ds))

        self.latest.run(load, self._set_state, lambda exc: self._fail("The dataset could not be read", exc))

    def _load_engines(self) -> None:
        self._loading_engines = True
        self.notice.set("analysis", "Reading the analysis modules", "This takes a few seconds the first time.")
        self.views.setCurrentWidget(self.notice)
        background.run(self, engine_info.load, self._engines_loaded, self._engines_failed)

    def _engines_failed(self, exc: Exception) -> None:
        self._loading_engines = False
        self._fail("The analysis modules could not be read", exc)

    def _fail(self, title: str, exc: Exception) -> None:
        self.notice.set("error", title, f"{exc or type(exc).__name__}. The details are in the log.", ("Try again", self.refresh))
        self.views.setCurrentWidget(self.notice)

    def _engines_loaded(self, engines: list[EngineInfo]) -> None:
        self._loading_engines = False
        self.engines = engines
        self.combined.set_engines(engines)
        self.results.engines = {e.key: e for e in engines}
        self._set_state(self.state)
        if self.views.currentWidget() is self.notice:
            self.show_view(MODULES)
        if self._after_load is not None:
            kwargs, self._after_load = self._after_load, None
            self.activate(**kwargs)

    def _set_state(self, state: DatasetState) -> None:
        self.state = state
        self.latest_runs = run_facts.latest_by_module(state.runs)
        self.combined.update_state()
        self.module.update_state()
        self.history.update_state()
        if self.views.currentWidget() is self.results and self.results.run_id is not None:
            self.results.show_run(self.results.run_id)

    # ---- which view ----------------------------------------------------------------------------
    @property
    def shown_module(self) -> str | None:
        return self.module.info.key if self.module.info and self.panel.open_key else None

    def show_view(self, key: str) -> None:
        if not self.engines:
            return
        self._came_from = key
        self.chooser.select(key)
        self.views.setCurrentWidget(self.host if key == MODULES else self.history)

    def show_module(self, key: str) -> None:
        info = next((e for e in self.engines if e.key == key), None)
        if info is None:
            return
        self.show_view(MODULES)
        self.panel.set_title("module", info.title)
        self.module.set_engine(info)
        self.panel.open("module")

    def toggle_module(self, key: str) -> None:
        self.panel.close_panel() if key == self.shown_module else self.show_module(key)

    def open_run(self, run_id: int) -> None:
        self.chooser.select(None)
        self.views.setCurrentWidget(self.results)
        self.results.show_run(run_id)

    def _leave_run(self) -> None:
        self.show_view(self._came_from)

    def activate(
        self,
        engine: str | None = None,
        run_id: int | None = None,
        combined: bool = False,
        start: bool = False,
        view: str | None = None,
        **_: Any,
    ) -> None:
        if not self.engines:
            self._after_load = {"engine": engine, "run_id": run_id, "combined": combined, "start": start, "view": view}
            return
        if run_id is not None:
            self.open_run(run_id)
        elif engine:
            self.show_module(engine)
        elif view in (MODULES, RUNS):
            self.show_view(view)
        elif combined:
            self.show_view(MODULES)
            if start:
                self.combined.start()

    # ---- running -------------------------------------------------------------------------------
    def usable(self) -> int:
        return self.state.lights[self.combined.scope.session_id]

    def blocker(self, need: int = 1) -> str | None:
        """Why a run cannot start now, in words for the user."""
        if self.ctx.dataset_id is None:
            return "No exposures yet. Import a folder of exposures first."
        n = self.usable()
        if n == 0:
            return "There are no usable light exposures here. Import some, or restore excluded ones."
        if n < need:
            return f"Needs at least {fmt.count(need, 'light exposure')}. This selection has {n:,}."
        return None

    def submit(self, engines: list[str], combined: bool) -> None:
        ds = self.ctx.dataset_id
        if ds is None:
            return
        self._banner_holder.hide()
        dataset = self.ctx.store.dataset(ds)
        name = default_title(COMBINED) if combined else next(e.title for e in self.engines if e.key == engines[0])
        params = {k: dict(self.ctx.settings.engine_params.get(k, {})) for k in engines}
        self.ctx.jobs.submit(
            AnalysisJob(ds, engines, combined, params, self.combined.scope.session_id),
            f"{name}: {dataset.name if dataset else 'dataset'}",
        )

    def combined_job(self) -> JobInfo | None:
        """The running or waiting combined analysis of this dataset."""
        jobs = self.ctx.jobs.active(AnalysisJob, self.ctx.dataset_id)
        return next((j for j in jobs if isinstance(j.job, AnalysisJob) and j.job.combined), None)

    def job_with(self, engine: str) -> JobInfo | None:
        """The running or waiting job this module is part of, unless its own part has already ended."""
        for j in self.ctx.jobs.active(AnalysisJob, self.ctx.dataset_id):
            live = j.modules.get(engine)
            if live and live.status in ("waiting", "running"):
                return j
        return None

    def _job_news(self, *_: Any) -> None:
        self.combined.update_job()
        self.module.update_state()

    def _job_done(self, info: JobInfo) -> None:
        self._job_news()
        job = info.job
        if not isinstance(job, AnalysisJob) or info.dataset_id != self.ctx.dataset_id or info.outcome != EventKind.FAILED:
            return
        text, _ = run_facts.plain_error(info.message)
        self.banner.show_message("error", f"{info.label.split(':')[0]} stopped. {text} Results of finished modules are kept.",
                                 ("Try again", lambda: self.submit(list(job.engines), job.combined)))  # fmt: skip
        self._banner_holder.show()


class ScopeBox(QWidget):
    """Whole dataset or one session. Only shown when there is a choice."""

    def __init__(self, on_change: Callable[[], Any]):
        super().__init__()
        self.box = QComboBox()
        self.box.setAccessibleName("Exposures to analyse")
        self.box.setMinimumWidth(240)
        guard_wheel(self.box, self)
        self.box.currentIndexChanged.connect(lambda _i: on_change())
        self.setLayout(row(label("Exposures", "dim"), self.box, None, spacing=theme.S3))

    def set_state(self, state: DatasetState) -> None:
        chosen = self.session_id
        self.box.blockSignals(True)
        self.box.clear()
        self.box.addItem(f"Whole dataset ({fmt.count(state.lights[None], 'light exposure')})", None)
        for s in state.sessions:
            self.box.addItem(f"{run_facts.session_name(s)} ({state.lights[s.id]:,})", s.id)
        self.box.setCurrentIndex(max(0, self.box.findData(chosen)))
        self.box.blockSignals(False)
        self.setVisible(len(state.sessions) > 1)

    @property
    def session_id(self) -> int | None:
        return self.box.currentData()


class ModuleRow(QWidget):
    """One module: take part or not, what it looks for, and how it stands. A click opens its details."""

    def __init__(self, info: EngineInfo, page: AnalysisPage, on_toggle: Callable[[], Any]):
        super().__init__()
        self.info, self.page = info, page
        self.is_open = False
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.include = QCheckBox()
        self.include.setAccessibleName(f"Include {info.title} in the combined analysis")
        self.include.setToolTip("Include in the combined analysis")
        self.include.setChecked(info.error is None and info.key not in OPTIONAL)
        self.include.toggled.connect(lambda _v: on_toggle())
        self.title = label(info.title)
        self.title.setFont(theme.ui_font(14))
        self.slow = Tag()
        self.slow.setVisible(info.key in OPTIONAL)
        if info.key in OPTIONAL:
            self.slow.set(OPTIONAL[info.key], "clock", theme.WARN, "Not part of the analysis unless you tick it")
        self.changed = label(role="faint")
        self.purpose = label(info.summary, "dim", wrap=True)
        self.message = label(role="dim", wrap=True)
        self.state = Tag()
        self.when = label(role="faint")
        self.when.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.bar = progress_bar(f"Progress of {info.title}")
        self.bar.setFixedWidth(190)
        self.details = tool("chevron-right", f"Details and settings of {info.title}", lambda: page.toggle_module(info.key))
        words = column(row(self.title, self.slow, self.changed, None, spacing=theme.S3), self.purpose, self.message, spacing=2)
        end = QWidget()
        end.setFixedWidth(210)
        end.setLayout(column(row(None, self.state), row(None, self.bar), self.when, spacing=2))
        lay = row(self.include, words, end, self.details, spacing=theme.S3, margins=(theme.S2, theme.S2, 0, theme.S2))
        lay.setStretch(1, 1)
        lay.setAlignment(self.include, Qt.AlignmentFlag.AlignTop)
        self.setLayout(lay)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.page.toggle_module(self.info.key)

    def paintEvent(self, _event: Any) -> None:
        if self.is_open or self.underMouse():
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.ACCENT_SOFT if self.is_open else theme.ROW_HOVER))
            p.drawRoundedRect(self.rect(), theme.RADIUS, theme.RADIUS)

    def show_state(self, live: ModuleState | None, last: Run | None, n: int, usable: int, changed: int, busy: bool) -> None:
        """``live`` is the module's part in a running job, ``last`` its newest stored run with ``n`` candidates."""
        e = self.info
        self.include.setEnabled(e.error is None and not busy)
        self.changed.setText(f"{fmt.count(changed, 'setting')} changed" if changed else "")
        when, text, role = "", "", "dim"
        self.bar.setVisible(bool(live) and live.status == "running")
        if e.error:
            icon, color, word = "error", theme.ERROR, "Unavailable"
            text, role = e.error, "error"
        elif live:
            icon, color, word = run_facts.look(live.status)
            text = run_facts.plain_error(live.error)[0] or (live.message if live.status == "running" else "")
            role = "error" if run_facts.went_wrong(live.status) else "dim"
            if live.status == "running":
                word = f"Running, {live.fraction:.0%}"
                self.bar.setValue(round(live.fraction * 1000))
            elif live.status == "completed":
                word = fmt.count(live.n_candidates, "candidate") if live.n_candidates else "No candidates"
        elif last:
            icon, color, word = run_facts.look(last.status)
            when = run_facts.when(last.started)
            if last.status == "completed":
                word = fmt.count(n, "candidate") if n else "No candidates"
            text = run_facts.plain_error(last.error)[0]
            role = "error" if run_facts.went_wrong(last.status) else "dim"
        else:
            icon, color, word = run_facts.look("not_run")
        if not e.error and not live and usable and usable < e.min_exposures:
            text = f"Needs {e.min_exposures:,} light exposures, you have {usable:,}. It cannot give a result."
            role = "warn"
        self.state.set(word, icon, color)
        self.when.setText(when)
        self.when.setVisible(bool(when))
        self.message.setText(text)
        self.message.setVisible(bool(text))
        set_prop(self.message, "role", role)


class ModulesView(QWidget):
    """The combined analysis on top, then every module."""

    def __init__(self, page: AnalysisPage):
        super().__init__()
        self.page = page
        self.rows: dict[str, ModuleRow] = {}
        self.job: JobInfo | None = None  # the latest combined job of this dataset, kept after it ends
        self._loaded_runs: list[int] = []
        self._narrowband_said = ""
        band = QFrame()
        band.setProperty("surface", "raised")
        self.scope = ScopeBox(self._scope_changed)
        self.run_button = button("Run combined analysis", self.start, "primary")
        set_prop(self.run_button, "large", True)
        self.cancel_button = button("Cancel", self._cancel)
        self.full = button("Open results", self._open_full)
        self.bring = button("Import exposures", lambda: page.ctx.navigate("datasets", import_now=True), "primary")
        self.about = label("Runs the ticked modules one after the other and links findings that describe the same thing. "
                           "Results are saved as each module finishes, so you can cancel at any time.", "dim", wrap=True)  # fmt: skip
        self.reason = label(role="faint", wrap=True)
        self.narrowband = NoteList()
        self.bar = progress_bar("Progress of the combined analysis")
        words = column(label("Combined analysis", "heading"), self.about, self.reason, self.narrowband, spacing=theme.S1)
        line = row(words, self.full, self.cancel_button, self.run_button, self.bring, spacing=theme.S3)
        line.setStretch(0, 1)
        band.setLayout(column(line, self.bar, self.scope, spacing=theme.S3, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))
        self.module_box = QVBoxLayout()
        self.module_box.setSpacing(1)
        modules = Section("Modules")
        modules.box.addLayout(self.module_box)
        self.findings = Section("Found so far")
        self.table = CandidatesTable(page.ctx)
        self.findings.add(self.table)
        self.findings.hide()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(reading_column(band, self.findings, modules, spacing=theme.S5))

    def forget(self) -> None:
        self.job = None
        self._loaded_runs = []
        self.findings.hide()

    def set_engines(self, engines: list[EngineInfo]) -> None:
        clear_layout(self.module_box)
        self.rows = {}
        for i, e in enumerate(engines):
            if i:
                self.module_box.addWidget(hline())
            r = self.rows[e.key] = ModuleRow(e, self.page, self.update_job)
            self.module_box.addWidget(r)

    def mark(self, key: str | None) -> None:
        for k, r in self.rows.items():
            r.is_open = k == key
            r.update()

    def update_state(self) -> None:
        self.scope.set_state(self.page.state)
        self.update_job()

    def _scope_changed(self) -> None:
        self.update_job()
        self.page.module.update_state()

    def chosen(self) -> list[str]:
        return [k for k, r in self.rows.items() if r.include.isChecked()]

    def start(self) -> None:
        engines = self.chosen()
        if engines and self.page.combined_job() is None and self.page.blocker() is None:
            self.forget()
            self.page.submit(engines, combined=True)
            self.update_job()

    def _cancel(self) -> None:
        if job := self.page.combined_job():
            self.page.ctx.jobs.cancel(job)

    def _last(self) -> Run | None:
        return self.page.latest_runs.get(COMBINED)

    def _open_full(self) -> None:
        if last := self._last():
            self.page.open_run(last.id)

    def update_job(self) -> None:
        page, active, last = self.page, self.page.combined_job(), self._last()
        self.job = active or self.job
        self._show_narrowband()
        blocker = None if active else page.blocker()
        if blocker is None and active is None and self.rows and not self.chosen():
            blocker = "Tick at least one module."
        self.run_button.setVisible(active is None)
        self.run_button.setEnabled(blocker is None and bool(self.rows))
        self.bring.setVisible(active is None and page.usable() == 0 and page.ctx.has_page("datasets"))
        set_prop(self.reason, "role", "warn" if blocker and page.ctx.dataset_id is not None else "faint")
        self.cancel_button.setVisible(active is not None)
        self.bar.setVisible(active is not None)
        self.full.setVisible(active is None and last is not None and last.status != "running")
        if active:
            self.cancel_button.setEnabled(not active.cancelling)
            self.bar.setValue(round(active.fraction * 1000))
            waiting = active is not page.ctx.jobs.current
            running = next((r.info.title for k, r in self.rows.items() if (m := active.modules.get(k)) and m.status == "running"), "")
            self.reason.setText("Waiting for another job to end" if waiting else
                                f"{active.fraction:.0%}. {active.message}" if active.looking_up else
                                f"{active.fraction:.0%} of the analysis" + (f". Now: {running}" if running else ""))  # fmt: skip
        elif blocker:
            self.reason.setText(blocker)
        elif last:
            n, took = page.state.counts.get(last.id, 0), run_facts.took(last)
            found = fmt.count(n, "candidate") if n else "no candidates"
            how = found if last.status == "completed" else f"{run_facts.look(last.status)[2].lower()}, {found}"
            self.reason.setText(f"Last run {run_facts.when(last.started)}: {how}{f', took {took}' if took else ''}. "
                                "Findings of earlier runs are kept as well.")
        else:
            self.reason.setText("Not run on this dataset yet.")
        for key, r in self.rows.items():
            job, stored = page.job_with(key) or active, page.latest_runs.get(key)
            live = job.modules.get(key) if job else None
            r.show_state(live, stored, page.state.counts.get(stored.id, 0) if stored else 0, page.usable(),
                         len(page.ctx.settings.engine_params.get(key, {})), active is not None)  # fmt: skip
        self._load_findings()

    def _show_narrowband(self) -> None:
        state, which = self.page.state, self.scope.session_id
        n = state.narrow[which]
        text = f"{'These' if n == state.lights[which] else 'Some of these'} {NARROWBAND}" if n else ""
        if text != self._narrowband_said:
            self._narrowband_said = text
            self.narrowband.set_texts([text] if text else [])

    def _load_findings(self) -> None:
        """Fetch candidates of every module that has finished, as soon as it has."""
        ids = [m.run_id for m in self.job.modules.values() if m.run_id] if self.job else []
        if ids == self._loaded_runs:
            return
        self._loaded_runs = ids
        store, token = self.page.ctx.store, list(ids)

        def load() -> list[Candidate]:
            found = {c.id: c for i in token for c in store.candidates(run_id=i)}
            return list(found.values())

        def done(items: list[Candidate]) -> None:
            if token == self._loaded_runs:
                self.table.set_candidates(items)
                self.findings.setVisible(bool(items))

        background.run(self, load, done)


class RunsView(QWidget):
    """Every stored run of the dataset, newest first."""

    def __init__(self, page: AnalysisPage):
        super().__init__()
        self.page = page
        self.none = label("No analysis has been run on this dataset yet.", "dim")
        self.note = label("Every run is kept with its settings. The modules of a combined analysis are inside it.", "faint", wrap=True)
        self.list = StateList("All runs of this dataset")
        self.list.opened.connect(page.open_run)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(reading_column(column(self.none, self.note, self.list, spacing=theme.S2), max_width=960))

    def update_state(self) -> None:
        state = self.page.state
        runs = run_facts.top_runs(state.runs)
        self.list.clear()
        for r in runs:
            icon, color, _word = run_facts.look(r.status)
            took = run_facts.took(r)
            text, technical = run_facts.plain_error(r.error)
            line = run_facts.when(r.started) + (f", took {took}" if took else "") + (f". {text}" if text else "")
            self.list.add_row(default_title(r.engine), line, r.id, run_facts.found_text(r, state.counts),
                              icons.pixmap(icon, color, 16), color if run_facts.went_wrong(r.status) else "", technical)  # fmt: skip
        self.list.fit_height()
        for w, on in ((self.list, bool(runs)), (self.note, bool(runs)), (self.none, not runs)):
            w.setVisible(on)
