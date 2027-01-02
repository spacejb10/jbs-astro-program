"""One stored run: what came out first, then everything that belongs to it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QHeaderView, QSizePolicy, QVBoxLayout, QWidget

from ..core.models import Candidate, Run
from ..engines.registry import OPTIONAL
from ..reporting.text import column_title
from . import format as fmt
from . import icons, run_facts, theme
from .background import Latest
from .candidates_table import CandidatesTable
from .context import AppContext
from .engine_info import EngineInfo, default_title
from .figure_strip import GroupedValues
from .kit import Fold, Tag
from .run_facts import COMBINED
from .state_list import StateList
from .widgets import (
    KeyValues,
    NoteList,
    RecordsModel,
    Scroll,
    Section,
    button,
    clear_layout,
    column,
    label,
    make_table,
    plain_tip,
    row,
)

NOTHING = {
    "completed": "Nothing met this run's detection thresholds. That does not show that nothing is there.",
    "running": "The run has not finished yet.",
    "interrupted": "The run stopped before it finished, so this says nothing about what is there. Run it again.",
}


class RunView(Scroll):
    def __init__(self, ctx: AppContext, on_back: Callable[[], Any]):
        inside = QWidget()
        inside.setMaximumWidth(theme.MAX_CONTENT)
        outer = QWidget()
        outer.setLayout(row(inside, None, spacing=0, margins=(theme.S5, theme.S4, theme.S5, theme.S5)))
        outer.layout().setStretch(0, 1000)  # type: ignore[union-attr]
        super().__init__(outer)
        self.ctx = ctx
        self.run_id: int | None = None
        self.engines: dict[str, EngineInfo] = {}
        back = button("Back to the modules and runs", on_back, "quiet", "back")
        back.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._lay = QVBoxLayout()
        self._lay.setSpacing(theme.S4)
        inside.setLayout(column(back, self._lay, None, spacing=theme.S3))
        self._latest = Latest(self)

    def minimumSizeHint(self) -> QSize:
        return QSize(320, 80)

    def show_run(self, run_id: int) -> None:
        if run_id != self.run_id:
            clear_layout(self._lay)
            self.verticalScrollBar().setValue(0)
        self.run_id = run_id
        store = self.ctx.store

        def load(_wanted: Any) -> tuple[Run | None, list[Run], list[Candidate], dict[int, int]]:
            run = store.run(run_id)
            children = store.runs(parent_id=run_id) if run and run.engine == COMBINED else []
            counts = run_facts.run_counts(store, run.dataset_id) if run else {}
            return run, children[::-1], store.candidates(run_id=run_id), counts

        self._latest.run(load, lambda r: self._build(*r), self._failed)

    def _failed(self, exc: Exception) -> None:
        clear_layout(self._lay)
        self._lay.addWidget(NoteList([f"This run could not be read: {exc}"], "error"))

    # ---- content -------------------------------------------------------------------------------
    def _build(self, run: Run | None, children: list[Run], candidates: list[Candidate], counts: dict[int, int]) -> None:
        clear_layout(self._lay)
        add = self._lay.addWidget
        if run is None:
            add(label("This run is no longer stored.", "dim"))
            return
        add(self._head(run, len(candidates)))
        error, technical = run_facts.plain_error(run.error)
        if error:
            notes = NoteList([error], "error" if run_facts.went_wrong(run.status) else "info")
            notes.setToolTip(plain_tip(technical))
            add(notes)
        if run.warnings:
            add(NoteList(run.warnings, "warn"))
        if candidates:
            found = Section("Possible findings")
            found.add(label("For you to check. The evidence label is not a probability.", "faint", wrap=True))
            table = CandidatesTable(self.ctx)
            table.set_candidates(candidates)
            found.add(table)
            add(found)
        if children:
            add(self._children(children, counts))
            if left := self._left_out(run, children):
                add(NoteList([left], "info"))
        folds = [f for f in (
            self._summary(run) if not children else None,
            self._texts("Notes", [] if children else run.notes),
            self._texts("Limitations", run.limitations),
            *(self._table(name, records) for name, records in run.tables.items() if records),
            self._settings(run),
        ) if f is not None]  # fmt: skip
        holder = QWidget()
        holder.setLayout(column(*folds, spacing=0))
        add(holder)

    def _head(self, run: Run, n: int) -> QWidget:
        icon, color, word = run_facts.look(run.status)
        took = run_facts.took(run)
        facts = [run_facts.when(run.started)] + ([f"took {took}"] if took else [])
        if run.engine != COMBINED:
            facts.append(f"module version {run.engine_version}")
        facts.append(f"run {run.id}")
        if n:
            outcome = f"{word}. {fmt.count(n, 'possible finding')} for you to check."
        else:
            outcome = f"{word}. {NOTHING.get(run.status, 'No candidates were recorded.')}"
        said = label(outcome, wrap=True)
        mark = Tag("", icon, color)
        line = row(mark, said, spacing=theme.S2)
        line.setStretch(1, 1)
        buttons = []
        if run.parent_id is not None:
            buttons.append(button("Open the combined run", lambda: self.show_run(run.parent_id or run.id)))
        if self.ctx.has_page("reports") and run.status != "running":
            buttons.append(button("Make a report", lambda: self.ctx.navigate("reports", run_id=run.id), icon="reports"))
        top = row(label(self.title_of(run.engine), "title", wrap=True), *buttons, spacing=theme.S3)
        top.setStretch(0, 1)
        head = QWidget()
        head.setLayout(column(top, line, label(", ".join(facts), "faint", wrap=True), spacing=theme.S1))
        return head

    def title_of(self, engine: str) -> str:
        return self.engines[engine].title if engine in self.engines else default_title(engine)

    def _children(self, children: Sequence[Run], counts: dict[int, int]) -> QWidget:
        s = Section("Modules of this run")
        listing = StateList("Modules of this run")
        listing.opened.connect(self.show_run)
        for r in children:
            icon, color, _word = run_facts.look(r.status)
            wrong = run_facts.went_wrong(r.status)
            text, technical = run_facts.plain_error(r.error)
            listing.add_row(self.title_of(r.engine), text, r.id, run_facts.found_text(r, counts), icons.pixmap(icon, color, 16),
                            color if wrong else "", technical or text)  # fmt: skip
        listing.fit_height()
        s.add(listing)
        return s

    def _left_out(self, run: Run, children: Sequence[Run]) -> str:
        """A slow module that was not ticked, so that nobody takes its silence for a result."""
        asked = run.params.get("modules") or [r.engine for r in children]
        names = [self.title_of(k) for k in OPTIONAL if k not in asked]
        if not names:
            return ""
        return f"Not searched in this run: {', '.join(names).lower()}. It takes a long time, so it only runs when you tick it on the Analysis page."

    def _summary(self, run: Run) -> Fold | None:
        if not run.summary:
            return None
        f = Fold("Measured in this run", fmt.count(len(run.summary), "value"), is_open=not run.n_candidates)
        values = GroupedValues(300)
        values.set_measurements(run.summary)
        f.add(values)
        return f

    @staticmethod
    def _texts(title: str, texts: Sequence[str]) -> Fold | None:
        if not texts:
            return None
        f = Fold(title, texts[0] if len(texts) == 1 else fmt.count(len(texts), "note"))
        f.add(NoteList(texts, "info"))
        return f

    def _settings(self, run: Run) -> Fold | None:
        if not run.params or run.engine == COMBINED:
            return None
        info = self.engines.get(run.engine)
        params = {p.name: p for p in info.params} if info else {}
        changed = sum(k in params and v != params[k].default for k, v in run.params.items())
        f = Fold("Settings used", f"{changed} different from the default" if changed else "All at their defaults" if params else "")
        kv = KeyValues(300)
        kv.set_rows([(params[k].label if k in params else column_title(k), fmt.number(v), params[k].help if k in params else k)
                     for k, v in run.params.items()])  # fmt: skip
        f.add(kv)
        return f

    @staticmethod
    def _table(name: str, records: list[dict[str, Any]]) -> Fold:
        f = Fold(f"Table: {column_title(name).lower()}", fmt.count(len(records), "row"))
        view = make_table(RecordsModel(records, {k: column_title(k) for r in records[:200] for k in r}))
        view.setAccessibleName(column_title(name))
        view.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        view.resizeColumnsToContents()
        view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        view.setFixedHeight(theme.ROW_H * min(12, len(records)) + 48)
        f.add(view)
        return f
