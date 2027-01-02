"""Candidates page: filter the findings, study one in full, compare a few, and record what you decided."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QItemSelectionModel, QSize, Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QWidget,
)

from ..core.models import Candidate, Category, Exposure, Measurement, Run, Sighting, Status
from ..reporting import identity as idn
from ..reporting.content import INTEREST, surest_first
from ..worker.jobs import CatalogueJob
from . import exports, kit, names, theme
from . import format as fmt
from .background import Latest, run
from .candidate_compare import ComparisonView
from .candidate_detail import Detail, DetailView, catalogue_blocker, first_position, kind_and_state
from .candidate_groups import Group, GroupedModel, is_stale, is_uncertain, members_of, row_key
from .choices import Choice, ChoiceMenu
from .context import AppContext
from .dashboard import IN_THE_SKY
from .fit_row import FitRow
from .flow import FlowRow
from .jobs import JobInfo
from .page import Page
from .registry import PageEntry
from .rows import RowColumn
from .viewer_canvas import symbol_pixmap
from .widgets import Dialog, button, column, hline, inform, label, make_table, row

OPEN = "open"
MAX_COMPARED = 4
NARROW = 900  # below this the list and the details take turns
_ORDER = {"high": 0, "medium": 1, "low": 2}
EXPORTS = (("csv", "Tables (zip of CSV files)"), ("json", "Everything (JSON)"))
ONLY_TRACES = "Everything here looks like traces of the camera or of something that flew past, not of the stars. You need not go through it."
NOT_REAL = "Not real"  # the reason that is recorded by the button of the same name
DONE = {Status.REVIEWED: "marked as reviewed", Status.FOLLOW_UP: "marked for follow-up", Status.NEW: "opened again", Status.DISMISSED: "dismissed"}

COLUMNS = (
    RowColumn("Number", lambda c: c.uid or "Uncertain", width=126, icon=lambda c: symbol_pixmap(c.category), tip=lambda c: names.kind_name(c.category)),
    RowColumn("Finding", names.list_title, width=188, tip=lambda c: c.title),
    RowColumn("Evidence", lambda c: kit.EVIDENCE_WORDS.get(c.quality, c.quality), lambda c: _ORDER.get(c.quality, 9), width=108,
              tip=lambda c: "\n".join(c.quality_reasons), icon=lambda c: kit.evidence_pixmap(c.quality)),
    RowColumn("Review", lambda c: fmt.STATUS_LABELS.get(c.status, c.status), width=78, tip=lambda c: c.status_reason or ""),
)  # fmt: skip


@dataclass(slots=True)
class Loaded:
    candidates: list[Candidate] = field(default_factory=list)
    exposures: dict[int, Exposure] = field(default_factory=dict)
    searched: bool = False  # an analysis has completed
    newest: dict[str, int] = field(default_factory=dict)  # the last completed run of each module
    uncertain: list[Candidate] = field(default_factory=list)  # lines the last search for trails could not decide on
    warning: str = ""  # that it found an unlikely number of trails


def uncertain_lines(run: Run) -> list[Candidate]:
    """As candidates, so that they can be shown like one. They have no number and are not stored."""
    out = []
    for n, r in enumerate(run.tables.get("uncertain", [])):
        x1, y1, x2, y2 = (r[k] for k in ("x1", "y1", "x2", "y2"))
        shape = {"type": "line", "x1": x1, "y1": y1, "x2": x2, "y2": y2}
        out.append(Candidate(
            Category.SATELLITE, f"Uncertain line in {r['file']}", "", "low", [str(r["why"])],
            [Sighting(r["exposure_id"], (x1 + x2) / 2, (y1 + y2) / 2, shape=shape)], f"uncertain:{run.id}:{n}",
            measurements=[
                Measurement("Length", r["length_px"], "px"), Measurement("Width", r["width_px"], "px"),
                Measurement("Strength", r["sigma"], "sigma"), Measurement("Strength needed", r["required_sigma"], "sigma"),
                Measurement("Share of its light also in other exposures", r["share_in_other_exposures"]),
            ],
            extra={"uncertain": True}, engine=run.engine, run_id=run.id,
        ))  # fmt: skip
    return out


def passes(c: Candidate, words: Sequence[str], category: str, status: str, quality: str, engine: str) -> bool:
    """Empty filters let everything through."""
    if (category and c.category != category) or (quality and c.quality != quality) or (engine and c.engine != engine):
        return False
    if status == OPEN and c.status == Status.DISMISSED:
        return False
    if status and status != OPEN and c.status != status:
        return False
    i = idn.identity(c) or {}
    known = " ".join(map(str, (i.get("star") or "", *(i.get("names") or []))))
    text = f"{c.uid} {c.title} {fmt.category(c.category)} {c.engine} {c.status_reason or ''} {idn.class_label(c)} {known}".casefold()
    return all(w in text for w in words)


def ask_long_text(parent: QWidget, title: str, text: str, action: str, required: str) -> str | None:
    d = Dialog(parent, title, text, action)
    box = QPlainTextEdit()
    box.setAccessibleName(title)
    box.setFixedHeight(96)
    box.setTabChangesFocus(True)
    d.fields.addWidget(box)
    d.validate = lambda: None if box.toPlainText().strip() else required
    box.setFocus()
    return box.toPlainText().strip() if d.exec() == Dialog.DialogCode.Accepted else None


class Head(QWidget):
    """What is selected, and what can be decided about it. It stays in place while the details scroll."""

    def __init__(self, page: CandidatesPage):
        super().__init__()
        self.page = page
        self.back = button("List", page.show_list, "quiet", "back", "Back to the list")
        self.symbol = QLabel()
        self.number = label(role="strong", selectable=True)
        self.kind = label(role="dim", wrap=True)
        self.title = label(role="heading", wrap=True, selectable=True)
        self.reviewed = button("Mark reviewed", lambda: page._set_status(Status.REVIEWED))
        self.follow = button("Follow up", lambda: page._set_status(Status.FOLLOW_UP), tip="Mark it as worth another look or another night")
        self.reopen = button("Reopen", lambda: page._set_status(Status.NEW), tip="Set it back to New")
        self.not_real = button("Not real", page._not_real, tip="Take it off the list at once. It stays in the records, and you can reopen it")
        self.image = button("Open in viewer", page.detail.open_image, icon="viewer")
        self.curve = button("Light curve", page.detail.open_curve, icon="lightcurves")
        self.more = kit.more_button(tip="More about this candidate")
        first = row(self.back, self.symbol, self.number, self.kind, self.more, spacing=theme.S2)
        first.setStretch(3, 1)
        self.setLayout(column(first, self.title,
                              FlowRow(self.reviewed, self.follow, self.not_real, self.reopen, self.image, self.curve),
                              margins=(theme.S5, theme.S3, theme.S5, theme.S3)))  # fmt: skip
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)

    def show_selection(self, chosen: Sequence[Candidate], has_curve: bool = False) -> None:
        one = chosen[0] if len(chosen) == 1 else None
        self.symbol.setVisible(one is not None)
        self.title.setVisible(one is not None)
        self.kind.setVisible(bool(chosen))
        if one:
            self.symbol.setPixmap(symbol_pixmap(one.category))
            self.number.setText(one.uid or "Uncertain")
            again = " The newest search did not find it again." if is_stale(one, self.page.data.newest) else ""
            self.kind.setText(f"{kind_and_state(one)}.{again}" if again else kind_and_state(one))
            self.title.setText(names.display_title(one))
        else:
            self.number.setText(f"{len(chosen):,} candidates selected" if chosen else "Nothing selected")
            self.kind.setText("The buttons apply to all of them." if chosen else "")
        states = {c.status for c in chosen if c.id is not None}  # nothing can be decided about an uncertain line
        only_dismissed = states == {Status.DISMISSED}
        self.reviewed.setVisible(bool(states - {Status.REVIEWED}) and not only_dismissed)
        self.follow.setVisible(bool(states - {Status.FOLLOW_UP}) and not only_dismissed)
        self.not_real.setVisible(bool(states - {Status.DISMISSED}))
        self.reopen.setVisible(bool(states - {Status.NEW}))
        ctx = self.page.ctx
        self.image.setVisible(one is not None and first_position(one) is not None and ctx.has_page("viewer"))
        self.curve.setVisible(has_curve and ctx.has_page("lightcurves"))
        self.more.setVisible(bool(states))
        if states:
            menu = self.more.menu()
            menu.clear()
            items: list[Any] = [("Add a note", self.page._note)] if one else []
            if states - {Status.DISMISSED}:
                items.append(("Dismiss with a reason", self.page._dismiss))
            if one and one.run_id is not None and ctx.has_page("analysis"):
                items.append(("Open the analysis run", lambda: ctx.navigate("analysis", run_id=one.run_id)))
            kit.fill_menu(menu, items)
        flow = self.reviewed.parentWidget()
        flow.setFixedHeight(max(1, flow._arrange(max(60, flow.width()))))  # type: ignore[union-attr]
        flow.setVisible(bool(chosen))


class CandidatesPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.data = Loaded()
        self._detail_task = Latest(self)
        self._goto: int | None = None
        self._ask: dict[str, Any] | None = None  # filters another page asked for
        self._next: Any = None  # the line of the candidate to go to once a decision has been saved
        self._ready = False
        self._reading = False  # in a narrow window: the details are shown instead of the list
        self.model = GroupedModel(COLUMNS)
        self.table = make_table(self.model)
        self.table.setAccessibleName("Candidates")
        self.table.setMinimumWidth(180)
        self.table.setIconSize(QSize(16, 16))
        head = self.table.horizontalHeader()
        for i, c in enumerate(COLUMNS):
            self.table.setColumnWidth(i, c.width)
        head.setStretchLastSection(False)
        head.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        head.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._selection_changed())
        self.table.clicked.connect(lambda i: self._opened(i.row()))
        self.table.activated.connect(lambda i: self._opened(i.row(), by_key=True))
        self.warning = label(role="dim", wrap=True)
        self.warning.hide()
        self.uncertain = QCheckBox("Show uncertain ones")
        self.uncertain.setToolTip("Lines too weak or too doubtful to count as findings. They get no number and are in no report.")
        self.uncertain.toggled.connect(lambda _on: self._filter())
        self.uncertain.hide()
        self.count = label(role="faint", wrap=True)
        self.saved = exports.SavedNote()
        self.did = label(role="dim")
        self.go_back = button("Go back to it", lambda: None, "link")
        self.did_row = QWidget()
        self.did_row.setLayout(row(self.did, self.go_back, None))
        self.did_row.hide()
        self.left = QWidget()
        foot = column(self.warning, self.did_row, self.count, self.uncertain, self.saved, spacing=theme.S1, margins=(theme.S3, theme.S2, theme.S3, theme.S2))
        self.left.setLayout(column(self.table, hline(), foot, spacing=0))
        self.left.layout().setStretch(0, 1)  # type: ignore[union-attr]
        self.detail = DetailView(ctx, self._check)
        self.comparison = ComparisonView(ctx, self._show_only)
        self.side = QStackedWidget()
        self.side.addWidget(self.detail)
        self.side.addWidget(self.comparison)
        self.head = Head(self)
        self.right = QWidget()
        self.right.setLayout(column(self.head, hline(), self.side, spacing=0))
        self.right.layout().setStretch(2, 1)  # type: ignore[union-attr]
        self._build_tools()
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.addWidget(self.left)
        self.split.addWidget(self.right)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 1)
        self.split.setChildrenCollapsible(False)
        self.split.setSizes(kit.recall("candidates.split", [520, 540]))
        self.split.splitterMoved.connect(lambda *_: kit.remember("candidates.split", self.split.sizes()))
        self.body.addWidget(self.split, 1)
        ctx.jobs.finished.connect(self._job_finished)
        ctx.settings_changed.connect(self._reload_detail)
        self._selection_changed()

    # ---- tools and filters ---------------------------------------------------------------------
    def _build_tools(self) -> None:
        self.stepper = kit.Stepper("candidate")
        self.stepper.stepped.connect(self.step)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search number, title or star")
        self.search.setAccessibleName("Search candidates")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(120)
        self.search.setMaximumWidth(300)
        self.search.textChanged.connect(lambda _t: self._filter())
        self.export = exports.menu_button("Export", EXPORTS, self._export)
        self.export.setToolTip("Save the selected candidates to a file")
        self.report = button("Report", self._report, icon="reports", tip="Write a report about the selected candidates")

        def shrink(on: bool) -> None:
            self.report.setText("" if on else "Report")
            self.report.setVisible(self.ctx.has_page("reports"))

        self.bar = FitRow(self.stepper, self.search, None, self.export, self.report, steps=[lambda: shrink(False), lambda: shrink(True)])
        self.bar.layout().setStretch(1, 100)  # type: ignore[attr-defined]
        self.report.setAccessibleName("Report")
        self.tool_row.addWidget(self.bar, 1)

        self.category = kit.ChipRow("Category")
        self.category.chosen.connect(lambda _k: self._filter())
        self.status = QComboBox()
        self.status.setAccessibleName("Review state")
        self.status.setToolTip("Review state")
        for key, title in ((OPEN, "Not dismissed"), ("", "Any review state"), *fmt.STATUS_LABELS.items()):
            self.status.addItem(title, str(key))
        self.status.currentIndexChanged.connect(lambda _i: self._filter())
        self.quality = Choice("Evidence", [("", "Any"), *kit.EVIDENCE_WORDS.items()])
        self.engine = Choice("Module", [("", "All")])
        self.more = kit.menu_button("More filters", kind="quiet")
        for choice in (self.quality, self.engine):
            self.more.menu().addMenu(ChoiceMenu(choice, self.more))
            choice.changed.connect(self._filter)
        self.clear = button("Clear filters", self._clear_filters, "link")
        self.filters = QWidget()
        lay = row(self.category, self.status, self.more, self.clear, margins=(theme.S4, theme.S2, theme.S4, theme.S2))
        lay.setStretch(0, 1)
        for w in (self.status, self.more, self.clear):
            lay.setAlignment(w, Qt.AlignmentFlag.AlignTop)
        self.filters.setLayout(lay)
        self.filters.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.body.addWidget(self.filters)
        self.body.addWidget(hline())

    def show_empty(self, title: str, body: str, *actions: tuple[str, Callable[[], Any]]) -> None:
        self.bar.hide()
        super().show_empty(title, body, *actions)

    def show_content(self) -> None:
        self.bar.show()
        super().show_content()

    def _set_filters(self, category: str = "", status: str = OPEN) -> None:
        for w in (self.search, self.status):
            w.blockSignals(True)
        self.search.clear()
        self.category.select(category)
        self.status.setCurrentIndex(max(0, self.status.findData(status)))
        self.quality.set("")
        self.engine.set("")
        for w in (self.search, self.status):
            w.blockSignals(False)

    def _clear_filters(self) -> None:
        self._set_filters()
        self._filter()

    def _show_chips(self) -> None:
        """Counts follow the review state, so that a chip never promises more than it shows."""
        state = self.status.currentData() or ""
        counts = Counter(c.category for c in self.data.candidates if passes(c, [], "", state, "", ""))
        kinds = [k for k in dict.fromkeys([*INTEREST, *counts]) if counts[k] or k == self.category.key]
        chips = [("", "All", sum(counts.values()))] + [(str(k), names.kind_name(k, short=True), counts[k]) for k in kinds]
        self.category.set_chips(chips, self.category.key or "")

    # ---- data ----------------------------------------------------------------------------------
    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self._ready, self._reading, self._next = False, False, None
        self.data = Loaded()
        self.model.opened.clear()
        self.model.set_rows([])
        self.saved.hide()
        self.did_row.hide()
        self.refresh()

    def refresh(self) -> None:
        ds, store = self.ctx.dataset_id, self.ctx.store
        if ds is None:
            self.show_no_data()
            return
        self._ready = False  # a page that is asked for a new candidate now must wait for this

        def load(_wanted: Any) -> Loaded:
            exposures = store.exposures(ds)
            for e in exposures:
                e.header = {}
            done = [r for r in store.runs(ds) if r.status == "completed"]  # newest first
            newest = {r.engine: r.id for r in reversed(done)}
            trails = next((r for r in done if r.engine == "satellite"), None)
            return Loaded(
                surest_first(store.candidates(ds)), {e.id: e for e in exposures if e.id is not None}, bool(done), newest,
                uncertain_lines(trails) if trails else [],
                next((w for w in trails.warnings if "unlikely number" in w), "") if trails else "",
            )  # fmt: skip

        self.latest.run(load, self._loaded, lambda exc: self.show_empty("The candidates could not be read", str(exc), ("Try again", self.refresh)))

    def _loaded(self, data: Loaded) -> None:
        self.data, self._ready = data, True
        self.model.newest = data.newest
        traces = bool(data.candidates) and not any(c.category in IN_THE_SKY for c in data.candidates)
        said = " ".join(x for x in (ONLY_TRACES if traces else "", data.warning) if x)
        self.warning.setText(said)
        self.warning.setVisible(bool(said))
        self.uncertain.setText(f"Show uncertain ones ({len(data.uncertain):,})")
        self.uncertain.setVisible(bool(data.uncertain))
        if not data.candidates:
            self._goto = None
        if not data.exposures:
            self.show_no_data()
            return
        if not data.candidates and not data.uncertain:
            go = [("Go to analysis", lambda: self.ctx.navigate("analysis"))] if self.ctx.has_page("analysis") else []
            if data.searched:
                text = "The completed analyses found nothing above their thresholds. That does not show that nothing is there."
            else:
                text = "Nothing has been searched for yet. Run an analysis to look for candidates in your exposures."
            self.show_empty("No candidates have been recorded", text, *go)
            return
        self.show_content()
        self.engine.set_items([("", "All"), *((k, names.module_name(k)) for k in sorted({c.engine or "" for c in data.candidates}))])
        if self._ask is not None:
            ask, self._ask = self._ask, None
            self._set_filters(**ask)
        self._filter()
        if self._goto is not None:
            wanted, self._goto = self._goto, None
            self._show_only(wanted)

    def _filter(self) -> None:
        places = self._selected_rows()
        kept = {row_key(self.model.rows[n]) for n in places}
        following, self._next = self._next, None
        if following is not None:
            kept = {following}
        words = self.search.text().casefold().split()
        args = [self.category.key or "", self.status.currentData() or "", self.quality.key, self.engine.key]
        found = [c for c in self.data.candidates if passes(c, words, *args)]
        doubtful = [c for c in self.data.uncertain if passes(c, words, args[0], "", *args[2:])] if self.uncertain.isChecked() else []
        self.model.set_rows([*found, *doubtful])
        rows, total = self.model.rows, len(self.data.candidates)
        text = fmt.count(total, "candidate") if len(found) == total else f"{len(found):,} of {fmt.count(total, 'candidate')}"
        self.count.setText(f"{text}. Select 2 to {MAX_COMPARED} to compare them.")
        self._show_chips()
        extra = sum(bool(c.key) for c in (self.quality, self.engine))
        self.more.setText(f"More filters ({extra})" if extra else "More filters")
        self.clear.setVisible(bool(extra or words or self.category.key or self.status.currentData() != OPEN))
        again = [n for n, r in enumerate(rows) if row_key(r) in kept]
        nearby = [min(places[0], len(rows) - 1)] if places and rows else [0]  # what was selected has left the list
        self._select(again or (nearby if rows else []))

    def _selected_rows(self) -> list[int]:
        return sorted(i.row() for i in self.table.selectionModel().selectedRows())

    def _select(self, rows: Sequence[int]) -> None:
        m = self.table.selectionModel()
        m.blockSignals(True)
        m.clearSelection()
        for n in rows:
            m.select(self.model.index(n, 0), QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
        if rows:
            m.setCurrentIndex(self.model.index(rows[0], 0), QItemSelectionModel.SelectionFlag.NoUpdate)
        m.blockSignals(False)
        self.table.viewport().update()
        if rows:
            self.table.scrollTo(self.model.index(rows[0], 0))
        self._selection_changed()

    def selected(self) -> list[Candidate]:
        """Every candidate that is selected. A selected group stands for all of its members."""
        chosen = [c for n in self._selected_rows() for c in members_of(self.model.rows[n])]
        return list({id(c): c for c in chosen}.values())

    def _opened(self, n: int, by_key: bool = False) -> None:
        """A click or the Enter key on a line: groups open and close, a candidate is read."""
        r = self.model.rows[n]
        if not isinstance(r, Group):
            self._read()
            return
        # A double click also "activates" the line, after its first click has already opened the group.
        if by_key and QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            return
        if QApplication.keyboardModifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            return  # selecting several lines
        self.model.toggle(r)
        self._select([next(i for i, x in enumerate(self.model.rows) if row_key(x) == r.key)])

    def _after(self, n: int, by: int = 1) -> int | None:
        """The next line to look at. The members of an open group are visited one by one, without their heading."""
        n += by
        while 0 <= n < len(self.model.rows):
            r = self.model.rows[n]
            if not (isinstance(r, Group) and r.is_open):
                return n
            n += by
        return None

    def step(self, by: int) -> None:
        rows = self._selected_rows()
        n = self._after((rows[0] if by < 0 else rows[-1]) if rows else -1, by if rows else 1)
        if n is not None:
            self._select([n])

    def _show_only(self, candidate_id: int) -> None:
        if not any(c.id == candidate_id for c in self.model.items):
            self._set_filters(status="")  # the wanted candidate is hidden by a filter
            self._filter()
        n = self.model.reveal(candidate_id)
        if n is not None:
            self._select([n])
            self._read()
        else:
            self._select([])
            self.detail.say("That candidate is not in this dataset", "It may belong to another dataset, or was merged with a duplicate.")
            self._read()

    def activate(self, candidate_id: int | None = None, category: str | None = None, status: str | None = None, **_: Any) -> None:
        """Open one candidate, or the list of one kind or review state."""
        if category is not None or status is not None:
            self._ask = {"category": category or "", "status": status or OPEN}
            self._reading = False
            if self._ready and not self.is_empty:
                ask, self._ask = self._ask, None
                self._set_filters(**ask)
                self._filter()
                self._arrange()
        if candidate_id is None:
            return
        if not self._ready:
            self._goto = candidate_id
        elif not self.is_empty:
            self._show_only(candidate_id)

    # ---- list and details ----------------------------------------------------------------------
    @property
    def narrow(self) -> bool:
        return 0 < self.width() < NARROW

    def _read(self) -> None:
        """In a narrow window: go on from the list to the details."""
        if not self._reading:
            self._reading = True
            self._arrange()

    def show_list(self) -> None:
        self._reading = False
        self._arrange()
        self.table.setFocus()

    def _arrange(self) -> None:
        narrow = self.narrow
        self.left.setVisible(not narrow or not self._reading)
        self.right.setVisible(not narrow or self._reading)
        self.filters.setVisible(not narrow or not self._reading)
        self.head.back.setVisible(narrow)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._arrange()

    # ---- the selection -------------------------------------------------------------------------
    def _selection_changed(self) -> None:
        chosen, rows = self.selected(), self._selected_rows()
        stored = [c for c in chosen if c.id is not None]
        self.export.setEnabled(bool(stored))
        self.report.setEnabled(bool(stored))
        self.stepper.set_position(rows[0] if len(rows) == 1 else None, len(self.model.rows))
        self.head.show_selection(chosen, bool(len(chosen) == 1 and chosen[0].lightcurve_key))
        if len(chosen) == 1:
            self._load_detail(chosen[0])
            return
        self._detail_task.cancel()
        if len(rows) == 1:
            group = self.model.rows[rows[0]]
            self.side.setCurrentWidget(self.detail)
            self.detail.say(f"{len(chosen):,} similar findings: {group.title}", self._about(group))
            return
        if 2 <= len(chosen) <= MAX_COMPARED:
            self.comparison.show_candidates(chosen, self.data.exposures)
            self.side.setCurrentWidget(self.comparison)
            return
        self.side.setCurrentWidget(self.detail)
        if chosen:
            kinds = Counter(names.kind_name(c.category) for c in chosen)
            self.detail.say("What is selected", "\n".join(f"{n:,}  {k}" for k, n in kinds.most_common())
                            + f"\n\nSelect up to {MAX_COMPARED} to compare them side by side.")  # fmt: skip
        elif self.data.candidates and not self.model.rows:
            self.detail.say("No candidate matches the filters", "Clear the search or choose other filters above.")
        else:
            self.detail.say("No candidate selected", "Choose one from the list.")

    @staticmethod
    def _about(group: Group) -> str:
        n, first = len(group.members), group.members[0]
        if is_uncertain(first):
            return f"{names.opening(first)} Click the line in the list to see each of the {n:,}."
        text = f"The first of them: {names.opening(first)}\n\nClick the line in the list to see each of the {n:,}. The buttons above apply to all of them."
        if group.key[0] == "stale":
            text = f"The newest search with this module did not find them again. They come from an earlier one.\n\n{text}"
        return text

    def _reload_detail(self) -> None:
        if len(chosen := self.selected()) == 1:
            self._load_detail(chosen[0])

    def _load_detail(self, c: Candidate) -> None:
        store = self.ctx.store

        def load(_wanted: Any) -> Detail:
            if c.id is None:
                return Detail(c)
            fresh = store.candidate(c.id) or c
            return Detail(fresh, store.history(candidate_id=c.id), store.lightcurve_for(fresh))

        def done(d: Detail) -> None:
            self.head.show_selection([d.candidate], d.curve is not None)
            self.detail.show_detail(d, self.data.exposures)
            self.side.setCurrentWidget(self.detail)

        self._detail_task.run(load, done, lambda exc: self.detail.say("This candidate could not be read", str(exc)))

    # ---- review --------------------------------------------------------------------------------
    def _write(self, work: Callable[[], None], done: Callable[[], None] = lambda: None) -> None:
        """The analysis process may hold the database for a moment, so even short writes leave the UI thread."""

        def saved(_r: Any) -> None:
            done()
            self.ctx.data_changed.emit()

        run(self, work, saved, lambda exc: inform(self.window(), "Not saved", str(exc)))

    def _set_status(self, status: Status | str, reason: str | None = None) -> None:
        """For everything that is selected. Afterwards the next one in the list is shown."""
        chosen, store = [c for c in self.selected() if c.id is not None and c.status != status], self.ctx.store
        if not chosen:
            return
        ids = [c.id for c in chosen if c.id is not None]
        before = [(c.id, c.status, c.status_reason) for c in chosen if c.id is not None]
        n = self._after(self._selected_rows()[-1])
        while n is not None and all(c.id in ids for c in members_of(self.model.rows[n])):  # a group with its members open
            n = self._after(n)
        after = None if n is None else row_key(self.model.rows[n])

        def undo() -> None:
            def put_back() -> None:
                for i, old, why in before:
                    store.set_status(i, old, why)

            self._write(put_back, self.did_row.hide)

        def work() -> None:
            for i in ids:
                store.set_status(i, status, reason)

        def done() -> None:
            self._next = after
            who = chosen[0].uid if len(chosen) == 1 else fmt.count(len(chosen), "candidate")
            self.did.setText(f"{who} {DONE[Status(status)]}.")
            self.go_back.clicked.disconnect()
            alone = len(chosen) == 1
            self.go_back.setText("Go back to it" if alone else "Undo")
            self.go_back.clicked.connect(lambda _c=False, i=ids[0]: self._show_only(i) if alone else undo())
            self.go_back.setVisible(not alone or after is not None or status == Status.DISMISSED)
            self.did_row.show()

        self._write(work, done)

    def _not_real(self) -> None:
        self._set_status(Status.DISMISSED, NOT_REAL)

    def _dismiss(self) -> None:
        n = sum(c.id is not None for c in self.selected())
        reason = ask_long_text(
            self.window(), "Dismiss this candidate" if n == 1 else f"Dismiss {n:,} candidates",
            f"{'It stays' if n == 1 else 'They stay'} in the records and in reports, with your reason. You can reopen "
            f"{'it' if n == 1 else 'them'} at any time.",
            "Dismiss", "Please record a reason.",
        )  # fmt: skip
        if reason:
            self._set_status(Status.DISMISSED, reason)

    def _note(self) -> None:
        chosen = self.selected()
        text = ask_long_text(self.window(), "Add a note", "Saved with the time. Notes cannot be edited later.", "Add note", "Please write a note.")
        if text and len(chosen) == 1 and (cid := chosen[0].id) is not None:
            self._write(lambda: self.ctx.store.add_note(cid, text))

    # ---- catalogues ----------------------------------------------------------------------------
    def _check(self) -> None:
        d = self.detail.detail
        if d is None or d.candidate.id is None or catalogue_blocker(d.candidate, self.ctx.settings.online_enabled):
            return
        if any(isinstance(j.job, CatalogueJob) and d.candidate.id in j.job.candidate_ids for j in self.ctx.jobs.active(CatalogueJob)):
            return
        self.ctx.jobs.submit(CatalogueJob([d.candidate.id]), f"Catalogue check of {d.candidate.uid}")
        self.detail.catalogue_messages[d.candidate.id] = ["The check is running. Its progress is shown at the foot of the window."]
        self._reload_detail()

    def _job_finished(self, info: JobInfo) -> None:
        if not isinstance(info.job, CatalogueJob):
            return
        messages = [str(m) for m in [*info.payload.get("messages", []), *info.payload.get("errors", [])]]
        if info.outcome != "done":
            messages.append(info.message)
        for cid in info.job.candidate_ids:
            self.detail.catalogue_messages[cid] = messages
        self._reload_detail()

    # ---- export --------------------------------------------------------------------------------
    def _export(self, kind: str) -> None:
        chosen = [c for c in self.selected() if c.id is not None]
        if not chosen:
            return
        from ..reporting.candidates import FORMATS, export_candidates

        name = chosen[0].uid or "candidate" if len(chosen) == 1 else f"{len(chosen)} candidates"
        path = exports.ask_path(self.window(), "Export candidates", name, FORMATS[kind], dict(EXPORTS)[kind])
        if path is None:
            return
        store, ds = self.ctx.store, self.ctx.dataset_id
        files = {i: e.path for i, e in self.data.exposures.items()}
        self.saved.working(f"Saving {path.name}")

        def work() -> Path:
            history = {c.id: store.history(candidate_id=c.id) for c in chosen if c.id is not None}
            out = export_candidates(chosen, path, kind, files=files, history=history)
            store.log("candidates exported", f"{kind.upper()}: {out}", dataset_id=ds)
            return out

        run(self, work, self.saved.saved, self.saved.failed)

    def _report(self) -> None:
        self.ctx.navigate("reports", candidate_ids=[c.id for c in self.selected() if c.id is not None])
