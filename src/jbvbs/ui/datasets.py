"""Datasets page: import exposures, see whether they are ready for analysis, exclude the bad ones."""

from __future__ import annotations

import itertools
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QItemSelection, QItemSelectionModel, QObject, Qt, QTimer
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent, QKeySequence, QResizeEvent, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QSizePolicy,
    QStackedWidget,
    QTableView,
    QWidget,
)

from ..core.models import Dataset, Exposure, Session
from ..ingest.raw import is_raw_name
from ..ingest.scanner import find_files
from ..worker.jobs import ImportJob
from . import dataset_manager, icons, run_facts, theme
from . import exposure_model as em
from . import format as fmt
from .calibration_form import CalibrationForm
from .context import AppContext
from .dataset_manager import DatasetManager
from .dataset_messages import DatasetMessages
from .dataset_panel import ExposurePanel
from .figure_strip import FigureStrip
from .kit import PanelHost, SidePanel, Veil, fill_menu, menu_button, more_button, recall, remember
from .page import Page
from .registry import PageEntry
from .widgets import (
    Dialog,
    EmptyState,
    ask_text,
    button,
    choose,
    column,
    confirm,
    inform,
    label,
    make_table,
    row,
)

UNTOUCHED = "Your files are only read. Nothing here moves, renames, changes or deletes them."
FITS_FILTER = (
    "Exposures (*.fit *.fits *.fts *.fit.gz *.fits.gz *.fit.fz *.fits.fz *.xisf *.cr2 *.cr3 *.nef *.nrw *.arw *.dng *.pef *.orf *.rw2 *.raf);;"
    "All files (*)"
)
REASONS = [
    "Clouds",
    "Tracking or guiding error",
    "Out of focus",
    "Twilight or moonlight",
    "Aircraft",
    "Test exposure",
]
FILE_WIDTH = 200  # the least room for a file name; the table scrolls sideways before it gets narrower


def without_sky(e: Exposure) -> bool:
    """No plate solution, neither from the camera software nor from this application."""
    return e.is_light and not e.excluded and not e.solution and not {"CRVAL1", "CRVAL2", "CTYPE1", "CTYPE2"} <= e.header.keys()


def settings_text(exposures: list[Exposure]) -> tuple[str, str]:
    """The camera, and which settings are the same in all light exposures or differ between them."""
    if not exposures:
        return fmt.NOT_RECORDED, ""
    lights = [e for e in exposures if e.is_light] or exposures
    cameras = Counter(e.camera for e in lights if e.camera)
    camera = ", ".join(cameras) or fmt.NOT_RECORDED
    parts = []
    for name, values in (
        ("exposure times", [fmt.with_unit(e.exposure_s, "s") for e in lights]),
        ("ISO" if all(is_raw_name(e.path) for e in lights) else "gain", [fmt.number(e.gain) for e in lights]),
        ("filter", [e.filter or fmt.NOT_RECORDED for e in lights]),
    ):
        kinds = list(dict.fromkeys(values))
        if len(kinds) > 1:
            parts.append(f"different {name} ({', '.join(kinds[:3])}{', ...' if len(kinds) > 3 else ''})")
        elif kinds == [fmt.NOT_RECORDED]:
            parts.append(f"{name} not recorded")
        else:
            parts.append(kinds[0] if name == "exposure times" else f"{name} {kinds[0]}")
    text = ", ".join(parts)
    return camera, text[:1].upper() + text[1:]


GENERIC = frozenset("light lights sub subs lightframes frames raw raws fits fit images exposures data new".split())
LOOK_S = 2.0  # how long to look for a first usable file before the import is started anyway


def name_for(paths: list[str]) -> str:
    """For a new dataset: the target in the file names, as capture programs write it, else the folder that says something."""
    folder = common_folder(paths)
    try:
        files = [p.name for p in itertools.islice(folder.iterdir(), 200)]
    except OSError:
        files = []
    targets = Counter(m[1].strip() for f in files if (m := re.match(r"lights?[_ ]([A-Za-z][^_]*?)_", f, re.I)))
    if len(targets) == 1:
        return next(iter(targets))
    return next((p.name for p in (folder, *folder.parents) if p.name and p.name.casefold() not in GENERIC), "New dataset")


def nothing_usable(paths: list[str]) -> bool:
    """Whether no file in there can be imported. Gives up after a moment in a very large folder, and then says False."""
    end, failed = time.monotonic() + LOOK_S, []  # type: ignore[var-annotated]
    for path in paths:
        if not Path(path).is_dir():
            if next(find_files([path], False, failed), None):
                return False
            continue
        for folder, _subfolders, _names in os.walk(path):
            if next(find_files([folder], False, failed), None):
                return False
            if time.monotonic() > end:
                return False
    return True


def common_folder(paths: list[str]) -> Path:
    first = Path(paths[0])
    return first if first.is_dir() else first.parent


class DatasetsPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.setAcceptDrops(True)
        self._keep_selection: set[int] = set()
        self._wanted_exposure: int | None = None
        self._loaded_dataset: int | None = None
        self._sessions: list[Session] = []
        self.import_button = menu_button(
            "Import",
            [("Import a folder", self.import_folder), ("Import files", self.import_files)],
            "folder", "primary", f"Subfolders are included (Ctrl+O). {UNTOUCHED}",
        )  # fmt: skip
        self.more = more_button(tip="Manage datasets and sessions")
        self.more.menu().aboutToShow.connect(self._fill_more)
        self.manage = button("Manage", self.manage_datasets, tip="Rename your datasets, or remove some or all of them")
        for item in (None, self.manage, self.import_button, self.more):
            self.tool_row.addStretch(1) if item is None else self.tool_row.addWidget(item)
        self.panel = SidePanel("datasets", width=344)
        self.details = ExposurePanel(ctx)
        self.panel.add("exposure", "Exposure", self.details)
        self.host = PanelHost(self._build_main(), self.panel, replace_below=900)
        self.panel.attach("exposure", self._details_button)
        self.panel.changed.connect(self._selection_changed)
        self.body.addWidget(self.host)
        self.panel.restore()
        self._drop_hint = QLabel("Drop files or folders to import them", self)
        self._drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_hint.setStyleSheet(
            f"background: {theme.ACCENT_SOFT}; border: 2px solid {theme.ACCENT}; font-size: 18px; font-weight: 600;"
        )
        self._drop_hint.hide()
        for keys, action in (("Ctrl+O", self.import_folder), ("Ctrl+F", self.search.setFocus)):
            QShortcut(QKeySequence(keys), self, action, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)

    # ---- construction --------------------------------------------------------------------------
    def _build_main(self) -> QWidget:
        self.messages = DatasetMessages(self.ctx)
        self.strip = FigureStrip(
            "Exposures used", "Total exposure time", "Observed", "Camera", cell=84, stretch=(3, 4, 4, 6)
        )
        self._ready_icon = QLabel()
        self.ready = label(wrap=True)
        self.ready.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.analyse = button("Analyse", self._analyse, icon="analysis")
        self.analyse.setVisible(self.ctx.has_page("analysis"))
        state = QWidget()
        state.setFixedWidth(168)
        self._ready_line = row(self._ready_icon, self.ready, spacing=6)
        self._ready_line.setStretch(1, 1)
        state.setLayout(column(self._ready_line, self.analyse, None, spacing=theme.S2))
        self.summary = QWidget()
        summary = row(self.strip, state, spacing=theme.S5)
        summary.setStretch(0, 1)
        self.summary.setLayout(summary)

        self._none = EmptyState()
        listing = self._build_listing()
        self._area = QStackedWidget()
        self._area.addWidget(listing)
        self._area.addWidget(self._none)
        self.veil = Veil(self._area)
        main = QWidget()
        lay = column(self.messages, self.summary, self._build_filters(), self._area, self._build_actions(),
                     spacing=theme.S3, margins=(theme.S5, theme.S4, theme.S5, theme.S3))  # fmt: skip
        lay.setStretch(3, 1)
        main.setLayout(lay)
        return main

    def _build_filters(self) -> QWidget:
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find by file, time, object, filter or reason")
        self.search.setAccessibleName("Find exposures")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(420)
        self._typing = QTimer(self, singleShot=True, interval=180)
        self._typing.timeout.connect(self._apply_filter)
        self.search.textChanged.connect(lambda _t: self._typing.start())
        self.kind = QComboBox()
        self.kind.setAccessibleName("Status")
        for key, (title, _) in em.FILTERS.items():
            self.kind.addItem(title, key)
        self.kind.currentIndexChanged.connect(lambda _i: self._apply_filter())
        self.session = QComboBox()
        self.session.setAccessibleName("Session")
        self.session.setMinimumWidth(120)
        self.session.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.session.setMinimumContentsLength(18)
        self.session.currentIndexChanged.connect(lambda _i: self._apply_filter())
        self.session.hide()
        self.shown = label(role="dim")
        self.columns = menu_button("Columns", icon="columns", kind="quiet", tip="Choose what the table shows")
        fill_menu(self.columns.menu(), [
            (c.title, lambda on, key=c.key: self._show_column(key, on), self._wants_column(c))
            for c in em.COLUMNS if c.key not in ("start", "file")
        ])  # fmt: skip
        self.filters = QWidget()
        line = row(self.search, self.kind, self.session, self.shown, None, self.columns, spacing=theme.S3)
        line.setStretch(0, 3)
        self.filters.setLayout(line)
        return self.filters

    def _build_listing(self) -> QWidget:
        self.model = em.ExposureModel()
        self.table = make_table(self.model)
        self.table.setAccessibleName("Exposures")
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)  # both ends of a file name tell files apart
        for i, c in enumerate(em.COLUMNS):
            self.table.setColumnWidth(i, c.width)
            self.table.setColumnHidden(i, not self._wants_column(c))
        self.table.horizontalHeader().setSortIndicator(em.AT["start"], Qt.SortOrder.AscendingOrder)
        self.table.selectionModel().selectionChanged.connect(self._selection_changed)
        self.table.doubleClicked.connect(lambda i: self._open_in_viewer(self.model.rows[i.row()]))
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_menu)
        self.table.viewport().installEventFilter(self)
        return self.table

    def _build_actions(self) -> QWidget:
        """Only there while something is selected."""
        self._selected = label()
        self._exclude = button("Exclude", self.exclude_selected, tip="Leave out of every analysis from now on")
        self._restore = button("Restore", self.restore_selected, tip="Use in analysis again")
        self._move = menu_button("Move to session")
        self._move.menu().aboutToShow.connect(lambda: self._fill_move_menu(self._move.menu()))
        self._view = button("Open in image viewer", self._open_selected)
        self._details_button = button("Details", icon="panel")
        self.actions_bar = QWidget()
        self.actions_bar.setLayout(
            row(self._selected, None, self._exclude, self._restore, self._move, self._view, self._details_button)
        )
        self.actions_bar.hide()
        return self.actions_bar

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        for f in self.strip.figures.values():  # on a low window the table needs the lines more than the notes
            f.note.setVisible(bool(f.note.text()) and event.size().height() >= 500)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Resize and watched is self.table.viewport():
            self._fit_columns()  # also when the side panel opens or closes
        return super().eventFilter(watched, event)

    # ---- columns -------------------------------------------------------------------------------
    @staticmethod
    def _wants_column(c: em.Column) -> bool:
        chosen = recall("datasets.columns")
        return c.key in ("start", "file") or (c.key in chosen if isinstance(chosen, list) else c.shown)

    def _show_column(self, key: str, on: bool) -> None:
        self.table.setColumnHidden(em.AT[key], not on)
        remember("datasets.columns", [c.key for i, c in enumerate(em.COLUMNS) if not self.table.isColumnHidden(i)])
        self._fit_columns()

    def _fit_columns(self) -> None:
        """The file name takes what the other columns leave."""
        file = em.AT["file"]
        status, room = em.AT["status"], self.table.viewport().width()
        for i in range(file):
            if i != status and not self.table.isColumnHidden(i):
                room -= self.table.columnWidth(i)
        if not self.table.isColumnHidden(status):
            width = min(em.COLUMNS[status].width, max(130, room - 430))  # a reason fits, where there is room
            self.table.setColumnWidth(status, width)
            room -= width
        self.table.setColumnWidth(file, max(FILE_WIDTH, room))

    # ---- loading -------------------------------------------------------------------------------
    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self._keep_selection.clear()
        self._sessions = []
        self.session.blockSignals(True)
        self.session.clear()
        self.session.blockSignals(False)
        self.model.set_exposures([])
        self._selection_changed()
        self.summary.hide()
        self.messages.set_lost(dataset_id, 0)
        self._area.setCurrentIndex(0)
        if dataset_id is not None:
            self.veil.show_text("Reading the exposures")
        self.refresh()

    def refresh(self) -> None:
        store, ds = self.ctx.store, self.ctx.dataset_id
        self.manage.setVisible(ds is not None)
        if ds is None:
            self.latest.cancel()
            self.veil.lift()
            self.show_empty(
                "No exposures yet",
                "Import a folder of exposures (FITS, XISF, or raw photos from a DSLR) to begin, or drop files and folders anywhere on this page. "
                + UNTOUCHED,
                ("Import a folder", self.import_folder),
                ("Import files", self.import_files),
            )
            return
        self.show_content()
        if self._loaded_dataset == ds:
            self._keep_selection = {e.id for e in self.selected() if e.id is not None} or self._keep_selection

        def load(_wanted: Any) -> tuple[list[Exposure], list[Session], em.Extra, int]:
            exposures = store.exposures(ds)
            lost = sum(without_sky(e) for e in exposures)
            for e in exposures:
                e.header = {}  # full headers are large; the side panel reads the one it shows
            sessions = store.sessions(ds)
            extra = em.Extra({s.id: run_facts.session_name(s) for s in sessions})
            em.measured_by(store.runs(ds), extra)
            return exposures, sessions, extra, lost

        self.latest.run(load, lambda r: self._show(ds, *r), self._show_failure)

    def _show_failure(self, exc: Exception) -> None:
        self.veil.lift()
        self._none.set(
            "error", "The exposures could not be loaded", f"{exc}. The details are in the log.", ("Try again", self.refresh)
        )
        self._area.setCurrentWidget(self._none)

    def _show(self, dataset_id: int, exposures: list[Exposure], sessions: list[Session], extra: em.Extra, lost: int) -> None:
        self._loaded_dataset = dataset_id
        self._sessions = sessions
        self.veil.lift()
        self._fill_sessions(exposures)
        self.model.set_exposures(exposures, extra)
        for w in (self.summary, self.filters):
            w.setVisible(bool(exposures))
        self._show_summary(exposures)
        self.messages.set_lost(dataset_id, lost)
        self._apply_filter()

    def _fill_sessions(self, exposures: list[Exposure]) -> None:
        chosen = self._session_filter()
        self.session.blockSignals(True)
        self.session.clear()
        self.session.addItem("All sessions", em.ALL_SESSIONS)
        for s in self._sessions:
            self.session.addItem(f"{run_facts.session_name(s)} ({s.n_exposures:,})", s.id)
        loose = sum(e.session_id is None for e in exposures)
        if loose and self._sessions:
            self.session.addItem(f"Not in a session ({loose:,})", em.NO_SESSION)
        self.session.setCurrentIndex(max(0, self.session.findData(chosen)))
        self.session.setVisible(self.session.count() > 2)
        self.session.blockSignals(False)

    def _show_summary(self, exposures: list[Exposure]) -> None:
        used = [e for e in exposures if e.is_light and not e.excluded]
        excluded = sum(e.excluded for e in exposures)
        other = len(exposures) - len(used) - excluded
        notes = ([f"{excluded:,} excluded by you"] if excluded else []) + ([f"{other:,} not light exposures"] if other else [])
        self.strip["Exposures used"].show_value(f"{len(used):,} of {len(exposures):,}", ", ".join(notes) or "None excluded")
        timed = [e.exposure_s for e in used if e.exposure_s is not None]
        untimed = len(used) - len(timed)
        self.strip["Total exposure time"].show_value(
            fmt.duration(sum(timed) if timed else None),
            f"{untimed:,} without a recorded time not counted" if untimed and timed else "Of the used exposures",
        )
        dates = sorted(e.date_obs for e in exposures if e.date_obs and e.is_light)  # darks are often taken on another day
        first, last = (fmt.parse_time(d) for d in (dates[0], dates[-1])) if dates else (None, None)
        undated = sum(not e.date_obs for e in exposures)
        span = f"First {first:%H:%M}, last {last:%H:%M} UTC" if first and last else ""
        self.strip["Observed"].show_value(
            fmt.date_range(dates), ", ".join(p for p in (span, f"{undated:,} undated" if undated else "") if p)
        )
        self.strip["Camera"].show_value(*settings_text(exposures), "Camera and settings of the light exposures")
        icon, color = ("done", theme.GOOD) if used else ("warning", theme.WARN)
        self._ready_icon.setPixmap(icons.pixmap(icon, color, 18))
        if used:
            self.ready.setText("Ready for analysis")
        elif any(e.excluded and e.is_light for e in exposures):
            self.ready.setText("Not ready: every light exposure is excluded")
        else:
            self.ready.setText("Not ready: there are no light exposures")
        self.analyse.setVisible(bool(used) and self.ctx.has_page("analysis"))

    # ---- filtering -----------------------------------------------------------------------------
    def _session_filter(self) -> int:
        data = self.session.currentData()
        return em.ALL_SESSIONS if data is None else data

    def _apply_filter(self) -> None:
        keep = {e.id for e in self.selected() if e.id is not None} or self._keep_selection
        self.model.set_filter(self.search.text(), self.kind.currentData(), self._session_filter())
        n, total = self.model.rowCount(), self.model.total
        self.shown.setText(f"{n:,} of {total:,} shown" if n != total else "")
        if n:
            self._area.setCurrentIndex(0)
        elif total:
            self._none.set("search", "No exposures match", "Nothing in this dataset fits the search and the filters.", ("Clear filters", self._clear_filters))
            self._area.setCurrentWidget(self._none)
        elif self._loaded_dataset == self.ctx.dataset_id:
            self._none.set(
                self.icon, "This dataset has no exposures yet",
                f"Import a folder or single files (FITS, XISF, or raw photos from a DSLR), or drop them anywhere on this page. {UNTOUCHED}",
                ("Import a folder", self.import_folder), ("Import files", self.import_files),
            )  # fmt: skip
            self._area.setCurrentWidget(self._none)
        self._select(keep)
        self._keep_selection = set()
        self._fit_columns()
        if self._wanted_exposure is not None and total:
            wanted, self._wanted_exposure = self._wanted_exposure, None
            r = self.model.row_of(wanted)
            if r is not None:
                self.table.selectRow(r)
                self.table.scrollTo(self.model.index(r, 0), QTableView.ScrollHint.PositionAtCenter)

    def _clear_filters(self) -> None:
        for box in (self.kind, self.session):
            box.blockSignals(True)
            box.setCurrentIndex(0)
            box.blockSignals(False)
        self.search.clear()
        self._typing.stop()
        self._apply_filter()

    def _select(self, ids: set[int]) -> None:
        selection = QItemSelection()
        last = len(em.COLUMNS) - 1
        start: int | None = None
        rows = self.model.rows
        for n in range(len(rows) + 1):  # merge neighbours: thousands of single ranges are slow
            hit = n < len(rows) and rows[n].id in ids
            if hit and start is None:
                start = n
            elif not hit and start is not None:
                selection.select(self.model.index(start, 0), self.model.index(n - 1, last))
                start = None
        self.table.selectionModel().select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self._selection_changed()

    def activate(
        self, exposure_id: int | None = None, import_now: bool = False, show: str | None = None, **_: Any
    ) -> None:
        """``show`` is a key of exposure_model.FILTERS."""
        if exposure_id is not None or show in em.FILTERS:
            self._wanted_exposure = exposure_id
            self._clear_filters()
            if show in em.FILTERS:
                self.kind.setCurrentIndex(self.kind.findData(show))
        if import_now:  # after this page has appeared, because the dialog holds everything else up
            QTimer.singleShot(0, self, self.import_folder)

    # ---- selection -----------------------------------------------------------------------------
    def selected(self) -> list[Exposure]:
        return [self.model.rows[i.row()] for i in self.table.selectionModel().selectedRows()]

    def _selection_changed(self, *_: Any) -> None:
        chosen = self.selected()
        was_hidden = self.actions_bar.isHidden()
        self.actions_bar.setVisible(bool(chosen))
        self._exclude.setVisible(any(not e.excluded for e in chosen))
        self._restore.setVisible(any(e.excluded for e in chosen))
        self._view.setVisible(len(chosen) == 1 and self.ctx.has_page("viewer") and self.panel.open_key is None)
        known = [e.exposure_s for e in chosen if e.exposure_s is not None]
        time = f", {fmt.duration(sum(known))}" if known else ""
        left_out = f" ({len(chosen) - len(known):,} without a recorded time)" if known and len(known) < len(chosen) else ""
        self._selected.setText(f"{len(chosen):,} selected{time}{left_out}")
        self.details.show_selection(chosen, self.model.extra)
        if chosen and was_hidden:  # the bar took the place of the last rows
            QTimer.singleShot(0, self, self._keep_in_view)

    def _keep_in_view(self) -> None:
        current = self.table.currentIndex()
        if current.isValid():
            self.table.scrollTo(current)

    def _show_menu(self, pos: Any) -> None:
        if self.selected():
            self._selection_menu().exec(self.table.viewport().mapToGlobal(pos))

    def _selection_menu(self) -> QMenu:
        chosen = self.selected()
        menu = QMenu(self)
        if len(chosen) == 1 and self.ctx.has_page("viewer"):
            menu.addAction("Open in image viewer", self._open_selected)
        if len(chosen) > 1 and self.ctx.has_page("blink"):
            menu.addAction("Blink these", self._blink_selected)
        menu.addAction("Details", lambda: self.panel.open("exposure"))
        menu.addSeparator()
        if any(not e.excluded for e in chosen):
            menu.addAction("Exclude from analysis", self.exclude_selected)
        if any(e.excluded for e in chosen):
            menu.addAction("Restore to analysis", self.restore_selected)
        self._fill_move_menu(menu.addMenu("Move to session"))
        return menu

    def _open_selected(self) -> None:
        chosen = self.selected()
        if len(chosen) == 1:
            self._open_in_viewer(chosen[0])

    def _open_in_viewer(self, e: Exposure) -> None:
        if self.ctx.has_page("viewer"):
            self.ctx.navigate("viewer", exposure_id=e.id)

    def _blink_selected(self) -> None:
        self.ctx.navigate("blink", exposure_ids=[e.id for e in self.selected() if e.id is not None])

    def exclude_selected(self) -> None:
        ids = [e.id for e in self.selected() if not e.excluded and e.id is not None]
        if not ids:
            return
        d = Dialog(
            self,
            f"Exclude {fmt.count(len(ids), 'exposure')} from analysis?",
            "They stay in the dataset and can be restored at any time. The reason is kept in the history and in reports.",
            "Exclude",
        )
        reason = QComboBox()
        reason.setEditable(True)
        reason.addItems(REASONS)
        reason.setCurrentIndex(-1)
        reason.setAccessibleName("Reason")
        if edit := reason.lineEdit():
            edit.setPlaceholderText("Reason, for example clouds")
        d.fields.addWidget(label("Reason", "section"))
        d.fields.addWidget(reason)
        d.validate = lambda: None if reason.currentText().strip() else "Please give a reason."
        reason.setFocus()
        if d.exec():
            self.ctx.store.set_excluded(ids, True, reason.currentText().strip())
            self.ctx.data_changed.emit()

    def restore_selected(self) -> None:
        ids = [e.id for e in self.selected() if e.excluded and e.id is not None]
        if ids:
            self.ctx.store.set_excluded(ids, False)
            self.ctx.data_changed.emit()

    def _analyse(self) -> None:
        self.ctx.navigate("analysis", combined=True)

    # ---- the menu of the top row ---------------------------------------------------------------
    def _fill_more(self) -> None:
        menu = self.more.menu()
        menu.clear()
        has = self.ctx.dataset_id is not None
        fill_menu(menu, [("New dataset", self.new_dataset)])
        if not has:
            return
        fill_menu(menu, [("Rename this dataset", self.rename_dataset), ("Remove this dataset", self.remove_dataset),
                         None, ("Add calibration frames", self.add_calibration)])  # fmt: skip
        if any(e.calibration for e in self.model.everything):
            menu.addAction("Stop using calibration frames", self.stop_calibration)
        menu.addSeparator()
        menu.addAction("New session", self.new_session)
        if len(self._sessions) == 1:
            menu.addAction("Rename the session", lambda: self.rename_session(self._sessions[0].id))
        elif self._sessions:
            names = menu.addMenu("Rename a session")
            for s in self._sessions:
                names.addAction(run_facts.session_name(s).replace("&", "&&"), lambda sid=s.id: self.rename_session(sid))
        if any(s.n_exposures == 0 for s in self._sessions):
            menu.addAction("Remove empty sessions", self.remove_empty_sessions)

    # ---- sessions ------------------------------------------------------------------------------
    def _fill_move_menu(self, menu: QMenu) -> None:
        menu.clear()
        for s in self._sessions:
            menu.addAction(run_facts.session_name(s).replace("&", "&&"), lambda sid=s.id: self._move_to(sid))
        if self._sessions:
            menu.addSeparator()
        menu.addAction("New session", self._move_to_new)

    def _move_to(self, session_id: int) -> None:
        self.ctx.store.assign_session([e.id for e in self.selected() if e.id is not None], session_id)
        self.ctx.data_changed.emit()

    def _move_to_new(self) -> None:
        ds = self.ctx.dataset_id
        name = ask_text(self, "New session", "The selected exposures move into it.", "Create and move")
        if name and ds is not None:
            self._move_to(self.ctx.store.create_session(ds, name))

    def new_session(self) -> None:
        ds = self.ctx.dataset_id
        if ds is None:
            return
        name = ask_text(
            self, "New session", "It starts empty. Select exposures, then choose Move to session.", "Create"
        )
        if name:
            self.ctx.store.create_session(ds, name)
            self.ctx.data_changed.emit()

    def rename_session(self, session_id: int) -> None:
        current = next((s for s in self._sessions if s.id == session_id), None)
        if current is None:
            return
        name = ask_text(self, "Rename session", "", "Rename", run_facts.session_name(current))
        if name:
            self.ctx.store.rename_session(session_id, name)
            self.ctx.data_changed.emit()

    def remove_empty_sessions(self) -> None:
        if self.ctx.dataset_id is not None:
            self.ctx.store.delete_empty_sessions(self.ctx.dataset_id)
            self.ctx.data_changed.emit()

    # ---- datasets ------------------------------------------------------------------------------
    def _create_dataset(self, suggestion: str = "", action: str = "Create") -> int | None:
        made: list[int] = []
        ask_text(
            self,
            "New dataset",
            "A dataset groups the exposures you want to investigate together, such as one target or one field.",
            action,
            suggestion,
            submit=lambda name: made.append(self.ctx.store.create_dataset(name)),
        )
        return self._use_new(made[0]) if made else None

    def _use_new(self, dataset_id: int) -> int:
        self.ctx.data_changed.emit()
        self.ctx.set_dataset(dataset_id)
        return dataset_id

    def new_dataset(self) -> None:
        self._create_dataset()

    def manage_datasets(self) -> None:
        DatasetManager(self, self.ctx).exec()

    def _current(self) -> Dataset | None:
        return self.ctx.store.dataset(self.ctx.dataset_id) if self.ctx.dataset_id is not None else None

    def rename_dataset(self) -> None:
        if d := self._current():
            dataset_manager.rename(self, self.ctx, d)

    def remove_dataset(self) -> None:
        if d := self._current():
            dataset_manager.remove(self, self.ctx, [d])

    # ---- importing -----------------------------------------------------------------------------
    def import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder of exposures")
        if folder:
            self.import_paths([folder])

    def import_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Choose exposures", "", FITS_FILTER)
        if files:
            self.import_paths(files)

    def import_paths(self, paths: list[str]) -> None:
        if nothing_usable(paths):
            inform(self, "There is nothing to import here", "No FITS files, XISF files or raw photos were found in what you chose. Nothing was changed.\n\n"
                   "A finished picture (TIFF, PNG or JPG) opens under Deep Sky.")  # fmt: skip
            return
        form = CalibrationForm(self, FITS_FILTER)
        if not form.exec():
            return
        ds = self._import_target(paths)
        if ds is None:
            return
        dataset = self.ctx.store.dataset(ds)
        self.ctx.jobs.submit(
            ImportJob(ds, paths, True, form.chosen, form.use), f"Import into {dataset.name if dataset else 'dataset'}"
        )

    def add_calibration(self) -> None:
        """For exposures that were imported earlier."""
        ds = self.ctx.dataset_id
        form = CalibrationForm(self, FITS_FILTER, importing=False)
        if ds is not None and form.exec():
            self.ctx.jobs.submit(ImportJob(ds, [], True, form.chosen, True), "Adding calibration frames")

    def stop_calibration(self) -> None:
        ds = self.ctx.dataset_id
        if ds is None:
            return
        if self.ctx.jobs.active(dataset_id=ds):
            inform(self, "This dataset is in use", "A job is running or waiting for it. Cancel the job first, then try again.")
            return
        if confirm(
            self, "Stop using calibration frames?",
            "The exposures of this dataset are measured as they were stored, from the next analysis on. The calibration frames stay in "
            "the dataset, and results you already have stay as they are.",
            "Stop using them",
        ):  # fmt: skip
            self.ctx.store.set_calibration(ds, None)
            self.ctx.data_changed.emit()

    def _import_target(self, paths: list[str]) -> int | None:
        """Which dataset the files go into. Asks when there is a choice; None when the user backs out."""
        store, folder = self.ctx.store, common_folder(paths)
        suggestion = name_for(paths)
        current = store.dataset(self.ctx.dataset_id) if self.ctx.dataset_id is not None else None
        if current is None and not store.datasets():  # the very first one: no question, Manage renames it
            return self._use_new(store.create_dataset(suggestion))
        if current is None:
            return self._create_dataset(suggestion, "Create and import")
        if current.n_exposures == 0:
            return current.id
        taken = {d.name.casefold() for d in store.datasets()}
        name = next(n for i in range(1, 10_000) if (n := suggestion if i == 1 else f"{suggestion} {i}").casefold() not in taken)
        options = [("add", f"Add to “{_short(current.name)}”"), ("new", f"New dataset “{_short(name)}”")]
        known = any(folder in Path(e.path).parents for e in self.model.everything)
        picked = choose(
            self,
            "Where should these exposures go?",
            f"“{current.name}” is open and holds {fmt.count(current.n_exposures, 'exposure')}. Keep different targets in "
            f"different datasets. {UNTOUCHED}",
            *(options if known else options[::-1]),  # more files from a known folder belong with the others
        )
        if picked == "new":
            return self._use_new(store.create_dataset(name))
        return current.id if picked == "add" else None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if any(u.isLocalFile() for u in event.mimeData().urls()):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            self._drop_hint.setGeometry(self.rect())
            self._drop_hint.raise_()
            self._drop_hint.show()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._drop_hint.hide()

    def dropEvent(self, event: QDropEvent) -> None:
        self._drop_hint.hide()
        event.setDropAction(Qt.DropAction.CopyAction)  # never "move": the sender must keep its files
        event.accept()
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:  # after the drop has completed, because a dialog may open
            QTimer.singleShot(0, lambda: self.import_paths(paths))


def _short(name: str, limit: int = 28) -> str:
    return name if len(name) <= limit else name[: limit - 3].rstrip() + "..."
