"""Reports page: choose what to write and where, and find earlier exports again."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QFile, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QLineEdit,
    QProgressBar,
    QSizePolicy,
    QWidget,
)

from ..core import paths
from ..core.models import HistoryEntry
from ..reporting.build import SUFFIXES
from ..reporting.text import safe_filename
from ..worker.jobs import EventKind, ReportJob
from . import exports, theme
from . import format as fmt
from .background import Latest
from .context import AppContext
from .jobs import JobInfo
from .kit import Banner, reading_column, recall, remember
from .names import kind_name, module_name
from .page import Page
from .params import guard_wheel
from .registry import PageEntry
from .rows import RowColumn, RowsModel
from .widgets import (
    ElidedLabel,
    KeyValues,
    NoteList,
    Section,
    button,
    column,
    confirm,
    label,
    make_table,
    row,
)

WHOLE, CHOSEN = "dataset", "candidates"
FORMATS = (
    ("html", "Web page", "Graphs you can zoom. Opens in any browser, needs no internet.",
     "One file. It names your exposures but not their folders, and gives the observing site rounded to 0.1°."),
    ("pdf", "PDF document", "For printing and keeping. Long tables are shortened.",
     "It names your exposures but not their folders, and gives the observing site rounded to 0.1°."),
    ("csv", "Tables (CSV)", "Every value, for spreadsheets and other programs.",
     "One zip file with a table per subject and a README. It names your exposures but not their folders, and gives the observing "
     "site rounded to 0.1°."),
)  # fmt: skip
EXACT = "Include my exact location and file paths"
EXACT_HINT = "Only tick this if you're not sharing the file."
EXPORTED = {"report exported": "Report", "light curves exported": "Light curves", "candidates exported": "Candidates"}


@dataclass(slots=True)
class Export:
    when: str
    what: str
    fmt: str
    path: Path
    exists: bool
    size: int = 0


def parse_exports(entries: Sequence[HistoryEntry]) -> list[Export]:
    """Checks each file, so call it from a background thread: a network folder can take long to answer."""
    out = []
    for h in entries:
        kind, _, path = h.detail.partition(": ")
        if h.action in EXPORTED and path:
            try:
                size = Path(path).stat().st_size if Path(path).is_file() else None
            except OSError:
                size = None
            out.append(Export(h.when, EXPORTED[h.action], kind, Path(path), size is not None, size or 0))
    return out


def problem_with(folder: str, name: str) -> str:
    """Why this cannot be the destination, or an empty string."""
    if not name.strip():
        return "Enter a file name."
    if safe_filename(name.strip()) != name.strip():
        return "The file name contains characters that Windows does not allow."
    if not folder.strip() or not Path(folder).is_absolute():
        return "Choose a folder."
    if not Path(folder).is_dir():
        return "That folder does not exist."
    return ""


COLUMNS = (
    RowColumn("Saved (UTC)", lambda x: fmt.date_time(x.when, False), lambda x: x.when, width=140),
    RowColumn("Contents", lambda x: x.what, width=110),
    RowColumn("Format", lambda x: x.fmt, width=80),
    RowColumn("Size", lambda x: file_size(x.size) if x.exists else "File missing", lambda x: x.size, width=110),
    RowColumn("File", lambda x: x.path.name, width=300, tip=lambda x: str(x.path)),
)


def file_size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{max(1, round(n / 1e3))} kB"


class FormatCard(QAbstractButton):
    """One format to choose, with what it is good for."""

    def __init__(self, title: str, text: str):
        super().__init__()
        self._title, self._text = title, text
        self.setCheckable(True)
        self.setAccessibleName(title)
        self.setAccessibleDescription(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(168)

    def sizeHint(self) -> QSize:
        return QSize(200, 96)

    def paintEvent(self, _event: Any) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = theme.FOCUS_WIDTH if self.hasFocus() else 2 if self.isChecked() else 1
        edge = theme.FOCUS if self.hasFocus() else theme.ACCENT if self.isChecked() else theme.LINE_STRONG
        q.setPen(QPen(QColor(edge), width))
        q.setBrush(QColor(theme.ACCENT_SOFT if self.isChecked() else theme.ROW_HOVER if self.underMouse() else theme.RAISED))
        q.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), theme.corner(6), theme.corner(6))
        inner = self.rect().adjusted(14, 10, -12, -8)
        bold = theme.ui_font(13)
        bold.setWeight(QFont.Weight.DemiBold)
        q.setFont(bold)
        q.setPen(QColor(theme.TEXT))
        q.drawText(inner, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop), self._title)
        q.setFont(theme.ui_font(12))
        q.setPen(QColor(theme.TEXT_DIM))
        q.drawText(inner.adjusted(0, 24, 0, 0), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
                   self._text)  # fmt: skip


class _Columns(QWidget):
    """Two blocks side by side, or below each other when there is not enough width."""

    def __init__(self, left: QWidget, right: QWidget, needed: int = 1000):
        super().__init__()
        self._needed = needed
        self._lay = QBoxLayout(QBoxLayout.Direction.TopToBottom, self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(theme.S6)
        self._lay.addWidget(left, 3, Qt.AlignmentFlag.AlignTop)
        self._lay.addWidget(right, 2, Qt.AlignmentFlag.AlignTop)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        side = QBoxLayout.Direction.LeftToRight if self.width() >= self._needed else QBoxLayout.Direction.TopToBottom
        if side != self._lay.direction():
            self._lay.setDirection(side)


class ReportsPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self._chosen: list[int] = []
        self._want_run: int | None = None
        self._dataset_name, self._n_exposures = "", 0
        self._typed_name = False
        self.folder = Path(recall("reports.folder", "") or paths.exports_dir())
        if not self.folder.is_dir():
            self.folder = paths.exports_dir()
        self._previews = Latest(self)

        self.scope = QComboBox()
        self.scope.setAccessibleName("Include")
        self.scope.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        guard_wheel(self.scope, self)
        self.scope.currentIndexChanged.connect(lambda _i: self._changed())
        self._cards = QButtonGroup(self)
        cards = row(spacing=theme.S2)
        for i, (_key, title, text, _note) in enumerate(FORMATS):
            card = FormatCard(title, text)
            self._cards.addButton(card, i)
            cards.addWidget(card, 1)
        self._cards.button(next((i for i, f in enumerate(FORMATS) if f[0] == recall("reports.format", "pdf")), 1)).setChecked(True)
        self._cards.idClicked.connect(self._format_clicked)
        self.format_note = label(role="faint", wrap=True)
        self.exact = QCheckBox(EXACT)
        self.exact.setAccessibleDescription(EXACT_HINT)
        self.exact.toggled.connect(lambda _on: self._clear_result())
        self.exact_box = QWidget()  # only the tables can hold more than the other formats
        self.exact_box.setLayout(column(self.exact, label(EXACT_HINT, "faint", wrap=True), spacing=theme.S1))
        self.name = QLineEdit()
        self.name.setAccessibleName("File name")
        self.name.textEdited.connect(self._name_edited)
        self.name.textChanged.connect(lambda _t: self._check())
        self.suffix = label(role="dim")
        name_row = row(self.name, self.suffix)
        name_row.setStretch(0, 1)
        self.where = ElidedLabel()
        self.where.setProperty("role", "faint")
        folder_row = row(self.where, button("Change folder", self._browse, "quiet"))
        folder_row.setStretch(0, 1)
        self.write = button("Create report", self._write, "primary")
        self.problem = label(role="faint", wrap=True)
        go = row(self.write, self.problem, spacing=theme.S3)
        go.setStretch(1, 1)
        self.status = Banner()
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        self.bar.hide()
        self.warnings = NoteList()
        form = Section("New report")
        form.box.setSpacing(theme.S4)
        form.box.addLayout(self._field("Include", self.scope))
        form.box.addLayout(self._field("Format", column(cards, self.format_note, self.exact_box, spacing=theme.S2)))
        form.box.addLayout(self._field("Save as", column(name_row, folder_row, spacing=theme.S1)))
        form.box.addLayout(go)
        form.box.addLayout(column(self.status, self.bar, self.warnings, spacing=theme.S1))

        inside = Section("What will be in it")
        self.counts = KeyValues()
        self.inside_note = label(role="faint", wrap=True)
        inside.add(self.counts)
        inside.add(self.inside_note)

        self.model = RowsModel(COLUMNS)
        self.table = make_table(self.model)
        self.table.setAccessibleName("Earlier exports")
        for i, c in enumerate(COLUMNS):
            self.table.setColumnWidth(i, c.width)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._row_changed())
        self.table.doubleClicked.connect(lambda _i: self._open(False))
        self.none = label("Nothing has been exported from this dataset yet.", "dim")
        self.open_file = button("Open file", lambda: self._open(False), "quiet")
        self.open_folder = button("Open folder", lambda: self._open(True), "quiet")
        past = Section("Earlier exports", self.open_file, self.open_folder)
        past.add(self.none)
        past.add(self.table)
        self.body.addWidget(reading_column(_Columns(form, inside), past, spacing=theme.S6), 1)
        ctx.jobs.finished.connect(self._finished)
        ctx.jobs.progress.connect(self._progress)
        ctx.jobs.queue_changed.connect(self._check)
        self._show_folder()
        self._format_changed()
        self._row_changed()
        for job in ctx.jobs.active(ReportJob):  # the page was built again while a report is being written
            self._working(job)

    @staticmethod
    def _field(title: str, content: Any) -> Any:
        return column(label(title, "dim"), content, spacing=theme.S1)

    @property
    def fmt_key(self) -> str:
        return FORMATS[self._cards.checkedId()][0]

    def showEvent(self, event: Any) -> None:
        self.exact.setChecked(False)
        super().showEvent(event)

    # ---- data ----------------------------------------------------------------------------------
    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self.exact.setChecked(False)
        self._chosen, self._want_run, self._typed_name = [], None, False
        self._clear_result()
        self.refresh()

    def refresh(self) -> None:
        ds, store = self.ctx.dataset_id, self.ctx.store
        if ds is None:
            self.show_no_data()
            return

        def load(_wanted: Any) -> tuple[Any, ...]:
            entries = [h for h in store.history(ds, limit=100_000) if h.action in EXPORTED]
            found = store.dataset(ds)
            runs = [(r.id, r.engine, r.started, r.parent_id) for r in store.runs(ds) if r.status != "running"]
            return found.name if found else "", len(store.exposures(ds)), runs, parse_exports(entries[:200])

        self.latest.run(load, self._loaded, lambda exc: self.show_empty("The exports could not be read", str(exc), ("Try again", self.refresh)))

    def _loaded(self, data: tuple[Any, ...]) -> None:
        self._dataset_name, self._n_exposures, runs, past = data
        self.show_content()
        before = self.scope.currentData()
        self.scope.blockSignals(True)
        self.scope.clear()
        self.scope.addItem("Whole dataset (latest run of each module, all candidates)", (WHOLE, 0))
        if self._chosen:
            self.scope.addItem(self._chosen_title(), (CHOSEN, 0))
        for i, engine, started, parent in runs:
            if parent is None or i == self._want_run:
                self.scope.addItem(f"One run: {module_name(engine)}, {fmt.date_time(started, False)} UTC (run {i})", ("run", i))
        wanted = ("run", self._want_run) if self._want_run is not None else before
        self.scope.setCurrentIndex(self._index_of(wanted))
        self.scope.blockSignals(False)
        self.none.setVisible(not past)
        for w in (self.table, self.open_file, self.open_folder):
            w.setVisible(bool(past))
        self.model.set_rows(past)
        self.table.setFixedHeight(38 + theme.ROW_H * min(max(len(past), 2), 10))
        self._row_changed()
        self._suggest()
        self._preview()

    def _chosen_title(self) -> str:
        return f"Only {fmt.count(len(self._chosen), 'selected candidate')}"

    def _index_of(self, key: Any) -> int:
        items = [self.scope.itemData(i) for i in range(self.scope.count())]
        return next((i for i, k in enumerate(items) if key is not None and tuple(k) == tuple(key)), 0)

    def activate(self, run_id: int | None = None, candidate_ids: list[int] | None = None, **_: Any) -> None:
        self._typed_name = False
        if candidate_ids:
            self._chosen, self._want_run = list(candidate_ids), None
            key = (CHOSEN, 0)
            at = self._index_of(key)
            if at:
                self.scope.setItemText(at, self._chosen_title())
            else:
                self.scope.insertItem(1, self._chosen_title(), key)
            self.scope.setCurrentIndex(self._index_of(key))
            self._changed()
        elif run_id is not None:
            self._want_run = run_id
            self.refresh()

    # ---- what the report will hold -------------------------------------------------------------
    def _job(self, path: str) -> ReportJob | None:
        if self.ctx.dataset_id is None:
            return None
        kind, number = self.scope.currentData() or (WHOLE, 0)
        return ReportJob(
            self.ctx.dataset_id, path, self.fmt_key,
            run_id=number if kind == "run" else None,
            candidate_ids=list(self._chosen) if kind == CHOSEN else None,
            exact=self.fmt_key == "csv" and self.exact.isChecked(),
        )  # fmt: skip

    def _preview(self) -> None:
        job, store, n = self._job(""), self.ctx.store, self._n_exposures
        if job is None:
            return

        def count(_wanted: Any) -> Any:
            from ..reporting.content import preview

            return preview(store, job, n)

        self._previews.run(count, self._previewed, self._preview_failed)

    def _preview_failed(self, exc: Exception) -> None:
        self.counts.set_rows([])
        self.inside_note.setText(str(exc))

    def _previewed(self, p: Any) -> None:
        total = sum(p.kept.values())
        rows = [("Exposures", f"{p.exposures:,}")]
        rows.append(("Modules", ", ".join(module_name(k) for k in p.runs) or "No analysis has been run"))
        rows.append(("Candidates", f"{total:,}" + (f", and {p.dismissed:,} dismissed" if p.dismissed else "")))
        rows += [(f"   {kind_name(k)}", f"{n:,}") for k, n in p.kept.items()]
        rows.append(("Light curves", f"{p.curves:,}" + (f", of {fmt.count(p.stars, 'star')}" if p.stars < p.curves else "")))
        self.counts.set_rows(rows)
        notes = ["Findings come first, then light curves, observations, methods, results, limitations and history."]
        if p.described < total:
            notes.append(f"{p.described} of the {total:,} candidates are described in full. The CSV tables hold all of them.")
        notes.append("Everything in it is marked as unverified.")
        self.inside_note.setText(" ".join(notes))

    # ---- the form ------------------------------------------------------------------------------
    def _changed(self) -> None:
        self._clear_result()
        self._suggest()
        self._preview()

    def _format_clicked(self, _i: int) -> None:
        remember("reports.format", self.fmt_key)
        self._clear_result()
        self._format_changed()
        self._preview()

    def _format_changed(self) -> None:
        self.exact.setChecked(False)
        self.exact_box.setVisible(self.fmt_key == "csv")
        self.format_note.setText(next(f[3] for f in FORMATS if f[0] == self.fmt_key))
        self.suffix.setText(SUFFIXES[self.fmt_key])
        self._check()

    def _name_edited(self, text: str) -> None:
        self._typed_name = bool(text.strip())
        self._clear_result()

    def _clear_result(self) -> None:
        """A result belongs to what was chosen when it was made."""
        if not self.ctx.jobs.active(ReportJob):
            self.status.hide()
            self.bar.hide()
            self.warnings.set_texts([])

    def _suggest(self) -> None:
        """A name from the dataset and the date, until the user types one."""
        if not self._typed_name:
            kind, number = self.scope.currentData() or (WHOLE, 0)
            what = {"run": f" run {number}", CHOSEN: " selected candidates"}.get(kind, "")
            self.name.setText(safe_filename(f"{self._dataset_name or 'Report'}{what} {datetime.now(UTC):%Y-%m-%d}"))
        self._check()

    def _check(self) -> None:
        text = problem_with(str(self.folder), self.name.text())
        self.write.setEnabled(not text and self.ctx.dataset_id is not None and not self.ctx.jobs.active(ReportJob))
        if not text and self.ctx.jobs.busy and not self.ctx.jobs.active(ReportJob):
            text = "Another task is running. The report starts when it has finished."
        self.problem.setText(text)

    def _show_folder(self) -> None:
        self.where.setText(f"In {self.folder}")

    def set_folder(self, folder: Path) -> None:
        self.folder = folder
        remember("reports.folder", str(folder))
        self._show_folder()
        self._clear_result()
        self._check()

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self.window(), "Folder for the report", str(self.folder))
        if chosen:
            self.set_folder(Path(chosen))

    def target(self) -> Path:
        return self.folder / f"{self.name.text().strip()}{SUFFIXES[self.fmt_key]}"

    def _write(self) -> None:
        if self.ctx.dataset_id is None or problem_with(str(self.folder), self.name.text()):
            self._check()
            return
        path = self.target()
        if not exports.folder_is_fine(self.window(), path.parent):
            return
        if path.exists():
            text = f"{path.name} exists already in this folder. It will be moved to the Recycle Bin and a new report is written."
            if not confirm(self.window(), "Replace the earlier file?", text, "Replace", danger=True):
                return
            if not QFile.moveToTrash(str(path)):
                self._say("error", "The earlier file could not be moved to the Recycle Bin. It may be open. Choose another name.")
                return
        job = self._job(str(path))
        if job is not None:
            self.warnings.set_texts([])
            self.exact.setChecked(False)  # asked for again every time, never remembered
            info = self.ctx.jobs.submit(job, f"Report: {path.name}")
            if info is not None and info.outcome is None:
                self._working(info)

    # ---- how it goes ---------------------------------------------------------------------------
    def _say(self, kind: str, text: str, *actions: Any) -> None:
        self.bar.hide()
        self.status.show_message(kind, text, *actions)

    def _working(self, info: JobInfo) -> None:
        self._say("info", self._step(info), ("Cancel", lambda: self.ctx.jobs.cancel(info)))
        self.status._close.hide()
        self.bar.setValue(int(100 * info.fraction))
        self.bar.show()
        self._check()

    @staticmethod
    def _step(info: JobInfo) -> str:
        return f"Creating {Path(info.job.out_path).name}. {info.message}"  # type: ignore[union-attr]

    def _progress(self, info: JobInfo) -> None:
        if isinstance(info.job, ReportJob):  # only the words and the bar: the Cancel button stays the same one
            self.status.text.setText(self._step(info))
            self.bar.setValue(int(100 * info.fraction))

    def _finished(self, info: JobInfo) -> None:
        if not isinstance(info.job, ReportJob):
            return
        path = Path(info.payload["path"]) if info.payload.get("path") else None
        if info.outcome == EventKind.DONE and path:
            size = f" ({file_size(path.stat().st_size)})" if path.is_file() else ""
            self._say("good", f"Report saved: {path.name}{size}", ("Open file", lambda: self._open_path(path)),
                      ("Open folder", lambda: self._open_path(path.parent)))  # fmt: skip
        elif info.outcome == EventKind.CANCELLED:
            self._say("info", "Cancelled. No file was written.")
        else:
            self._say("error", f"The report was not written. {info.message}")
        self.warnings.set_texts(info.warnings, "warn")
        self._check()

    def _open_path(self, target: Path) -> None:
        if target.exists():
            exports.open_file(target)
        else:
            self._say("error", f"{target.name} no longer exists.")

    # ---- earlier exports -----------------------------------------------------------------------
    def _row(self) -> Export | None:
        picked = self.table.selectionModel().selectedRows()
        return self.model.rows[picked[0].row()] if len(picked) == 1 else None

    def _row_changed(self) -> None:
        x = self._row()
        self.open_file.setEnabled(bool(x and x.exists))
        self.open_folder.setEnabled(bool(x and x.exists))

    def _open(self, folder: bool) -> None:
        x = self._row()
        if x is None or not x.exists:
            return
        target = x.path.parent if folder else x.path
        if target.exists():
            exports.open_file(target)
        else:
            self.refresh()  # it was removed since the list was read
