"""The pieces of the Blink page: the list, the options, the row below the picture, and what stands on the picture."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QModelIndex, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QComboBox, QSizePolicy, QSlider, QWidget

from ..core.models import Exposure
from . import blink_run as br
from . import exposure_model as em
from . import format as fmt
from . import icons, kit, theme
from .viewer_canvas import Canvas, floating
from .widgets import Dialog, Index, KeyValues, button, column, label, make_table, plain_tip, row, tool

NEVER = "Leaving an exposure out only marks it. Files are never moved, changed or deleted."
KEYS = (
    ("Space", "Play or pause"),
    ("Left, Right", "Previous and next exposure"),
    ("Home, End", "First and last exposure"),
    ("Up, Down", "Faster and slower"),
    ("X", "Exclude the exposure on the screen, or use it again"),
    ("Ctrl+Z", "Undo the last change made on this visit"),
    ("F", "Fit the picture to the window"),
    ("1", "Full size: one stored pixel per screen pixel"),
    ("Mouse wheel", "Zoom. Drag to move the picture"),
)
CARD_W = 420


def clock(e: Exposure, with_date: bool) -> str:
    t = fmt.parse_time(e.date_obs)
    return fmt.NOT_RECORDED if t is None else fmt.date_time(e.date_obs) if with_date else f"{t:%H:%M:%S}"


def _sky(e: Exposure, x: em.Extra) -> str:
    value = x.sky.get(e.id or 0)
    return "Not measured" if value is None else f"{fmt.number(value, 4)} ADU"


def _note(e: Exposure, x: em.Extra) -> str:
    return x.note.get(e.id or 0) or (em.status(e) if e.excluded else "")


_FILTER, _EXPOSURE, _STARS = (em.COLUMNS[em.AT[k]] for k in ("filter", "exposure", "star_size"))
COLUMNS = (  # what helps to spot a bad one first, so that it shows without scrolling
    em.Column("used", "", lambda e, x: "", lambda e, x: None, width=38, tip="Ticked: used in analysis"),
    em.Column("number", "No.", lambda e, x: f"{x.number.get(e.id or 0, 0):,}", lambda e, x: None, True, 62),
    em.Column("start", "Time (UTC)", lambda e, x: clock(e, False), lambda e, x: None, width=84),
    em.Column("star_size", "Star size", _STARS.text, _STARS.sort, True, 106, tip=_STARS.tip),
    em.Column("sky", "Sky", _sky, lambda e, x: None, True, 106,
              tip="Sky brightness: typical stored value of the empty sky (ADU), measured by Camera and sharpness. Clouds, moonlight and dawn raise it."),
    em.Column("note", "Note", _note, lambda e, x: None, width=170),
    em.Column("filter", "Filter", _FILTER.text, _FILTER.sort, width=100),
    em.Column("exposure", "Exposure", _EXPOSURE.text, _EXPOSURE.sort, True, 86, tip=_EXPOSURE.tip),
)  # fmt: skip
AT = {c.key: i for i, c in enumerate(COLUMNS)}


class BlinkModel(em.ExposureModel):
    """The exposures of a run in their order, with a tick for those used in analysis."""

    ticked = Signal(int, bool)  # exposure id, used

    def __init__(self) -> None:
        super().__init__(COLUMNS)
        self.current: int | None = None  # exposure id
        self.dated = False  # several days: the time needs its date
        self._here = icons.pixmap("chevron-right", theme.ACCENT_HOVER, 14)

    def _sorted(self, rows: list[Exposure]) -> list[Exposure]:
        return rows  # they arrive in the order of the run

    def show(self, exposures: list[Exposure], extra: em.Extra) -> bool:
        """Returns whether the rows are others than before. The same rows keep their selection."""
        same = [e.id for e in exposures] == [e.id for e in self.rows]
        self.dated = len({(e.date_obs or "")[:10] for e in exposures if e.date_obs}) > 1
        if not same:
            self.set_exposures(exposures, extra)
            return True
        self._all, self._rows, self.extra = list(exposures), list(exposures), extra
        self.touch()
        return False

    def touch(self) -> None:
        if self.rows:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.rows) - 1, len(COLUMNS) - 1))

    def set_current(self, exposure_id: int | None) -> int | None:
        """Mark the exposure on the screen. Returns its row."""
        old, self.current = self.current, exposure_id
        rows = {e.id: n for n, e in enumerate(self.rows)}
        for i in (old, exposure_id):
            if i in rows:
                self.dataChanged.emit(self.index(rows[i], 0), self.index(rows[i], len(COLUMNS) - 1))
        return rows.get(exposure_id)

    def flags(self, index: Index) -> Qt.ItemFlag:
        flags = super().flags(index)
        return flags | Qt.ItemFlag.ItemIsUserCheckable if index.isValid() and index.column() == 0 else flags

    def data(self, index: Index, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not (0 <= index.row() < len(self.rows) and 0 <= index.column() < len(COLUMNS)):
            return None
        e, key = self.rows[index.row()], COLUMNS[index.column()].key
        why = self.extra.note.get(e.id or 0)
        if key == "used" and role == Qt.ItemDataRole.CheckStateRole:
            return Qt.CheckState.Unchecked if e.excluded else Qt.CheckState.Checked
        if key == "used" and role == Qt.ItemDataRole.AccessibleTextRole:
            return "Excluded" if e.excluded else "Used in analysis"
        if key == "start" and role == Qt.ItemDataRole.DisplayRole:
            return clock(e, self.dated)
        if role == Qt.ItemDataRole.DecorationRole:
            if key == "number" and e.id == self.current:
                return self._here
            return self._marks["issues"] if key == "note" and why else self._marks["excluded"] if key == "note" and e.excluded else None
        if role == Qt.ItemDataRole.BackgroundRole and e.id == self.current:
            return QColor(theme.ACCENT_SOFT)
        if role == Qt.ItemDataRole.ToolTipRole:
            return plain_tip(f"{e.name}\n{why or em.status(e)}")
        return super().data(index, role)

    def setData(self, index: Index, value: Any, role: int = Qt.ItemDataRole.EditRole) -> bool:
        if role != Qt.ItemDataRole.CheckStateRole or not index.isValid() or index.column() != 0:
            return False
        e = self.rows[index.row()]
        if e.id is not None:
            self.ticked.emit(e.id, Qt.CheckState(value) == Qt.CheckState.Checked)
        return True


def quiet_focus(*widgets: QWidget) -> None:
    """Reached with Tab, but a click leaves the keyboard with the picture, so that Space goes on meaning play."""
    for w in widgets:
        w.setFocusPolicy(Qt.FocusPolicy.TabFocus)


def _combo(name: str) -> QComboBox:
    box = QComboBox()
    box.setAccessibleName(name)
    box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    quiet_focus(box)
    return box


class ListPanel(QWidget):
    """Which exposures there are, which are used, and what was measured of them."""

    picked = Signal(int)  # row to jump to
    filtered = Signal()
    change = Signal(object, bool, object)  # ids, excluded, reason

    def __init__(self) -> None:
        super().__init__()
        self.model = BlinkModel()
        self.table = make_table(self.model, sortable=False)
        self.table.setAccessibleName("Exposures of this run")
        self.table.setMinimumHeight(110)
        for i, c in enumerate(COLUMNS):
            self.table.setColumnWidth(i, c.width)
        self.table.clicked.connect(self._clicked)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._selected())
        self.session, self.filter, self.sizes = _combo("Session"), _combo("Filter"), _combo("Image size")
        self.boxes = (self.session, self.filter, self.sizes)
        for box in self.boxes:
            box.hide()
            box.activated.connect(lambda _i: self.filtered.emit())
        self.count = label(role="dim")
        self.exclude = button("Exclude", lambda: self._change(True), tip="Leave the selected exposures out of every analysis")
        self.restore = button("Restore", lambda: self._change(False), tip="Use the selected exposures in analysis again")
        self.reason = kit.menu_button("Reason", [(r, lambda r=r: self._change(True, r)) for r in br.REASONS],
                                      tip="Exclude the selected exposures and say why")  # fmt: skip
        quiet_focus(self.exclude, self.restore, self.reason)
        self.several = QWidget()
        self.several.setLayout(row(self.count, None, self.exclude, self.restore, self.reason, spacing=6))
        self.several.hide()
        lay = column(row(*self.boxes, spacing=6), self.table, self.several, label(NEVER, "faint", wrap=True), spacing=theme.S2)
        lay.setStretch(1, 1)
        self.setLayout(lay)

    def fill(self, run: br.Run, choice: br.Choice, names: dict[int, str]) -> None:
        """Offer what can be chosen. A choice of one is no choice, so it is not shown."""
        total = sum(n for _, n in run.sessions)
        sessions = [(f"All sessions ({total:,})", br.EVERY)]
        sessions += [(f"{names.get(s or 0, 'Not in a session')} ({n:,})", s) for s, n in run.sessions]
        filters = [("All filters", br.EVERY)] + [(f"{f or 'No filter recorded'} ({n:,})", f) for f, n in run.filters]
        sizes = [(f"{size_text(s)} ({n:,})", s) for s, n in run.sizes]
        for box, items, now, least in ((self.session, sessions, choice.session, 3), (self.filter, filters, choice.filter, 3),
                                       (self.sizes, sizes, run.size, 2)):  # fmt: skip
            box.clear()
            for text, data in items:
                box.addItem(text, (data,))  # wrapped: Qt cannot search for None or keep a tuple of its own kind
            box.setCurrentIndex(next((i for i, (_, d) in enumerate(items) if d == now), 0))
            box.setVisible(len(items) >= least or now not in (br.EVERY, run.size))

    def chosen(self, box: QComboBox, default: Any) -> Any:
        data = box.currentData()
        return default if data is None else data[0]

    def show_notes(self) -> None:
        x = self.model.extra
        self.table.setColumnHidden(AT["note"], not any(_note(e, x) for e in self.model.rows))
        self.table.setColumnWidth(AT["start"], 160 if self.model.dated else 84)

    def selected(self) -> list[Exposure]:
        return [self.model.rows[i.row()] for i in self.table.selectionModel().selectedRows()]

    def _selected(self) -> None:
        chosen = self.selected()
        self.several.setVisible(len(chosen) > 1)
        self.count.setText(f"{len(chosen):,} selected")
        self.exclude.setVisible(any(not e.excluded for e in chosen))
        self.restore.setVisible(any(e.excluded for e in chosen))

    def _change(self, excluded: bool, reason: str | None = None) -> None:
        ids = [e.id for e in self.selected() if e.id is not None and (e.excluded != excluded or reason is not None)]
        if ids:
            self.change.emit(ids, excluded, reason)
            self._selected()

    def _clicked(self, index: QModelIndex) -> None:
        if index.column() != 0 and len(self.table.selectionModel().selectedRows()) == 1:
            self.picked.emit(index.row())

    def follow(self, exposure_id: int | None, select: bool) -> None:
        """Mark the exposure on the screen. A selection of several is the user's and stays."""
        r = self.model.set_current(exposure_id)
        if r is None or not self.isVisible():
            return
        if select and len(self.table.selectionModel().selectedRows()) <= 1:
            self.table.selectRow(r)
        self.table.scrollTo(self.model.index(r, AT["number"]))


def size_text(size: br.Size) -> str:
    return f"{size[0]} x {size[1]}" if all(size) else "Size not recorded"


class OptionsPanel(QWidget):
    """How bright, in what order, and lined up or not. Changes the picture only."""

    mode_changed = Signal()
    order_changed = Signal()
    line_up_changed = Signal()
    kinds_changed = Signal()
    use_as_reference = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.mode = QComboBox()
        self.mode.setAccessibleName("Brightness")
        self.mode.addItem("Same brightness for all", "same")
        self.mode.addItem("Each exposure on its own", "own")
        self.mode.currentIndexChanged.connect(lambda _i: self._mode_chosen())
        self.about = label(role="faint", wrap=True)
        self.reference = label(role="dim", wrap=True)
        self.kinds = label(role="faint", wrap=True)
        self.use = button("Use this exposure as reference", self.use_as_reference.emit)
        self.order = QComboBox()
        self.order.setAccessibleName("Order of playback")
        self.order.addItem("Loop: start again after the last one", False)
        self.order.addItem("Back and forth", True)
        self.order.currentIndexChanged.connect(lambda _i: self.order_changed.emit())
        self.skip = QCheckBox("Skip excluded")
        self.skip.toggled.connect(lambda _on: self.order_changed.emit())
        self.others = QCheckBox("Also show darks, flats, bias and stacks")
        self.others.toggled.connect(lambda _on: self.kinds_changed.emit())
        self.line_up = QCheckBox("Line up stars")
        self.line_up.toggled.connect(lambda _on: self.line_up_changed.emit())
        self.line_note = label(role="faint", wrap=True)
        quiet_focus(self.mode, self.use, self.order, self.skip, self.others, self.line_up)
        self.setLayout(column(
            label("Brightness", "section"), self.mode, self.about, self.reference, self.use, self.kinds,
            label("Playback", "section"), self.order, self.skip, self.others,
            label("Position", "section"), self.line_up, self.line_note,
            label("All of this changes the picture on the screen only.", "faint", wrap=True), spacing=theme.S2,
        ))  # fmt: skip
        self.set_alignment(None)
        self._describe()

    @property
    def same(self) -> bool:
        return self.mode.currentData() == "same"

    def _mode_chosen(self) -> None:
        self._describe()
        self.mode_changed.emit()

    def _describe(self) -> None:
        self.about.setText(
            "Every exposure is shown like the reference, so clouds, moonlight and dawn show up as real changes in brightness."
            if self.same else
            "The brightness is set anew for each exposure. Better for judging star shapes when the sky changes a lot, but clouds and "
            "moonlight are evened out."
        )  # fmt: skip
        for w in (self.reference, self.use, self.kinds):
            w.setVisible(self.same)

    def set_reference(self, text: str, usable: bool, differs: Sequence[str]) -> None:
        self.reference.setText(text)
        self.use.setEnabled(usable)
        self.kinds.setText(differ_text(differs))
        self.kinds.setVisible(self.same and bool(differs))

    def set_alignment(self, lined_up: int | None, total: int = 0) -> None:
        """How many exposures have a saved alignment; None while that is not known yet."""
        ok = bool(lined_up)
        self.line_up.setEnabled(ok)
        if lined_up is None:
            text = "Looking for an alignment saved by an earlier analysis."
        elif not ok:
            text = ("Not possible yet: no alignment of these exposures is saved. An analysis that compares exposures, such as Moving "
                    "objects or Variable stars, makes one.")  # fmt: skip
        else:
            text = (f"Uses the alignment an earlier analysis saved for {lined_up:,} of {total:,} exposures. Drift disappears, and moving "
                    "objects stand out. The others are marked Not lined up.")  # fmt: skip
        self.line_note.setText(text)


def differ_text(differs: Sequence[str]) -> str:
    """Said wherever one reference is not enough."""
    if not differs:
        return ""
    words = differs[0] if len(differs) == 1 else f"{', '.join(differs[:-1])} and {differs[-1]}"
    return f"These exposures differ in {words}. Each kind has its own reference, so compare brightness only within one kind."


class Transport(QWidget):
    """One slim row: previous, play, next, a slider to scrub, the position, and the speed."""

    stepped = Signal(int)
    toggled = Signal()
    scrubbed = Signal(int)
    speed_changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("surface", "panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.stepper = kit.Stepper("exposure")
        self.stepper.previous.setToolTip("Previous exposure (Left)")
        self.stepper.next.setToolTip("Next exposure (Right)")
        self.stepper.stepped.connect(self.stepped.emit)
        self.play = tool("play", "Play (Space)", self.toggled.emit)
        self.stepper.layout().insertWidget(1, self.play)  # type: ignore[union-attr]
        self.position = self.stepper.text
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Position in the run")
        self.slider.setPageStep(1)
        self.slider.setMinimumWidth(80)
        self.slider.valueChanged.connect(self.scrubbed.emit)
        self.progress = label(role="faint")
        self.progress.setFont(theme.ui_font(12, tabular=True))
        self.speed = QComboBox()
        self.speed.setAccessibleName("Speed")
        self.speed.setToolTip("Exposures per second (Up, Down). It slows down when a picture is not ready yet")
        for s in br.SPEEDS:
            self.speed.addItem(f"{s:g} per second", s)
        self.speed.setCurrentIndex(br.SPEEDS.index(br.START_SPEED))
        self.speed.currentIndexChanged.connect(lambda _i: self.speed_changed.emit())
        quiet_focus(self.stepper.previous, self.stepper.next, self.play, self.slider, self.speed)
        lay = row(self.stepper, self.slider, self.position, self.progress, self.speed, spacing=theme.S3,
                  margins=(theme.S4, theme.S1, theme.S4, theme.S1))  # fmt: skip
        lay.setStretch(1, 1)
        self.setLayout(lay)

    @property
    def per_second(self) -> float:
        return self.speed.currentData()

    def faster(self, by: int) -> None:
        self.speed.setCurrentIndex(min(len(br.SPEEDS) - 1, max(0, self.speed.currentIndex() + by)))

    def show_playing(self, on: bool) -> None:
        text = "Pause (Space)" if on else "Play (Space)"
        self.play.setIcon(icons.icon("pause" if on else "play"))
        self.play.setToolTip(text)
        self.play.setAccessibleName(text)

    def set_position(self, index: int | None, total: int) -> None:
        self.stepper.set_position(index, total)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, total - 1))
        self.slider.setValue(index or 0)
        self.slider.blockSignals(False)
        for w in (self.slider, self.play):
            w.setEnabled(total > 1)


class BlinkCanvas(Canvas):
    """The picture of the viewer, with the name of the exposure, a note when it is not lined up, and the reasons."""

    reason_chosen = Signal(object, str)  # exposure ids, reason

    def __init__(self) -> None:
        super().__init__(links=False)
        self.not_lined = floating()
        self.not_lined.setLayout(row(label("Not lined up"), margins=(10, 5, 10, 5)))
        self.why = floating()
        self.why.setAccessibleName("Reason for leaving out")
        self._why_text = label(wrap=True)
        self.chips = kit.ChipRow("Reason")
        self.chips.set_chips([(r, r, None) for r in br.REASONS])
        self.chips.chosen.connect(lambda r: self.reason_chosen.emit(self.why_ids, r))
        self.why_ids: list[int] = []
        self._name = self._rest = self._short = ""
        close = tool("close", "Close. A reason is not needed", self.hide_reasons)
        quiet_focus(close)
        head = row(self._why_text, close)
        head.setStretch(0, 1)
        self.why.setLayout(column(head, self.chips, spacing=2, margins=(theme.S3, theme.S1, theme.S1, theme.S2)))
        for w in (self.not_lined, self.why):
            w.setParent(self)
            w.installEventFilter(self)
            w.hide()
            self.pieces.append(w)

    def set_caption(self, name: str, rest: str, short: str) -> None:
        """``short`` is used where there is no room for ``rest``."""
        self._name, self._rest, self._short = name, f"   {rest}", f"   {short}"
        self.readout.value.setToolTip(plain_tip(name))
        self._fit_caption()

    def _fit_caption(self) -> None:
        """A long name loses its middle: the number at its end and the time tell exposures apart."""
        if self._name:
            m = self.readout.value.fontMetrics()
            space = self.width() - 2 * theme.S3 - 40
            rest = self._rest if space - m.horizontalAdvance(self._rest) >= min(170, m.horizontalAdvance(self._name)) else self._short
            room = max(60, space - m.horizontalAdvance(rest))
            self.readout.message(m.elidedText(self._name, Qt.TextElideMode.ElideMiddle, room) + rest)

    def ask_reason(self, ids: list[int], text: str, reason: str | None) -> None:
        """Offer the reasons without holding anything up."""
        self.why_ids = ids
        self._why_text.setText(text)
        self.chips.select(reason)
        self.why.show()
        self.arrange()

    def hide_reasons(self) -> None:
        self.why_ids = []
        self.why.hide()

    def arrange(self) -> None:
        super().arrange()
        if not hasattr(self, "why"):  # still being built
            return
        self._fit_caption()
        w, h, gap = self.width(), self.height(), theme.S3
        self.not_lined.adjustSize()
        self.not_lined.move(gap, gap + (self.excluded.height() + theme.S1 if not self.excluded.isHidden() else 0))
        self.why.setFixedWidth(max(180, min(CARD_W, w - 2 * gap)))
        self.why.layout().activate()
        self.why.resize(self.why.width(), self.why.layout().totalSizeHint().height())
        self.why.move(w - self.why.width() - gap, max(gap, h - self.why.height() - self.readout.height() - gap - theme.S2))


def show_keys(parent: QWidget) -> None:
    d = Dialog(parent, "Keys on this page", "", "Close", cancel=None)
    facts = KeyValues(110)
    facts.set_rows(KEYS)
    d.fields.addWidget(facts)
    d.exec()
    d.deleteLater()
