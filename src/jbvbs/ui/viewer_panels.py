"""The side panel of the image viewer: brightness, marks and facts. And the exposure picker of its top row."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QVBoxLayout,
    QWidget,
)

from ..core.models import CATEGORY_LABELS, Category, Exposure, Status
from . import format as fmt
from . import kit, names, theme
from .viewer_canvas import symbol_pixmap
from .viewer_scene import Mark
from .widgets import KeyValues, NoteList, button, clear_layout, column, hline, label, plain_tip

STRETCHES = (("auto", "Automatic"), ("asinh", "Compress highlights"), ("linear", "Linear"))
STRETCH_TIPS = {
    "auto": "Brightens the sky so that faint detail shows",
    "asinh": "Shows faint detail without burning out bright stars (asinh)",
    "linear": "Brightness on the screen is proportional to the stored value",
}
SOFT_START = 500
ADU_TIP = "ADU: the number the camera stored for a pixel"


def clock_of(e: Exposure) -> str:
    t = fmt.parse_time(e.date_obs)
    return f"{t:%H:%M:%S}" if t else ""


class ExposurePicker(QComboBox):
    """Shows "3 of 52, 20:37:10 UTC"; the list has the number, the time and the file of every exposure."""

    def __init__(self) -> None:
        super().__init__()
        self.setAccessibleName("Exposure")
        self.setMaxVisibleItems(18)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFont(theme.ui_font(13, tabular=True))
        self._total, self._times = 0, [""]
        self.short = 0

    def set_exposures(self, exposures: Sequence[Exposure]) -> None:
        days = {(e.date_obs or "")[:10] for e in exposures}
        self._total = len(exposures)
        self._times = [clock_of(e) for e in exposures]
        self.blockSignals(True)
        self.clear()
        for i, e in enumerate(exposures, 1):
            when = (fmt.date_time(e.date_obs) if len(days) > 1 else clock_of(e)) if e.date_obs else "no time"
            self.addItem(f"{i:,}   {when}   {e.name}" + ("   (excluded)" if e.excluded else ""))
        self.blockSignals(False)
        self.view().setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.view().setMinimumWidth(min(620, self.view().sizeHintForColumn(0) + 40))
        self.set_short(self.short)

    def set_short(self, step: int) -> None:
        """0: number and time, 1: without "UTC", 2: the number only."""
        self.short = step
        widest = f"{self._total:,} of {self._total:,}" + (", 00:00:00 UTC", ", 00:00:00", "")[step]
        self.setFixedWidth(self.fontMetrics().horizontalAdvance(widest) + 58)
        self.update()

    def shown_text(self) -> str:
        i = self.currentIndex()
        if i < 0:
            return ""
        time = self._times[i]
        number = f"{i + 1:,} of {self._total:,}"
        return number if self.short == 2 or not time else f"{number}, {time}" + ("" if self.short else " UTC")

    def paintEvent(self, _event: Any) -> None:
        p, option = QStylePainter(self), QStyleOptionComboBox()
        self.initStyleOption(option)
        option.currentText = self.shown_text()
        p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)


class AdjustPanel(QWidget):
    """Brightness on the screen. Changes the picture only."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.black_value: float | None = None  # None: found for each exposure by itself
        self.white_value: float | None = None
        self._range = (0.0, 1.0)
        self._on = False
        self._soon = QTimer(self, singleShot=True, interval=40)
        self._soon.timeout.connect(self.changed.emit)
        self.stretch = QComboBox()
        self.stretch.setAccessibleName("Stretch")
        for i, (key, title) in enumerate(STRETCHES):
            self.stretch.addItem(title, key)
            self.stretch.setItemData(i, STRETCH_TIPS[key], Qt.ItemDataRole.ToolTipRole)
        self.stretch.setCurrentIndex(max(0, self.stretch.findData(kit.recall("viewer.stretch", "auto"))))
        self.stretch.currentIndexChanged.connect(self._stretch_chosen)
        self.black = self._slider("Black level", lambda v: self._level_moved("black", v))
        self.white = self._slider("White level", lambda v: self._level_moved("white", v))
        self.soft = self._slider("Highlight compression", lambda _v: self._soon.start())
        self.soft.setValue(SOFT_START)
        self.black_text, self.white_text, self.soft_label = label(role="dim"), label(role="dim"), label("Highlight compression", "dim")
        for t in (self.black_text, self.white_text):
            t.setFont(theme.ui_font(12, tabular=True))
            t.setToolTip(ADU_TIP)
        self.color = QCheckBox("Show in colour when zoomed in")
        self.color.setToolTip("Each sensor pixel measures one colour only. The other two are filled in from its neighbours.")
        self.reset_button = button("Reset to automatic", self.reset, tip="Automatic stretch and levels for every exposure")
        self.kept = label("These levels stay while you step through the exposures.", "faint", wrap=True)
        grid = QGridLayout()
        grid.setContentsMargins(0, theme.S1, 0, 0)
        grid.setVerticalSpacing(2)
        for r, (name, text, slider) in enumerate(
            (("Black level", self.black_text, self.black), ("White level", self.white_text, self.white))
        ):
            grid.addWidget(label(name, "dim"), 2 * r, 0)
            grid.addWidget(text, 2 * r, 1, Qt.AlignmentFlag.AlignRight)
            grid.addWidget(slider, 2 * r + 1, 0, 1, 2)
        self.setLayout(column(
            label("Changes the picture only, never the measurements.", "faint", wrap=True), self.stretch, grid,
            self.soft_label, self.soft, self.color, self.reset_button, self.kept, spacing=theme.S2,
        ))  # fmt: skip
        self.show_levels(None)

    @staticmethod
    def _slider(name: str, on_change: Callable[[int], None]) -> QSlider:
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(0, 1000)
        s.setPageStep(50)
        s.setAccessibleName(name)
        s.valueChanged.connect(on_change)
        return s

    def settings(self) -> tuple[str, float | None, float | None, float]:
        softness = 10 ** (-self.soft.value() / 1000 * 3)  # 1 (gentle) to 0.001 (strong)
        return self.stretch.currentData(), self.black_value, self.white_value, softness

    def _stretch_chosen(self, _index: int) -> None:
        kit.remember("viewer.stretch", self.stretch.currentData())
        self.changed.emit()

    def _level_moved(self, which: str, position: int) -> None:
        if not self._on:
            return
        lo, hi = self._range
        # Cubic scale: most of the travel covers the faint end, where the sky and faint stars are.
        value = lo + (hi - lo) * (position / 1000) ** 3
        if which == "black":
            self.black_value = value
        else:
            self.white_value = value
        self._soon.start()

    def reset(self) -> None:
        self.black_value = self.white_value = None
        for w, value in ((self.soft, SOFT_START), (self.stretch, 0)):
            w.blockSignals(True)
            w.setValue(value) if isinstance(w, QSlider) else w.setCurrentIndex(value)
            w.blockSignals(False)
        self._soon.stop()
        self._stretch_chosen(0)

    def set_range(self, linear: np.ndarray) -> None:
        """The stored values the sliders cover, once per exposure."""
        lo, hi = float(np.nanmin(linear)), float(np.nanmax(linear))
        self._range = (lo, hi) if np.isfinite(lo) and np.isfinite(hi) else (0.0, 1.0)

    def show_levels(self, display: Any) -> None:
        """The levels in use now, also the automatic ones. None while there is no picture."""
        self._on = display is not None
        asinh = self.stretch.currentData() == "asinh"
        self.soft.setVisible(asinh)
        self.soft_label.setVisible(asinh)
        self.stretch.setToolTip(STRETCH_TIPS[self.stretch.currentData()])
        for w in (self.stretch, self.black, self.white, self.soft):
            w.setEnabled(self._on)
        manual = self.black_value is not None or self.white_value is not None
        self.kept.setVisible(manual)
        self.reset_button.setEnabled(manual or self.stretch.currentIndex() != 0 or self.soft.value() != SOFT_START)
        if display is None:
            return
        lo, hi = self._range
        for slider, text, value in (
            (self.black, self.black_text, float(np.mean(display.black))),
            (self.white, self.white_text, float(np.mean(display.white))),
        ):
            t = min(1.0, max(0.0, (value - lo) / (hi - lo))) if hi > lo else 0.0
            slider.blockSignals(True)
            if not slider.isSliderDown():
                slider.setValue(round(1000 * t ** (1 / 3)))
            slider.blockSignals(False)
            text.setText(f"{fmt.number(round(value) if abs(value) >= 100 else value, 4)} ADU")


class MarksPanel(QWidget):
    """Which findings are marked on the picture. Sensor defects are off at first: a hundred of them hide the sky."""

    toggled = Signal(str, bool)  # category, shown
    shown = Signal(bool)  # all marks
    dismissed_changed = Signal()
    chosen = Signal(int)  # candidate id, for findings without a position

    def __init__(self) -> None:
        super().__init__()
        self.hidden: set[str] = set(kit.recall("viewer.hidden_marks", [str(Category.SENSOR_DEFECT)]))
        self.show_all = QCheckBox("Show marks (M)")
        self.show_all.setChecked(True)
        self.show_all.toggled.connect(self._show_all)
        self.boxes = QVBoxLayout()
        self.boxes.setSpacing(2)
        self._holder = QWidget()
        self._holder.setLayout(self.boxes)
        self.boxes.setContentsMargins(24, 0, 0, 0)  # they belong to the box above
        self.note = label(role="faint", wrap=True)
        self.whole_title = label("About the whole exposure", "section")
        self.whole = QVBoxLayout()
        self.whole.setSpacing(0)
        self.dismissed = QCheckBox("Include dismissed")
        self.dismissed.toggled.connect(lambda _on: self.dismissed_changed.emit())
        self.setLayout(column(
            label("Possible findings in this exposure, unverified. Click a mark to see what it is; where marks overlap, "
                  "click again for the next one.", "faint", wrap=True),
            self.show_all, self._holder, self.note, self.dismissed, self.whole_title, self.whole, spacing=theme.S2,
        ))  # fmt: skip

    def _show_all(self, on: bool) -> None:
        self._holder.setEnabled(on)
        self.shown.emit(on)

    def wanted(self, marks: Sequence[Mark]) -> list[Mark]:
        return [m for m in marks if self.dismissed.isChecked() or m.status != Status.DISMISSED]

    def set_marks(self, everything: Sequence[Mark]) -> None:
        marks = self.wanted(everything)
        self.dismissed.setVisible(any(m.status == Status.DISMISSED for m in everything))
        clear_layout(self.boxes)
        placed = [m for m in marks if m.shape or m.x is not None]
        counts = Counter(m.category for m in placed)
        for category in CATEGORY_LABELS:
            if counts[category]:
                box = QCheckBox(f"{names.kind_name(category)}  {counts[category]:,}")
                box.setIcon(QIcon(symbol_pixmap(category)))
                box.setIconSize(QSize(16, 16))
                box.setChecked(category not in self.hidden)
                box.toggled.connect(lambda on, c=category: self._toggle(c, on))
                self.boxes.addWidget(box)
        self.show_all.setVisible(bool(placed))
        clear_layout(self.whole)
        about = {m.candidate_id: m for m in marks if not m.shape and m.x is None}
        for m in about.values():
            b = button("", lambda i=m.candidate_id: self.chosen.emit(i), "link", tip=m.title)
            b.setText(b.fontMetrics().elidedText(m.title, Qt.TextElideMode.ElideRight, theme.PANEL_W - 56))
            self.whole.addWidget(b)
        self.whole_title.setVisible(bool(about))
        self.note.setText("" if placed else "Nothing with a position is recorded for this exposure.")
        self.note.setVisible(not placed)

    def _toggle(self, category: str, on: bool) -> None:
        (self.hidden.discard if on else self.hidden.add)(category)
        kit.remember("viewer.hidden_marks", sorted(str(c) for c in self.hidden))
        self.toggled.emit(category, on)


class InfoPanel(QWidget):
    """What the file says about this exposure."""

    def __init__(self) -> None:
        super().__init__()
        self.warnings = NoteList()
        self.file = label(wrap=True, selectable=True)
        self.file.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.facts = KeyValues(96)
        self.setLayout(column(self.warnings, self.file, self.facts, hline(), label(
            "Row 0 is at the top, as in the file. Positions count from 0 and are those of the stored pixels.", "faint", wrap=True
        ), spacing=theme.S3))  # fmt: skip

    def set_exposure(self, e: Exposure) -> None:
        self.warnings.set_texts(
            [f"Excluded from analysis: {e.exclude_reason or 'no reason recorded'}"] if e.excluded else [], "warn"
        )
        self.file.setText(e.name)
        self.file.setToolTip(plain_tip(e.path))
        self.facts.set_rows([
            ("Start (UTC)", fmt.date_time(e.date_obs)),
            ("Exposure time", fmt.with_unit(e.exposure_s, "s")),
            ("Filter", e.filter or fmt.NOT_RECORDED),
            ("Type", fmt.IMAGE_TYPE_LABELS.get(e.image_type, e.image_type)),
            ("Object", e.object_name or fmt.NOT_RECORDED),
            ("Size", fmt.size(e)),
            ("Sensor", fmt.with_unit(e.ccd_temp, "°C"), "Temperature of the sensor, from the file"),
        ])  # fmt: skip
