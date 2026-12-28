"""Signal strength for every frequency and moment, as a picture that can be zoomed."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QWidget

from . import theme
from .choices import Choice, Segments
from .widgets import button, column, label, row

COLOURS = "viridis"  # even steps of brightness, also for colour-blind eyes
EPOCH = 2440587.5
CONTRAST = [("soft", "Soft"), ("normal", "Normal"), ("strong", "Strong")]
CUTS = {"soft": (0.5, 99.95), "normal": (10.0, 99.5), "strong": (40.0, 98.0)}  # percent of the values, darkest and brightest


class TimeAxis(pg.DateAxisItem):
    """The clock where the beginning is known, otherwise seconds from the beginning."""

    plain = False

    def tickValues(self, low: float, high: float, size: float) -> Any:
        return pg.AxisItem.tickValues(self, low, high, size) if self.plain else super().tickValues(low, high, size)

    def tickStrings(self, values: Any, scale: float, spacing: float) -> Any:
        return pg.AxisItem.tickStrings(self, values, scale, spacing) if self.plain else super().tickStrings(values, scale, spacing)


class ZoomPlot(pg.PlotWidget):
    """Dragging moves it. The wheel zooms only with Ctrl, because without it the page scrolls."""

    def __init__(self, dates: bool):
        self.dates = TimeAxis(orientation="bottom") if dates else None
        super().__init__(axisItems={"bottom": self.dates} if self.dates else {})
        self.setMenuEnabled(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(event)
        else:
            event.ignore()

    def keyPressEvent(self, event: Any) -> None:
        box = self.getViewBox()
        step = {Qt.Key.Key_Left: -0.2, Qt.Key.Key_Right: 0.2}.get(event.key())
        if step is not None:
            a, b = box.viewRange()[0]
            box.translateBy(x=(b - a) * step)
        elif event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            box.scaleBy((0.5, 1))
        elif event.key() == Qt.Key.Key_Minus:
            box.scaleBy((2, 1))
        else:
            super().keyPressEvent(event)


class Waterfall(QWidget):
    looked = Signal(float, float)  # the stretch of time now on screen, after the user moved or zoomed

    def __init__(self, name: str, dates: bool = True):
        super().__init__()
        self.plot = ZoomPlot(dates)
        self.plot.setAccessibleName(name)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)
        self.image.setColorMap(pg.colormap.get(COLOURS))
        self.marks: list[Any] = []
        self.whole: tuple[float, float, float, float] | None = None
        self.values: np.ndarray | None = None
        self.unit, self.high_unit = "", "MHz"
        self.contrast = Choice("Contrast", CONTRAST, "radio.contrast", "normal")
        self.contrast.changed.connect(self._cut)
        self.read = label("", "dim")
        self.controls = QWidget()
        self.controls.setLayout(row(
            button("Zoom in", lambda: self.zoom(0.5), "quiet"), button("Zoom out", lambda: self.zoom(2.0), "quiet"), button("Show all", self.show_all, "quiet"),
            label("Contrast", "dim"), Segments(self.contrast), None))  # fmt: skip
        self.setLayout(column(self.controls, self.plot, self.read, spacing=theme.S2))
        self.layout().setStretch(1, 1)
        self.plot.setMinimumHeight(240)
        self._wait = QTimer(self, interval=250, singleShot=True)
        self._wait.timeout.connect(self._tell)
        self.plot.getViewBox().sigRangeChangedManually.connect(lambda *_: self._wait.start())
        self.plot.scene().sigMouseMoved.connect(self._hover)

    def show_image(self, values: np.ndarray, x: tuple[float, float], y: tuple[float, float], x_label: str, y_label: str, unit: str = "", utc: bool = True,
                   keep: bool = False) -> None:  # fmt: skip
        """``values``: rows from the lowest frequency up, columns in time. ``keep`` leaves the zoom as it is, for a finer picture of a part."""
        self.values, self.unit = values, unit
        self._place = (*x, *y)
        if self.plot.dates is not None:
            self.plot.dates.utcOffset = 0 if utc else None
        theme.style_plot(self.plot, x_label, y_label, grid=False)
        self.plot.getAxis("left").setWidth(64)
        self._cut()
        self.image.setRect(x[0], y[0], x[1] - x[0], y[1] - y[0])
        if not keep:
            self.whole = (*x, *y)
            wide, high = x[1] - x[0], y[1] - y[0]
            self.plot.getViewBox().setLimits(xMin=x[0], xMax=x[1], yMin=y[0], yMax=y[1], maxXRange=wide, maxYRange=high, minXRange=wide / 1e6, minYRange=high / 2000)
            self.show_all(tell=False)

    def _cut(self) -> None:
        if self.values is None:
            return
        good = self.values[np.isfinite(self.values)]
        if good.size > 300_000:
            good = good[:: good.size // 300_000 + 1]
        low, high = np.percentile(good, CUTS[self.contrast.key]) if good.size else (0.0, 1.0)
        self.image.setImage(self.values, levels=(float(low), float(max(high, low + 1e-6))))
        if hasattr(self, "_place"):
            x0, x1, y0, y1 = self._place
            self.image.setRect(x0, y0, x1 - x0, y1 - y0)

    def zoom(self, factor: float) -> None:
        self.plot.getViewBox().scaleBy((factor, 1))
        self._wait.start()

    def show_all(self, tell: bool = True) -> None:
        if self.whole is None:
            return
        x0, x1, y0, y1 = self.whole
        self.plot.getViewBox().setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)
        if tell:
            self._wait.start()

    def go_to(self, a: float, b: float) -> None:
        self.plot.getViewBox().setXRange(a, b, padding=0)
        self._wait.start()

    def _tell(self) -> None:
        a, b = self.plot.getViewBox().viewRange()[0]
        self.looked.emit(float(a), float(b))

    def mark(self, items: list[Any]) -> None:
        for m in self.marks:
            self.plot.removeItem(m)
        self.marks = items
        for m in items:
            self.plot.addItem(m)

    def value_at(self, x: float, y: float) -> float | None:
        if self.values is None:
            return None
        x0, x1, y0, y1 = self._place
        i, j = int((y - y0) / (y1 - y0) * self.values.shape[0]), int((x - x0) / (x1 - x0) * self.values.shape[1])
        if not (0 <= i < self.values.shape[0] and 0 <= j < self.values.shape[1]):
            return None
        v = float(self.values[i, j])
        return v if np.isfinite(v) else None

    def _hover(self, at: Any) -> None:
        if self.values is None or not self.plot.sceneBoundingRect().contains(at):
            return
        p = self.plot.getViewBox().mapSceneToView(at)
        v = self.value_at(p.x(), p.y())
        self.read.setText("" if v is None else self.words(p.x(), p.y(), v))

    def words(self, x: float, y: float, v: float) -> str:
        from datetime import UTC, datetime

        if self.plot.dates is None or self.plot.dates.plain:
            return f"{x:.2f} s, {y:.6g} {self.high_unit}, {v:+.1f} {self.unit}"
        t = datetime.fromtimestamp(x, UTC)
        if self.plot.dates.utcOffset is None:
            t = t.astimezone()
        return f"{t:%H:%M:%S}, {y:.6g} {self.high_unit}, {v:+.1f} {self.unit}"
