"""Further quantities of a star beside its light curve: airmass, sky, star size and so on, several at once.

They stand below the light curve, beside it, or over it. Over it means scaled to the height of the graph, with the real
range in the legend: a second scale on one graph would suggest a relation that is only a choice of two scales.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtGui import QAction, QActionGroup, QMouseEvent
from PySide6.QtWidgets import QMenu, QWidget

from ..core.models import LightCurve
from ..reporting import curves as cv
from . import format as fmt
from . import kit, theme
from .legend import Key
from .widgets import plain_tip

EXTRAS = ("sky", "raw_flux", "zero_point", "airmass", "fwhm", "x", "y")
BELOW, BESIDE, OVER = "below", "beside", "over"
LAYOUTS = ((BELOW, "Below each other"), (BESIDE, "Side by side"), (OVER, "Over each other, scaled to fit"))
MIN_MAIN, MIN_BELOW, MIN_BESIDE = 200, 92, 120  # px; with less the graphs scroll
OVER_SYMBOLS = ("t", "d", "t2", "p", "h", "t3", "star")


def short_name(key: str) -> str:
    return cv.AUX[key][0].split(" (")[0]


def amount(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 1000 else fmt.number(v, 4)


def values(lc: LightCurve, key: str) -> np.ndarray:
    return cv.array(lc.aux.get(key, []), len(lc.jd_utc_mid))


def recorded(lc: LightCurve, key: str) -> bool:
    return bool(np.isfinite(values(lc, key)).any())


def min_height(n_main: int, n_extra: int, arrange: str) -> int:
    """Of the graphs of one night."""
    main = MIN_MAIN + 60 * (n_main - 1)
    if arrange == BELOW:
        return main + MIN_BELOW * n_extra
    if arrange == BESIDE:
        return max(main, MIN_BESIDE * -(-n_extra // columns(n_extra)))
    return main


def columns(n_extra: int) -> int:
    return 1 if n_extra <= 3 else 2


@dataclass(slots=True)
class _Track:
    ring: pg.ScatterPlotItem
    t: np.ndarray  # as drawn, for every exposure
    y: np.ndarray


class Extras:
    """The extra graphs of one ``CurvePlot``."""

    def __init__(self) -> None:
        self.plots: list[pg.PlotItem] = []
        self._tracks: list[_Track] = []

    def clear(self) -> None:
        self.plots, self._tracks = [], []

    def _add(self, plot: Any, t: np.ndarray, y: np.ndarray, color: str, symbol: str, join: bool, size: int) -> None:
        ok = np.flatnonzero(np.isfinite(t) & np.isfinite(y))
        if join and ok.size:
            rows = ok[np.argsort(t[ok], kind="stable")]
            for part in cv.stretches(t[rows]):
                for r in np.split(rows[part], np.flatnonzero(np.diff(rows[part]) != 1) + 1):  # an exposure is missing between
                    if r.size > 1:
                        line = pg.PlotCurveItem(t[r], y[r], pen=pg.mkPen(color, width=1), antialias=True)
                        line.setOpacity(0.6)
                        plot.addItem(line, ignoreBounds=True)
        if ok.size:
            plot.addItem(pg.ScatterPlotItem(t[ok], y[ok], size=size, symbol=symbol, pen=None, brush=pg.mkBrush(color)))
        ring = pg.ScatterPlotItem(size=13, pen=pg.mkPen(theme.FOCUS, width=2), brush=None)
        ring.setZValue(20)
        plot.addItem(ring, ignoreBounds=True)
        self._tracks.append(_Track(ring, t, y))

    def separate(self, layout: Any, keys: Sequence[str], lc: LightCurve, t: np.ndarray, arrange: str, first_row: int,
                 main: Any, make_axis: Any, join: bool, top: int = 0) -> None:  # fmt: skip
        """One small graph per quantity, all on the time axis of the light curve, which begins in row ``top``."""
        beside = arrange == BESIDE
        home = layout.addLayout(row=top, col=2, rowspan=max(1, first_row - top)) if beside else layout
        if beside:
            home.setContentsMargins(0, 0, 0, 0)
            home.setSpacing(4)
        n_columns = columns(len(keys)) if beside else 1
        for n, key in enumerate(keys):
            row, col = divmod(n, n_columns) if beside else (first_row + n, 1)
            axis = make_axis()
            plot = home.addPlot(row=row, col=col, axisItems={"bottom": axis})
            theme.style_plot(plot)
            plot.setTitle(cv.aux_label(key).replace(" (ensemble flux relative to its median)", ""), color=theme.PLOT_TEXT, size="9pt", justify="left")
            plot.titleLabel.setMaximumHeight(18)  # a name above, because beside so low a graph it would not fit
            plot.layout.setRowFixedHeight(0, 18)
            left = plot.getAxis("left")
            left.setWidth(64)
            left.setTickDensity(0.8)
            last = n >= len(keys) - n_columns
            if not last:
                axis.setStyle(showValues=False)
                axis.setHeight(4)
            plot.vb.setMenuEnabled(False)
            plot.vb.setDefaultPadding(0.06)
            plot.vb.invertY(key == "airmass")  # higher in the sky is up
            if not beside:
                plot.setMaximumHeight(150)
            plot.setXLink(main)
            y = values(lc, key)
            self._add(plot, t, y, theme.TEXT_DIM, "o", join, 5)
            if not np.isfinite(y).any():
                left.setStyle(showValues=False)
                note = pg.TextItem("Not recorded for this light curve", color=theme.TEXT_FAINT, anchor=(0.5, 0.5))
                note.setParentItem(plot.vb)
                plot.vb.sigResized.connect(lambda vb, item=note: item.setPos(vb.width() / 2, vb.height() / 2))
            self.plots.append(plot)

    def over(self, plot: Any, keys: Sequence[str], lc: LightCurve, t: np.ndarray, span: tuple[float, float], upside_down: bool,
             join: bool, first_color: int) -> list[Key]:  # fmt: skip
        """Every quantity stretched to the same height, larger values always higher up."""
        legend = []
        for n, key in enumerate(keys):
            y = values(lc, key)
            name = short_name(key)
            if not np.isfinite(y).any():
                continue
            lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
            share = (y - lo) / (hi - lo) if hi > lo else np.where(np.isfinite(y), 0.5, np.nan)
            if upside_down:
                share = 1 - share
            color = theme.PLOT_SERIES[(first_color + n) % len(theme.PLOT_SERIES)]
            symbol = OVER_SYMBOLS[n % len(OVER_SYMBOLS)]
            self._add(plot, t, span[0] + share * (span[1] - span[0]), color, symbol, join, 7)
            unit = cv.AUX[key][1]
            legend.append(Key(f"{name}, {amount(lo)} to {amount(hi)}{f' {unit}' if unit else ''} (scaled to fit)", color, "point", symbol))
        return legend

    def mark(self, index: int | None) -> None:
        """Ring the exposure that is chosen in the light curve, in every graph."""
        for k in self._tracks:
            on = index is not None and index < len(k.t) and np.isfinite(k.t[index]) and np.isfinite(k.y[index])
            k.ring.setData([k.t[index]] if on else [], [k.y[index]] if on else [])


class GraphMenu(QMenu):
    """Tick any number of quantities. The menu stays open meanwhile."""

    changed = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        kept = kit.recall("curves.extras", None)
        if kept is None:  # up to version 1.0.1 there was one extra graph
            kept = [kit.recall("curves.strip", "")]
        self.keys = [k for k in EXTRAS if isinstance(kept, list) and k in kept]
        arrange = kit.recall("curves.arrange", BELOW)
        self.arrange = arrange if arrange in dict(LAYOUTS) else BELOW
        self.setToolTipsVisible(True)
        kit.fill_menu(self, ["Show with the light curve"])
        self.boxes: dict[str, QAction] = {}
        for key in EXTRAS:
            a = self.addAction(short_name(key))
            a.setCheckable(True)
            a.setChecked(key in self.keys)
            a.setToolTip(plain_tip(cv.aux_label(key)))
            a.toggled.connect(lambda on, k=key: self._tick(k, on))
            self.boxes[key] = a
        self.addSeparator()
        self.all = self.addAction("Show all")
        self.all.triggered.connect(lambda: self.show_only(EXTRAS))
        self.none = self.addAction("Only the light curve")
        self.none.triggered.connect(lambda: self.show_only(()))
        self.addSeparator()
        kit.fill_menu(self, ["Arrangement"])
        self._group = QActionGroup(self)
        self.places: dict[str, QAction] = {}
        for key, text in LAYOUTS:
            a = self.addAction(text)
            a.setCheckable(True)
            a.setChecked(key == self.arrange)
            a.triggered.connect(lambda _on=False, k=key: self.place(k))
            self._group.addAction(a)
            self.places[key] = a

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        a = self.actionAt(event.position().toPoint())
        if a is not None and a.isCheckable() and a.isEnabled():
            a.trigger()
            return
        super().mouseReleaseEvent(event)

    def _tick(self, key: str, on: bool) -> None:
        self.show_only([k for k in EXTRAS if (on if k == key else k in self.keys)])

    def show_only(self, keys: Sequence[str]) -> None:
        keys = [k for k in EXTRAS if k in keys]
        if keys == self.keys:
            return
        self.keys = keys
        kit.remember("curves.extras", keys)
        for k, a in self.boxes.items():
            a.blockSignals(True)
            a.setChecked(k in keys)
            a.blockSignals(False)
        self.changed.emit()

    def place(self, arrange: str) -> None:
        self.places[arrange].setChecked(True)
        if arrange != self.arrange:
            self.arrange = arrange
            kit.remember("curves.arrange", arrange)
            self.changed.emit()

    def follow(self, lc: LightCurve | None) -> None:
        """Say which quantities this star does not have."""
        for key, a in self.boxes.items():
            missing = lc is not None and not recorded(lc, key)
            a.setText(short_name(key) + (" (not recorded)" if missing else ""))
