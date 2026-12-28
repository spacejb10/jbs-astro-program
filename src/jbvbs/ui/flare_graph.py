"""The Sun's X-rays over the last three days. Each step of the scale, A to X, is ten times stronger than the one below."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QWheelEvent

from . import theme

LETTERS = ((-7.5, "A"), (-6.5, "B"), (-5.5, "C"), (-4.5, "M"), (-3.5, "X"))
NAMED = 3  # the strongest flares carry their class


class FlareGraph(pg.PlotWidget):
    def __init__(self) -> None:
        self.dates = pg.DateAxisItem(orientation="bottom")
        super().__init__(axisItems={"bottom": self.dates})
        self.setMenuEnabled(False)
        self.setMouseEnabled(False, False)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName("X-rays from the Sun over the last three days")
        self.named: list[str] = []

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()  # the page scrolls, the graph does not zoom

    def show_flux(self, points: Sequence[Sequence[float]], flares: Sequence[dict[str, Any]], utc: bool) -> None:
        self.clear()
        self.named = []
        self.dates.utcOffset = 0 if utc else None
        theme.style_plot(self, "UTC" if utc else "Local time", "Flare class", grid=False)
        left = self.getAxis("left")
        left.setTicks([LETTERS])
        left.setWidth(44)
        if not points:
            return
        t, flux = np.array(points, float).T
        x, y = (t - 2440587.5) * 86400, np.log10(flux)
        gap = np.flatnonzero(np.diff(x) > 600)  # nothing was measured there, so no line runs across
        x, y = np.insert(x, gap + 1, x[gap]), np.insert(y, gap + 1, np.nan)
        top = max(-4.0, float(np.nanmax(y)) + 0.35)
        self.getViewBox().setRange(xRange=(x[0], x[-1]), yRange=(min(-7.2, float(np.nanmin(y)) - 0.1), top), padding=0)
        for level in (-7, -6, -5, -4):
            self.addItem(pg.InfiniteLine(level, 0, pen=pg.mkPen(theme.PLOT_GRID, width=1)))
        self.plot(x, y, pen=pg.mkPen(theme.PLOT_SERIES[0], width=2), connect="finite", antialias=True)
        for f in sorted((f for f in flares if t[0] <= f["peak"] <= t[-1]), key=lambda f: ("ABCMX".find(f["size"][0]), float(f["size"][1:] or 0)), reverse=True)[:NAMED]:
            at = int(np.abs(t - f["peak"]).argmin())
            share = (t[at] - t[0]) / max(t[-1] - t[0], 1e-9)
            text = pg.TextItem(f["size"], color=theme.PLOT_TEXT, anchor=(0 if share < 0.05 else 1 if share > 0.95 else 0.5, 1))
            text.setPos((t[at] - 2440587.5) * 86400, float(np.log10(flux[at])))
            self.addItem(text)
            self.named.append(f["size"])
