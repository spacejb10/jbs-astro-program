"""The small graph in the details of a sky event: how the brightness usually changes around the predicted moment."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QWidget

from ..catalogues import events as ev
from ..catalogues import shapes
from ..catalogues.client import OfflineMiss
from . import kit, theme
from .background import Latest
from .sky_lists import SkyLists
from .widgets import button, column, label, row

ALLOWED = "sky.measured.archives"  # remembered: the user agreed that the positions of clicked stars are sent
HEIGHT = 190
FETCHING = "Looking for real measurements"


class _Plot(pg.PlotWidget):
    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()  # the panel scrolls, the graph does not zoom


class DipGraph(QWidget):
    def __init__(self, sky: SkyLists):
        super().__init__()
        self.sky = sky
        self.entry: ev.Known | None = None
        self.measured: shapes.Measured | None = None
        self._asked: ev.Known | None = None
        self._latest = Latest(self)
        self._wait = QTimer(self, singleShot=True, interval=350)  # stepping through the list asks for nothing
        self._wait.timeout.connect(self._ask)
        self.title = label(role="heading")
        self.origin = label(role="faint", wrap=True)
        self.plot = _Plot()
        self.plot.setFixedHeight(HEIGHT)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(False, False)
        self.plot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.text = label(role="dim", wrap=True)
        self.load = button("Show its real measurements", self._allow)
        self.setLayout(column(self.title, self.origin, self.plot, self.text, row(self.load, None), spacing=theme.S2))

    # ---- what to show --------------------------------------------------------------------------
    def show_entry(self, e: ev.Known | None) -> None:
        if e is self.entry:
            return
        self.entry, self.measured, self._asked = e, None, None
        self._latest.cancel()
        self._wait.stop()
        if e is None:
            return
        self.title.setText("Usual dip" if e.kind in (ev.TRANSIT, ev.ECLIPSE) else "Usual change in brightness")
        if kit.recall(ALLOWED, False) or not self.sky.online:  # offline an earlier answer may be stored
            self._say(FETCHING)
            self._wait.start()
        else:
            self._say(
                "The space telescopes TESS and Gaia measured most of these. To get their measurements, the position of this star is sent "
                "to the VizieR catalogue service and to MAST, the archive of TESS. After that the others you click load by themselves.",
                "Show real measurements")

    def _say(self, text: str, action: str = "") -> None:
        """Text in place of the measurements. A planet keeps its calculated dip above it."""
        e = self.entry
        drawn = e is not None and e.kind == ev.TRANSIT and self._draw_planet(e)
        self.plot.setVisible(drawn)
        self.origin.setVisible(drawn)
        self.text.setText(text)
        self.load.setVisible(bool(action))
        self.load.setText(action)

    def _allow(self) -> None:
        kit.remember(ALLOWED, True)
        self._say(FETCHING)
        self._ask()

    def _ask(self) -> None:
        e = self.entry
        if e is None or self._asked is e:
            return
        if not self.isVisible():
            return  # asked again by showEvent
        self._asked = e
        client = self.sky.client()
        self._latest.run(lambda _wanted: shapes.measurements(client, e), self._have, self._failed)

    def showEvent(self, event: object) -> None:
        super().showEvent(event)  # type: ignore[arg-type]
        if self.measured is None and (kit.recall(ALLOWED, False) or not self.sky.online):
            self._wait.start()

    def _failed(self, exc: Exception) -> None:
        self._asked = None
        self.sky.forget_client()
        if isinstance(exc, OfflineMiss):
            self._say("Its measurements are not stored here, and online lookups are switched off in Settings.")
        else:
            self._say(f"The measurements could not be fetched. {exc}", "Try again")

    def _have(self, m: shapes.Measured | None) -> None:
        e = self.entry
        if e is None:
            return
        if m is None:
            self._say("No measurements of this transit were found in the TESS light curves this application reads." if e.kind == ev.TRANSIT else
                      "No TESS or Gaia measurements were found that show this star changing with its period, so there is no graph.")
            return
        self.measured = m
        if e.kind == ev.TRANSIT:
            self._draw_transit(e, m)
        elif m.sector:
            self._draw_tess(e, m)
        else:
            self._draw_gaia(e, m)

    # ---- drawing -------------------------------------------------------------------------------
    def _frame(self, days: float, y_label: str) -> tuple[float, str]:
        """Empties the graph. Returns the factor from days to the unit of the time axis."""
        factor, unit = (24.0, "Hours") if days < 3 else (1.0, "Days")
        self.plot.clear()
        theme.style_plot(self.plot, f"{unit} from the predicted moment", y_label)
        self.plot.getAxis("left").setWidth(58)
        self.plot.addItem(pg.InfiniteLine(0, 90, pen=pg.mkPen(theme.TEXT_FAINT, width=1, style=Qt.PenStyle.DashLine)))
        for w in (self.plot, self.origin):
            w.show()
        self.load.hide()
        return factor, unit

    def _draw_planet(self, e: ev.Known) -> bool:
        """The calculated dip alone. False when the catalogue does not say how deep or how long it is."""
        dip = shapes.expected_dip(e)
        if dip is None:
            return False
        t, y = dip
        factor, _ = self._frame(e.duration or 0, "Brightness, %")
        self.plot.plot(t * factor, y * 100, pen=pg.mkPen(theme.PLOT_SERIES[0], width=2), antialias=True)
        self.plot.getViewBox().invertY(False)
        self.plot.getViewBox().setRange(xRange=(t[0] * factor, t[-1] * factor), yRange=(100 - 115 * (e.change or 0), 100 + 12 * (e.change or 0)), padding=0)
        self.origin.setText("Expected shape, calculated from the published depth and duration. Not a measurement.")
        return True

    def _points(self, x: np.ndarray, y: np.ndarray, size: int, color: str, tip: str) -> None:
        self.plot.addItem(pg.ScatterPlotItem(x, y, size=size, pen=None, brush=pg.mkBrush(color), hoverable=True, hoverSize=size + 3,
                                             tip=lambda x, y, data: tip.format(x=x, y=y)))  # fmt: skip

    def _tess_origin(self, m: shapes.Measured, count: int, extra: str = "") -> None:
        self.origin.setText(f"{count:,} real measurements by the TESS space telescope, {ev.year_of(float(np.median(m.jd)))} "
                            f"(sector {m.sector}), laid over each other with the period.{extra}")  # fmt: skip

    def _draw_transit(self, e: ev.Known, m: shapes.Measured) -> None:
        length = e.duration or 0.1
        half = min(1.25 * length, e.period / 2)
        near = np.abs(m.days) <= half
        days, value = m.days[near], m.value[near]
        outside = np.abs(days) > 0.55 * length
        level = float(np.median(value[outside])) if outside.sum() >= 5 else 1.0
        value = value / level
        noise = float(1.4826 * np.median(np.abs(value[outside] - np.median(value[outside])))) if outside.sum() >= 5 else 0.0
        depth = e.change or 0.0
        factor, unit = self._frame(length, "Brightness, %")
        self._points(days * factor, value * 100, 5, theme.PLOT_SERIES[0], "{y:.3f} %, {x:+.1f} " + unit.lower() + " from the predicted moment")
        dip = shapes.expected_dip(e)
        if dip is not None:
            self.plot.plot(dip[0] * factor, dip[1] * 100, pen=pg.mkPen(theme.PLOT_SERIES[1], width=2), antialias=True)
        lo = min(float(np.percentile(value, 1)), 1 - depth) - noise
        hi = float(np.percentile(value, 99)) + noise
        box = self.plot.getViewBox()
        box.invertY(False)
        box.setRange(xRange=(-half * factor, half * factor), yRange=(lo * 100, hi * 100), padding=0.05)
        self._tess_origin(m, len(days), " The line is not measured: it is calculated from the published depth and duration." if dip is not None else "")
        inside = int((np.abs(days) < 0.35 * length).sum())
        if depth and depth < 3 * noise / max(inside, 1) ** 0.5:
            self.text.setText("This dip is too shallow to stand out from the scatter of one month of TESS.")
        else:
            self.text.setText("The dashed line is the predicted moment. TESS sees close neighbours together with the star, which can make the dip look shallower.")

    def _draw_tess(self, e: ev.Known, m: shapes.Measured) -> None:
        factor, unit = self._frame(e.period, "Brightness, %")
        top = float(np.percentile(m.value, 98))
        y = m.value / top * 100
        self._points(m.days * factor, y, 3, theme.PLOT_SERIES[0], "{y:.1f} %, {x:+.1f} " + unit.lower() + " from the predicted moment")
        box, half = self.plot.getViewBox(), e.period * factor / 2
        box.invertY(False)
        box.setRange(xRange=(-half, half), yRange=(float(y.min()), float(np.percentile(y, 99.8))), padding=0.05)
        self._tess_origin(m, len(y), " 100 % is its usual brightest.")
        self._explain(e)

    def _explain(self, e: ev.Known) -> None:
        what = "deepest part" if e.kind == ev.ECLIPSE else "brightest part"
        self.text.setText(f"The dashed line is the predicted moment. If the {what} lies beside it, expect the prediction to be off by at least that much.")

    def _draw_gaia(self, e: ev.Known, m: shapes.Measured) -> None:
        factor, unit = self._frame(e.period, "Gaia magnitude")
        x = m.days * factor
        err = m.err if m.err is not None else np.zeros(len(x))
        self.plot.addItem(pg.ErrorBarItem(x=x, y=m.value, height=2 * err, pen=pg.mkPen(theme.TEXT_FAINT)))
        self._points(x, m.value, 6, theme.PLOT_SERIES[0], "{y:.3f} mag, {x:+.1f} " + unit.lower() + " from the predicted moment")
        box, half = self.plot.getViewBox(), e.period * factor / 2
        lo, hi = float((m.value - err).min()), float((m.value + err).max())
        box.invertY(True)  # brighter is up
        box.setRange(xRange=(-half, half), yRange=(lo, hi), padding=0.05)
        years = [ev.year_of(float(v)) for v in (m.jd.min(), m.jd.max())]
        self.origin.setText(f"{len(m.value)} real measurements by the Gaia space telescope, {years[0]} to {years[1]}, laid over each other with its period.")
        self._explain(e)

