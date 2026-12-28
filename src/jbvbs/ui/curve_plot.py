"""The light-curve graph: measured points with error bars, flags, optional means and fitted curves, with extra graphs.

Measurements are points. Lines appear only for fitted curves (modelled), or between exposures that directly follow
each other, which the user can switch off. More than three stars are drawn one above the other, because more colours on top of
each other cannot be told apart by everybody. The same class draws the small graph in the candidate details.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from html import escape
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import QFontMetricsF, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QToolTip, QVBoxLayout, QWidget

from ..core.models import Candidate, LightCurve, Measurement
from ..reporting import curves as cv
from ..reporting.text import jd_to_iso
from . import format as fmt
from . import theme
from .curve_extras import BELOW, BESIDE, OVER, Extras, min_height
from .legend import Key, Legend
from .time_ticks import clock, nice_seconds
from .widgets import Scroll, plain_tip

MAX_OVERLAID = 3
MAX_CURVES = 8
TIME, PHASE, TRANSIT = "time", "phase", "transit"
FLAG_SYMBOLS: dict[int, str] = dict(
    zip((int(b) for b in cv.FLAG_LABELS), ("s", "x", "+", "t", "d", "t1", "t2", "t3", "p"), strict=True)
)
CURVE_SYMBOLS = ("o", "t1", "s")
PICK_PX = 14  # how close the pointer must be to a point
NAME_WIDTH = 104  # widest margin for the names when the stars are drawn one above the other


@dataclass(frozen=True, slots=True)
class Options:
    unit: str = cv.FLUX
    system: str = cv.UTC_CLOCK
    view: str = TIME
    errors: bool = True
    join: bool = False
    bin_d: float = 0.0  # width of the means in days, 0 = off
    aux: tuple[str, ...] = ()  # keys of LightCurve.aux, each a graph of its own
    arrange: str = BELOW  # where those stand


class DayAxis(pg.AxisItem):
    """Shows ``t0 + value`` days: as decimal days after t0, or as UTC clock time."""

    def __init__(self) -> None:
        super().__init__("bottom")
        self.t0, self.as_clock = 0.0, False

    def tickSpacing(self, minVal: float, maxVal: float, size: float) -> list[tuple[float, float]]:
        if not self.as_clock:
            return super().tickSpacing(minVal, maxVal, size)
        # A mark with its date needs about twice the room of one with the time alone.
        dated = jd_to_iso(self.t0 + minVal)[:10] != jd_to_iso(self.t0 + maxVal)[:10]
        step = nice_seconds((maxVal - minVal) * 86400, int(size // (104 if dated else 64))) / 86400
        # t0 is a whole Julian day, which begins at noon: marks for whole dates are half a day off.
        return [(step, 0.5 if step >= 1 else 0.0)]

    def tickStrings(self, values: Sequence[float], scale: float, spacing: float) -> list[str]:
        if not self.as_clock:
            return super().tickStrings(values, scale, spacing)
        dated = len({jd_to_iso(self.t0 + v)[:10] for v in values}) > 1
        return [clock(self.t0 + v, spacing * 86400, dated) for v in values]


@dataclass(slots=True)
class _Shown:
    """What the pointer can pick in one panel."""

    plot: pg.PlotItem
    rows: list[tuple[int, cv.Points]]  # (number of the curve, its points as drawn)


def describe_point(lc: LightCurve, i: int) -> str:
    e = lc.rel_flux_err[i] if i < len(lc.rel_flux_err) else None
    value = fmt.measurement(Measurement("", lc.rel_flux[i], "", e))
    lines = [f"{fmt.date_time(jd_to_iso(lc.jd_utc_mid[i]))} UTC",
             f"Relative flux {value}" + (", uncertainty not known" if fmt.missing(e) else "")]  # fmt: skip
    if flags := lc.flags[i] if i < len(lc.flags) else 0:
        lines.append(f"{cv.flag_text(flags)} ({'not used' if cv.is_blocking(flags) else 'still used'} in statistics)")
    if i in cv.odd_points(lc):
        lines.append("Unusual point")
    return "\n".join(lines)


def star_name(lc: LightCurve) -> str:
    """ "Star 3" out of "Precision check, no dip found: Star 3 at raw pixel (3251, 1424)"."""
    m = re.search(r"\bStar \d+\b", lc.label)
    return m[0] if m else lc.label


def distinct_names(curves: Sequence[LightCurve], names: Sequence[str] = ()) -> list[str]:
    """Short names. Curves of one star from different runs get the number of their run."""
    out = list(names) if len(names) == len(curves) else [star_name(lc) for lc in curves]
    return [f"{n}, run {lc.run_id}" if out.count(n) > 1 and lc.run_id is not None else n for n, lc in zip(out, curves, strict=True)]


class CurvePlot(QWidget):
    picked = Signal(int, int)  # number of the curve, position in its lists
    zoom_changed = Signal(bool)  # whether only a part is shown because the user zoomed or moved the graph
    opened = Signal()  # the small graph was clicked

    def __init__(self, compact: bool = False) -> None:
        """``compact``: a small picture of the curve inside a scrolling page. It takes no wheel and no zoom."""
        super().__init__()
        self.compact = compact
        self.names: list[str] = []
        self.curves: list[LightCurve] = []
        self.candidate: Candidate | None = None
        self.options = Options()
        self.chosen: tuple[int, int] | None = None
        self._shown: list[_Shown] = []
        self._rings: list[pg.ScatterPlotItem] = []
        self.extras = Extras()
        self._rows = 0  # of the grid, in the last drawing
        self._view_key: Any = None
        self._zoomed = False
        self._tip: tuple[int, int] | None = None
        self.legend = Legend()
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground(theme.PLOT_BG)
        self.graphics.setMinimumSize(200, 160)
        self.graphics.setAccessibleName("Light-curve graph")
        self.graphics.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the arrow keys belong to this widget
        self.graphics.ci.setContentsMargins(2, 8, 12, 2)
        self.graphics.ci.setSpacing(4)
        if compact:
            self.graphics.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(self.legend)
        if compact:
            lay.addWidget(self.graphics, 1)
        else:  # many graphs in a low window: scroll instead of squeezing them. The wheel still zooms.
            self.area = Scroll(self.graphics)
            lay.addWidget(self.area, 1)
        scene = self.graphics.scene()
        scene.sigMouseMoved.connect(self._moved)
        scene.sigMouseClicked.connect(self._clicked)
        self.graphics.viewport().installEventFilter(self)
        self.set_data([])

    # ---- drawing -------------------------------------------------------------------------------
    def set_data(
        self, curves: Sequence[LightCurve], candidate: Candidate | None = None, options: Options | None = None,
        names: Sequence[str] = (),
    ) -> None:  # fmt: skip
        """Redraw. The user's zoom is kept while the same curves are shown on the same axes."""
        self.curves = list(curves)[:MAX_CURVES]
        self.names = distinct_names(self.curves, names)
        self.candidate = candidate if len(self.curves) == 1 else None
        o = options or self.options
        if o.system == cv.BJD and not all(map(cv.has_bjd, self.curves)):
            o = replace(o, system=cv.JD)  # one curve without BJD would otherwise vanish or be off by minutes
        self.options = o
        key = ([(c.run_id, c.id, c.key) for c in self.curves], o.unit, o.system, o.view)
        # Only a range the user chose is worth keeping. The automatic one may not have been worked out yet, and keeping
        # it then would freeze the graph on an empty piece of the axis.
        self._set_zoomed(self._zoomed and key == self._view_key)
        ranges = [s.plot.vb.viewRange() for s in self._shown] if self._zoomed else []
        self._view_key = key
        self.graphics.clear()
        self._shown, self._rings, keys = [], [], []
        self.extras.clear()
        together = len(self.curves) <= MAX_OVERLAID
        panels = [list(enumerate(self.curves))] if together else [[(i, c)] for i, c in enumerate(self.curves)]
        t0 = self._origin()
        widest = max((QFontMetricsF(theme.ui_font(12)).horizontalAdvance(n) for n in self.names), default=0) + 12
        self.graphics.ci.layout.setColumnFixedWidth(0, 0 if together else min(NAME_WIDTH, widest))
        for number, members in enumerate(panels):
            plot = self._panel(number, t0, o)
            if not together:
                self._name(number)
            shown = _Shown(plot, [])
            for slot, lc in members:
                color = theme.PLOT_SERIES[slot] if together else theme.PLOT_POINT
                symbol = CURVE_SYMBOLS[slot] if together else "o"
                keys += self._draw(shown, slot, lc, t0, color, symbol, single=len(members) == 1)
            ring = pg.ScatterPlotItem(size=17, pen=pg.mkPen(theme.FOCUS, width=2), brush=None, symbol="o")
            ring.setZValue(20)
            plot.addItem(ring, ignoreBounds=True)
            self._rings.append(ring)
            self._shown.append(shown)
        self._link(ranges)
        keys += self._draw_extras(len(panels), t0, o)
        self.legend.set_keys(list({k.text: k for k in keys}.values()))
        if self.chosen and self.chosen[0] >= len(self.curves):
            self.chosen = None
        self._mark()

    def _name(self, number: int) -> None:
        """The name of a star in the margin beside its panel, where it covers no measurement."""
        fm = QFontMetricsF(theme.ui_font(12))
        text = fm.elidedText(self.names[number], Qt.TextElideMode.ElideMiddle, NAME_WIDTH - 12)
        item = self.graphics.addLabel(escape(text), row=number, col=0, color=theme.TEXT, size="12px", justify="left")
        item.setToolTip(plain_tip(self.names[number]))

    def _origin(self) -> float:
        starts = [float(np.nanmin(t)) for c in self.curves if np.isfinite(t := cv.times(c, self._system())).any()]
        return math.floor(min(starts)) if starts and self.options.view != PHASE else 0.0

    def _system(self) -> str:
        return cv.JD if self.options.system == cv.UTC_CLOCK else self.options.system

    def x_label(self) -> str:
        o = self.options
        if o.view == PHASE:
            return "Phase, 0 to 1 (each point drawn once)"
        name, t0 = cv.TIME_LABELS[o.system], self._origin()
        if not t0:
            return name
        if o.system == cv.UTC_CLOCK:
            known = [t for c in self.curves for t in c.jd_utc_mid if t == t]
            return f"Time (UTC), {fmt.date_range([jd_to_iso(min(known)), jd_to_iso(max(known))])}"
        return f"{name}, days after {t0:.0f}"

    def _panel(self, number: int, t0: float, o: Options) -> pg.PlotItem:
        axis = DayAxis()
        axis.t0, axis.as_clock = t0, o.system == cv.UTC_CLOCK and o.view != PHASE
        plot = self.graphics.addPlot(row=number, col=1, axisItems={"bottom": axis})
        together = len(self.curves) <= MAX_OVERLAID
        last = together or number == len(self.curves) - 1
        y = {cv.FLUX: "Relative flux", cv.MAG: "Differential magnitude"}[o.unit]
        theme.style_plot(plot, self.x_label() if last else "", y if together else "")
        if not last:  # one time axis below all of them; the upright lines of the grid stay
            axis.setStyle(showValues=False)
            axis.setHeight(4)
        if not together:
            plot.getAxis("left").setTickDensity(0.7)
        plot.vb.sigRangeChangedManually.connect(self._moved_by_hand)
        plot.vb.setMenuEnabled(False)
        plot.vb.invertY(o.unit == cv.MAG)
        plot.vb.setDefaultPadding(0.04 if together else 0.06)
        plot.getAxis("left").setWidth(64)
        if not self.curves:  # no scale without data
            for side in ("left", "bottom"):
                plot.getAxis(side).setStyle(showValues=False, tickLength=0)
            plot.showGrid(False, False)
        return plot

    def _points(self, lc: LightCurve) -> cv.Points | None:
        o = self.options
        if o.view != PHASE:
            return cv.points(lc, o.unit, self._system())
        period = cv.best_period(lc)
        return cv.points(lc, o.unit, t=cv.phases(lc, period)) if period else None

    def _draw(
        self, shown: _Shown, slot: int, lc: LightCurve, t0: float, color: str, symbol: str, single: bool
    ) -> list[Key]:
        o, plot = self.options, shown.plot
        p = self._points(lc)
        if p is None:
            return []
        p.t = p.t - t0
        shown.rows.append((slot, p))
        keys: list[Key] = []
        if o.view == TRANSIT:
            keys += self._transit(plot, lc, t0)
        elif o.view == TIME and cv.prediction_of(lc, self.candidate) is not None:
            keys += self._dip_band(plot, lc, t0) + self._prediction(plot, lc, t0)
        if o.join and o.view != PHASE:
            for rows in cv.joinable(p):
                line = pg.PlotCurveItem(p.t[rows], p.y[rows], pen=pg.mkPen(color, width=1.5 if single else 1), antialias=True)
                line.setOpacity(0.85 if single else 0.6)
                plot.addItem(line)
        if o.errors and p.size:
            size = np.vstack([p.down, p.up])
            endless = np.isinf(size)  # the faint side of a magnitude whose flux interval reaches zero
            size = np.where(np.isfinite(size), size, 0.0)
            pen = pg.mkPen(theme.PLOT_ERRORBAR if single and color == theme.PLOT_POINT else color, width=1)
            bars = pg.ErrorBarItem(x=p.t, y=p.y, bottom=size[0], top=size[1], beam=0, pen=pen)
            if not single:
                bars.setOpacity(0.55)
            plot.addItem(bars)
            if (rows := np.flatnonzero(endless.any(axis=0))).size:
                far = np.where(endless[:, rows], 1000.0, 0.0)  # beyond any axis, and left out of the automatic scale
                rest = pg.ErrorBarItem(x=p.t[rows], y=p.y[rows], bottom=far[0], top=far[1], beam=0, pen=pen)
                plot.addItem(rest, ignoreBounds=True)
        name = self.names[slot] if len(self.curves) > 1 else "Measured"
        clean = np.flatnonzero(p.flags == 0)
        self._dots(plot, p, clean, symbol, color, filled=True)
        if len(self.curves) <= MAX_OVERLAID or slot == 0:
            text = name if len(self.curves) <= MAX_OVERLAID else "Measured"
            keys.append(Key(f"{text} ({clean.size:,})" if len(self.curves) <= MAX_OVERLAID else text, color, "point", symbol))
        main = np.array([cv.main_flag(int(f)) for f in p.flags], dtype=int)
        for bit, title in cv.FLAG_LABELS.items():
            rows = np.flatnonzero((p.flags != 0) & (main == int(bit)))
            if not rows.size:
                continue
            blocking = cv.is_blocking(int(bit))
            tint = theme.PLOT_FLAGGED if blocking and single else color
            self._dots(plot, p, rows, FLAG_SYMBOLS[int(bit)], tint, filled=False)
            text = f"{title}, {'not used in statistics' if blocking else 'still used'}"
            neutral = theme.PLOT_FLAGGED if blocking or len(self.curves) > 1 else color
            keys.append(Key(text, neutral, "hollow", FLAG_SYMBOLS[int(bit)]))
        odd = np.flatnonzero(p.unusual)
        if odd.size:
            plot.addItem(pg.ScatterPlotItem(p.t[odd], p.y[odd], size=14, pen=pg.mkPen(theme.TEXT, width=1.2), brush=None))
            keys.append(Key("Unusual point", theme.TEXT, "ring"))
        if o.bin_d > 0 and o.view != PHASE:
            keys += self._means(plot, lc, t0, color if len(self.curves) > 1 else theme.TEXT)
        return keys

    @staticmethod
    def _dots(plot: pg.PlotItem, p: cv.Points, rows: np.ndarray, symbol: str, color: str, filled: bool) -> None:
        if rows.size:
            pen = pg.mkPen(theme.PLOT_BG, width=1) if filled else pg.mkPen(color, width=1.4)
            plot.addItem(
                pg.ScatterPlotItem(p.t[rows], p.y[rows], size=8, symbol=symbol, pen=pen, brush=pg.mkBrush(color) if filled else None)
            )

    def _means(self, plot: pg.PlotItem, lc: LightCurve, t0: float, color: str) -> list[Key]:
        b = cv.binned(lc, self.options.bin_d, self.options.unit, self._system())
        if not b.t.size:
            return []
        size = np.where(np.isfinite([b.down, b.up]), [b.down, b.up], 0.0)
        plot.addItem(pg.ErrorBarItem(x=b.t - t0, y=b.y, bottom=size[0], top=size[1], beam=0, pen=pg.mkPen(color, width=2)))
        plot.addItem(
            pg.ScatterPlotItem(b.t - t0, b.y, size=12, symbol="d", pen=pg.mkPen(theme.PLOT_BG, width=1.5), brush=pg.mkBrush(color))
        )
        minutes = self.options.bin_d * 1440
        return [Key(f"Means over {minutes:g} min of used points (calculated)", color, "point", "d")]

    def _dip_band(self, plot: pg.PlotItem, lc: LightCurve, t0: float) -> list[Key]:
        dip = cv.dip_of(lc, self.candidate)
        if dip is None:
            return []
        shift = cv.time_shift(lc, dip.mid_jd, self._system())
        middle, half = dip.mid_jd + shift - t0, dip.duration_d / 2
        fill = pg.mkColor(theme.PLOT_MODEL)
        fill.setAlpha(38)
        band = pg.LinearRegionItem((middle - half, middle + half), movable=False, brush=fill, pen=pg.mkPen(None))
        band.setZValue(-10)
        plot.addItem(band, ignoreBounds=True)
        how = "modelled" if dip.modelled else "calculated, box search"
        return [Key(f"Possible transit window ({how})", theme.PLOT_MODEL, "band")]

    def _prediction(self, plot: pg.PlotItem, lc: LightCurve, t0: float) -> list[Key]:
        """What a catalogue predicts: outlined band, dashed middle, and one sigma around the middle hatched."""
        p, system = cv.prediction_of(lc, self.candidate), self._system()
        if p is None or (mid := p.mid(system)) is None:
            return []
        window, middle, error = p.labels
        keys = []
        for ends, text, alpha, z in ((p.window(system), window, 36, -9), (p.spread(system), error, 150, -8)):
            if ends is None:
                continue
            fill = pg.mkColor(theme.PLOT_PREDICTED)
            fill.setAlpha(alpha)
            sigma = text is error
            brush = pg.mkBrush(fill)
            if sigma:
                brush.setStyle(Qt.BrushStyle.BDiagPattern)
            edge = pg.mkPen(None) if sigma else pg.mkPen(theme.PLOT_PREDICTED, width=1, style=Qt.PenStyle.DotLine)
            band = pg.LinearRegionItem((ends[0] - t0, ends[1] - t0), movable=False, brush=brush, pen=edge)
            band.setZValue(z)
            plot.addItem(band, ignoreBounds=True)
            keys.append(Key(text, theme.PLOT_PREDICTED, "band"))
        line = pg.InfiniteLine(mid - t0, angle=90, movable=False, pen=theme.data_pen(theme.PLOT_PREDICTED, dashed=True))
        line.setZValue(-7)
        plot.addItem(line, ignoreBounds=True)
        t = cv.times(lc, system)
        lo, hi = p.window(system) or (mid, mid)
        if self.options.view == TIME and (lo < np.nanmin(t) or hi > np.nanmax(t)):  # at most one duration outside
            self._show_range(plot, min(lo, float(np.nanmin(t))) - t0, max(hi, float(np.nanmax(t))) - t0, 0.04)
        keys.append(Key(middle if p.duration_d else f"{window}: {middle.lower()}", theme.PLOT_PREDICTED, "line"))
        return keys

    @staticmethod
    def _show_range(plot: Any, lo: float, hi: float, padding: float) -> None:
        plot.setXRange(lo, hi, padding=padding)

    def _transit(self, plot: pg.PlotItem, lc: LightCurve, t0: float) -> list[Key]:
        dip = cv.dip_of(lc, self.candidate)
        if dip is None:
            return []
        keys = self._dip_band(plot, lc, t0) + self._prediction(plot, lc, t0)
        for m in lc.models:
            t, y = cv.fitted(lc, m, self.options.unit, self._system())
            if t.size:
                line = pg.PlotCurveItem(t - t0, y, pen=theme.data_pen(theme.PLOT_MODEL), antialias=True)
                line.setZValue(10)
                plot.addItem(line)
                keys.append(Key(f"{m.get('label', 'Fitted curve')} (modelled)", theme.PLOT_MODEL, "line"))
        plot.vb.setAutoVisible(y=True)
        shift = cv.time_shift(lc, dip.mid_jd, self._system()) - t0
        lo, hi = cv.transit_view(dip, cv.prediction_of(lc, self.candidate))
        self._show_range(plot, lo + shift, hi + shift, 0)
        return keys

    def _draw_extras(self, n_panels: int, t0: float, o: Options) -> list[Key]:
        """The extra quantities, always those of the first curve."""
        grid = self.graphics.ci.layout
        wanted = o.aux if o.view != PHASE and self.curves else ()
        arrange = BELOW if o.arrange == OVER and len(self.curves) > MAX_OVERLAID else o.arrange
        grid.setColumnStretchFactor(1, 1)
        grid.setColumnStretchFactor(2, 1 if wanted and arrange == BESIDE else 0)
        rows = n_panels + (len(wanted) if arrange == BELOW else 0)
        for row in range(max(rows, self._rows)):  # rows of the last drawing stay in the grid, with their spacing
            grid.setRowStretchFactor(row, 3 if row < n_panels else 1 if row < rows else 0)
            grid.setRowSpacing(row, 4 if row < rows - 1 else 0)
        self._rows = rows
        if not self.compact:
            self.graphics.setMinimumHeight(min_height(n_panels, len(wanted), arrange) if wanted else 160)
        if not wanted:
            return []
        lc = self.curves[0]
        t = cv.times(lc, self._system()) - t0
        if arrange == OVER:
            y = np.concatenate([p.y[np.isfinite(p.y)] for s in self._shown for _, p in s.rows] or [np.zeros(0)])
            lo, hi = (float(y.min()), float(y.max())) if y.size else (0.0, 1.0)
            span = (lo, hi) if hi > lo else (lo - 0.01, hi + 0.01)
            return self.extras.over(self._shown[0].plot, o.aux, lc, t, span, o.unit == cv.MAG, o.join, len(self.curves))

        def axis() -> DayAxis:
            a = DayAxis()
            a.t0, a.as_clock = t0, o.system == cv.UTC_CLOCK
            return a

        self.extras.separate(self.graphics, o.aux, lc, t, arrange, n_panels, self._shown[0].plot, axis, o.join)
        for plot in self.extras.plots:
            plot.vb.sigRangeChangedManually.connect(self._moved_by_hand)
        return []

    def _link(self, ranges: list[Any]) -> None:
        for s in self._shown[1:]:
            s.plot.setXLink(self._shown[0].plot)
        for s, (x, y) in zip(self._shown, ranges, strict=False):
            s.plot.vb.setRange(xRange=x, yRange=y, padding=0)

    def _set_zoomed(self, on: bool) -> None:
        if on != self._zoomed:
            self._zoomed = on
            self.zoom_changed.emit(on)

    def _moved_by_hand(self, _axes: Any) -> None:
        self._set_zoomed(True)

    def fit(self) -> None:
        """Show everything again."""
        self._view_key = None
        self.set_data(self.curves, self.candidate, self.options, self.names)

    # ---- pointer and keyboard ------------------------------------------------------------------
    def _nearest(self, pos: QPointF) -> tuple[int, int] | None:
        for s in self._shown:
            vb = s.plot.vb
            if not s.plot.isVisible() or not vb.sceneBoundingRect().contains(pos):
                continue
            here, best = vb.mapSceneToView(pos), None
            px, py = vb.viewPixelSize()
            for slot, p in s.rows:
                if not p.size or not px or not py:
                    continue
                d = np.hypot((p.t - here.x()) / px, (p.y - here.y()) / py)
                i = int(np.argmin(d))
                if d[i] <= PICK_PX and (best is None or d[i] < best[0]):
                    best = (float(d[i]), slot, int(p.index[i]))
            if best:
                return best[1], best[2]
        return None

    def _moved(self, pos: QPointF) -> None:
        hit = None if self.compact else self._nearest(pos)
        if hit is None:
            self._hide_tip()
        elif hit != self._tip:
            self._tip = hit
            at = self.graphics.viewport().mapToGlobal(self.graphics.mapFromScene(pos))
            QToolTip.showText(at, self._describe(hit), self.graphics)

    def _hide_tip(self) -> None:
        if self._tip is not None:
            self._tip = None
            QToolTip.hideText()

    def eventFilter(self, _watched: Any, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Leave:
            self._hide_tip()
        return False

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.compact and event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.opened.emit()
        super().mouseReleaseEvent(event)

    def _describe(self, hit: tuple[int, int]) -> str:
        lc = self.curves[hit[0]]
        return (f"{self.names[hit[0]]}\n" if len(self.curves) > 1 else "") + describe_point(lc, hit[1])

    def _clicked(self, event: Any) -> None:
        self.setFocus()
        if event.button() == Qt.MouseButton.LeftButton and (hit := self._nearest(event.scenePos())):
            self.choose(*hit)

    def choose(self, slot: int, index: int) -> None:
        self.chosen = (slot, index)
        self._bring_into_view()
        self._mark()
        self.picked.emit(slot, index)

    def _bring_into_view(self) -> None:
        """The arrow keys can reach a point outside a zoomed graph: move the graph, keep its scale."""
        for s in self._shown:
            for slot, p in s.rows:
                if self.chosen is None or slot != self.chosen[0] or (row := p.at(self.chosen[1])) is None:
                    continue
                for axis, value in enumerate((float(p.t[row]), float(p.y[row]))):
                    lo, hi = s.plot.vb.viewRange()[axis]
                    if not lo <= value <= hi:
                        half = (hi - lo) / 2
                        s.plot.vb.setRange(**{"xRange" if axis == 0 else "yRange": (value - half, value + half)}, padding=0)
                        self._set_zoomed(True)

    def _mark(self) -> None:
        for s, ring in zip(self._shown, self._rings, strict=True):
            at = None
            for slot, p in s.rows:
                if self.chosen and slot == self.chosen[0] and (row := p.at(self.chosen[1])) is not None:
                    at = (p.t[row], p.y[row])
            ring.setData([at[0]] if at else [], [at[1]] if at else [])
        self.extras.mark(self.chosen[1] if self.chosen and self.chosen[0] == 0 else None)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(Qt.Key(event.key()))
        if event.key() == Qt.Key.Key_0:
            self.fit()
        elif step and self._shown and any(p.size for s in self._shown for _, p in s.rows):
            slot = self.chosen[0] if self.chosen else 0
            p = next((p for s in self._shown for n, p in s.rows if n == slot and p.size), None)
            if p is None:
                return
            order = np.argsort(p.t, kind="stable")
            now = p.at(self.chosen[1]) if self.chosen else None
            place = int(np.flatnonzero(order == now)[0]) + step if now is not None else 0
            self.choose(slot, int(p.index[order[min(max(place, 0), order.size - 1)]]))
        else:
            super().keyPressEvent(event)

