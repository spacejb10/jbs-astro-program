"""The drawing of the timeline: exposures, findings below them, and optional graphs, all over one time axis.

It always fills the height it is given, so the time axis is never scrolled out of sight.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from html import escape
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QKeyEvent, QPainter
from PySide6.QtWidgets import QToolTip, QVBoxLayout, QWidget

from . import format as fmt
from . import theme
from . import timeline_model as tm
from .legend import Key, draw_swatch

LANE_MIN, LANE_MAX, STRIP_MIN, AXIS_H, LABEL_W = 24, 58, 62, 44, 138
MAX_BREAK_LABELS = 8  # beyond that the shortened pauses are too narrow for text; pointing at one still tells
MAX_CHANGE_LINES = 60  # filters that alternate every frame would only draw a curtain
PICK_PX = 8
GAP_FROM_PX = 5  # bars narrower than this are drawn without a gap, or nothing would be left of them
HEADING = "Possible findings, unverified"
Item = tm.Bar | tm.Marker | tm.Lasting


class UtcAxis(pg.AxisItem):
    def __init__(self, time: tm.TimeMap) -> None:
        super().__init__("bottom")
        self.time = time
        self._texts: dict[float, str] = {}

    def tickValues(self, minVal: float, maxVal: float, size: float) -> list[tuple[float, list[float]]]:
        found = self.time.ticks(minVal, maxVal, max(1, int(size // 95)))
        self._texts = dict(found)
        return [(1.0, [x for x, _ in found])]

    def tickStrings(self, values: Sequence[float], scale: float, spacing: float) -> list[str]:
        return [self._texts.get(v, "") for v in values]


class RowAxis(pg.AxisItem):
    """The names of the rows, each finding with the symbol it is marked with."""

    def __init__(self, model: tm.Timeline, rows: tuple[float, float]) -> None:
        super().__init__("left")
        self.model, self.rows = model, rows

    def paint(self, p: QPainter, _opt: Any, _widget: Any) -> None:
        m, (top, bottom), h = self.model, self.rows, self.size().height()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        fm = QFontMetricsF(theme.ui_font(12))
        first = len(m.lanes) - len(m.kinds)

        def line(row: float, text: str, color: str, font: Any, left: float = 8, width: float = LABEL_W - 14) -> None:
            y = (row - top) / (bottom - top) * h
            p.setFont(font)
            p.setPen(QColor(color))
            p.drawText(QRectF(left, y - 10, width, 20), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), text)

        for i, name in enumerate(m.lanes):
            row, kind = row_of(m, i), m.kinds[i - first] if i >= first else ""
            left = 30 if kind else 8
            text = fm.elidedText(name, Qt.TextElideMode.ElideRight, LABEL_W - left - 6)
            line(row, text, theme.TEXT, theme.ui_font(12), left)
            if kind:
                y = (row - top) / (bottom - top) * h
                key = Key("", theme.CATEGORY_COLORS.get(kind, theme.PLOT_NEUTRAL), "hollow", theme.CATEGORY_SYMBOLS.get(kind, "o"))
                draw_swatch(p, QRectF(8, y - 8, 16, 16), key)
        if m.kinds:
            # The heading runs on over the graph, where this row is empty.
            line(first, HEADING, theme.TEXT_FAINT, theme.ui_font(12), width=320)


def row_of(m: tm.Timeline, lane: int) -> int:
    """The findings start one row lower than their number says: their heading is in between."""
    return lane + 1 if lane >= len(m.lanes) - len(m.kinds) else lane


class TimeBox(pg.ViewBox):
    """The wheel moves through time; with Ctrl it zooms around the pointer. Dragging moves too."""

    used = Signal()

    def wheelEvent(self, ev: Any, axis: Any = None) -> None:
        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(ev, axis=0)
        else:
            (x0, x1), _y = self.viewRange()
            self.translateBy(x=-(x1 - x0) * ev.delta() / 1200)
            ev.accept()
        self.used.emit()


class TimelinePlot(QWidget):
    picked = Signal(object)  # Bar | None
    opened = Signal(object)  # Bar | Marker | Lasting, on a double click or Enter
    zoom_changed = Signal(bool)  # whether only a part is shown

    def __init__(self) -> None:
        super().__init__()
        self.model = tm.Timeline()
        self.chosen: tm.Bar | None = None
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground(theme.PLOT_BG)
        self.graphics.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.graphics.setAccessibleName("Timeline of the exposures")
        self.graphics.ci.setContentsMargins(2, 6, 12, 2)
        self.graphics.ci.setSpacing(2)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.graphics)
        self._plots: list[pg.PlotItem] = []
        self._names: list[tuple[pg.TextItem, float]] = []
        self._counts: list[pg.TextItem] = []
        self._solid: list[tuple[pg.BarGraphItem, str]] = []
        self._outline: pg.BarGraphItem | None = None
        self._cursors: list[pg.InfiniteLine] = []
        self._over: Any = None
        self.graphics.scene().sigMouseMoved.connect(self._moved)
        self.graphics.scene().sigMouseClicked.connect(self._clicked)

    # ---- drawing -------------------------------------------------------------------------------
    @property
    def rows(self) -> tuple[float, float]:
        """Top and bottom edge in rows. Row 0 is the first filter; the one above belongs to the names of sessions."""
        m = self.model
        return (-1.5 if len(m.sessions) > 1 else -0.6), len(m.lanes) + bool(m.kinds) - 0.4

    def set_model(self, m: tm.Timeline, keep_view: bool = False) -> None:
        view = self._plots[0].vb.viewRange()[0] if keep_view and self._plots and self.zoomed else None
        chosen = self.chosen.exposure.id if self.chosen else None
        self.model, self.chosen = m, None
        self.graphics.clear()
        self._plots, self._names, self._counts, self._solid, self._cursors = [], [], [], [], []
        main = self._plot(0, last=not m.strips)
        self._lanes(main, m)
        for i, s in enumerate(m.strips):
            self._strip(self._plot(i + 1, last=i == len(m.strips) - 1), s)
        for p in self._plots:
            for b in m.time.breaks:
                x = m.time.x([b.start, b.end])
                band = pg.LinearRegionItem(x, movable=False, brush=pg.mkBrush(theme.SURFACE), pen=pg.mkPen(theme.LINE_STRONG))
                band.setZValue(-5)
                p.addItem(band, ignoreBounds=True)
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.FOCUS, width=1))
            line.hide()
            line.setZValue(-1)
            p.addItem(line, ignoreBounds=True)
            self._cursors.append(line)
            if p is not main:
                p.setXLink(main)
        for b in m.time.breaks if len(m.time.breaks) <= MAX_BREAK_LABELS else ():
            text = pg.TextItem(f"{fmt.duration((b.end - b.start) * 86400)} idle", color=theme.TEXT_DIM, anchor=(0.5, 0.5), angle=90)
            text.setFont(theme.ui_font(11))
            text.setPos(float(np.mean(m.time.x([b.start, b.end]))), sum(self.rows) / 2)
            main.addItem(text, ignoreBounds=True)
        self._outline = pg.BarGraphItem(x0=[0], x1=[0], y0=[0], height=0.76, pen=pg.mkPen(theme.FOCUS, width=2), brush=None)
        self._outline.setZValue(15)
        self._outline.hide()
        main.addItem(self._outline, ignoreBounds=True)
        main.vb.sigXRangeChanged.connect(lambda *_: self._refit())
        self._share_height()
        self.fit()
        if view is not None:
            main.setXRange(*view, padding=0)
        self.choose(next((b for b in m.bars if b.exposure.id == chosen), None) if chosen is not None else None)

    def _plot(self, number: int, last: bool) -> pg.PlotItem:
        axes: dict[str, Any] = {"bottom": UtcAxis(self.model.time)}
        if number == 0:
            axes["left"] = RowAxis(self.model, self.rows)
        box = TimeBox(enableMenu=False)
        p = self.graphics.addPlot(row=number, col=0, viewBox=box, axisItems=axes)
        theme.style_plot(p, "Time (UTC)" if last else "")
        p.showGrid(x=True, y=False, alpha=0.1)
        axes["bottom"].setStyle(showValues=last)
        if not last:
            axes["bottom"].setHeight(4)
        box.setMouseEnabled(x=True, y=False)
        p.getAxis("left").setWidth(LABEL_W)
        w = max(self.model.time.width, 1e-3)
        box.setLimits(xMin=-0.02 * w, xMax=1.02 * w, minXRange=w / 5000)
        self._plots.append(p)
        return p

    def _lanes(self, p: pg.PlotItem, m: tm.Timeline) -> None:
        top, bottom = self.rows
        p.vb.invertY(True)
        p.vb.setDefaultPadding(0)
        p.setYRange(top, bottom, padding=0)
        for excluded, color in ((False, theme.PLOT_NEUTRAL), (True, theme.PLOT_FLAGGED)):
            bars = [b for b in m.bars if bool(b.exposure.excluded) == excluded]
            timed = [b for b in bars if b.duration_d is not None]
            if timed:
                x0, x1 = m.time.x([b.start for b in timed]), m.time.x([b.end for b in timed])
                item = pg.BarGraphItem(x0=x0, x1=x1, y0=np.array([b.lane - 0.3 for b in timed]), height=0.6,
                                       pen=pg.mkPen(color, width=1.4), brush=None if excluded else pg.mkBrush(color))  # fmt: skip
                p.addItem(item)
                if not excluded:
                    self._solid.append((item, color))
            points = [b for b in bars if b.duration_d is None]
            if points:
                x = m.time.x([b.start for b in points])
                p.addItem(pg.ScatterPlotItem(x, [b.lane for b in points], symbol="|", size=16, pen=pg.mkPen(color, width=2)))
        if 0 < len(m.changes) <= MAX_CHANGE_LINES:
            x = np.repeat(m.time.x(m.changes), 2)
            n = len({b.lane for b in m.bars if b.exposure.image_type not in tm.KINDS})
            y = np.tile([-0.5, n - 0.5], len(m.changes))
            p.addItem(pg.PlotCurveItem(x, y, connect="pairs", pen=pg.mkPen(theme.TEXT_FAINT, width=1, style=Qt.PenStyle.DotLine)))
        for name, a, b in m.sessions if len(m.sessions) > 1 else ():
            x0, x1 = m.time.x([a, b])
            p.addItem(pg.PlotCurveItem([x0, x1], [-0.62, -0.62], pen=pg.mkPen(theme.TEXT_DIM, width=2)))
            text = pg.TextItem(html=f"<span>{escape(name)}</span>", color=theme.TEXT_DIM, anchor=(0, 1))
            text.setFont(theme.ui_font(11))
            text.setPos(x0, -0.6)
            p.addItem(text, ignoreBounds=True)
            self._names.append((text, float(x1 - x0)))
        if m.kinds:  # a quiet line between what was taken and what was found
            first = len(m.lanes) - len(m.kinds)
            p.addItem(pg.InfiniteLine(first - 0.5, angle=0, pen=pg.mkPen(theme.LINE_STRONG, width=1)), ignoreBounds=True)
        for x in m.lasting:
            y = self._lasting_y(x)
            pen = pg.mkPen(theme.CATEGORY_COLORS.get(x.candidate.category, theme.TEXT_DIM), width=2)
            p.addItem(pg.PlotCurveItem(m.time.x([x.start, x.end]), [y, y], pen=pen))
        for k in dict.fromkeys(x.category for x in m.markers):
            own = [x for x in m.markers if x.category == k]
            color = theme.CATEGORY_COLORS.get(k, theme.TEXT_DIM)
            xs, y = m.time.x([x.jd for x in own]), row_of(m, own[0].lane)
            p.addItem(pg.ScatterPlotItem(xs, [y] * len(own), symbol=theme.CATEGORY_SYMBOLS.get(k, "o"), size=11, pen=pg.mkPen(color, width=1.8),
                                         brush=pg.mkBrush(theme.PLOT_BG)))  # fmt: skip
            for x, at in zip(own, xs, strict=True):
                if len(x.candidates) > 1:
                    text = pg.TextItem(str(len(x.candidates)), color=theme.TEXT, anchor=(0.5, 1.25))
                    text.setFont(theme.ui_font(11, tabular=True))
                    text.setPos(at, y)
                    p.addItem(text, ignoreBounds=True)
                    self._counts.append(text)

    def _lasting_y(self, x: tm.Lasting) -> float:
        return row_of(self.model, x.lane) + ((x.slot + 0.5) / x.of - 0.5) * 0.7

    def _strip(self, p: pg.PlotItem, s: tm.Strip) -> None:
        theme.style_plot(p, "", s.title)
        p.showGrid(x=True, y=True, alpha=0.1)
        p.getAxis("left").setTickDensity(0.6)
        p.vb.setDefaultPadding(0.12)
        own = [b for b in self.model.bars if b.exposure.id in s.values]
        x = self.model.time.x([(b.start + b.end) / 2 for b in own])
        p.addItem(pg.ScatterPlotItem(x, [s.values[b.exposure.id or -1] for b in own], size=5, pen=None, brush=pg.mkBrush(theme.PLOT_NEUTRAL)))
        p.getAxis("left").setToolTip(s.tip)

    # ---- size ----------------------------------------------------------------------------------
    def _share_height(self) -> None:
        """Rows get what they need, the graphs share the rest. Graphs that do not fit are left out from the bottom."""
        if not self._plots:
            return
        top, bottom = self.rows
        rows, room = bottom - top, self.height() - AXIS_H - 14
        n = len(self.model.strips)
        fits = max(0, min(n, int((room - rows * LANE_MIN) // (STRIP_MIN + 6))))
        lanes = rows * LANE_MAX if fits else room
        lanes = max(rows * LANE_MIN, min(lanes, room - fits * (STRIP_MIN + 6), room * (0.62 if fits else 1)))
        each = max(STRIP_MIN, (room - lanes) / fits - 6) if fits else 0
        lay = self.graphics.ci.layout
        for i, p in enumerate(self._plots):
            on, last = i <= fits, i == fits
            p.setVisible(on)
            axis = p.getAxis("bottom")
            axis.setStyle(showValues=last)
            axis.setHeight(AXIS_H if last else 4)
            p.setLabel("bottom", "Time (UTC)", color=theme.PLOT_TEXT, **{"font-size": "12px"})
            axis.showLabel(last)
            lay.setRowFixedHeight(i, ((lanes if i == 0 else each) + (AXIS_H if last else 4)) if on else 0)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._share_height()
        self._refit()

    def minimumSizeHint(self) -> QSize:
        top, bottom = self.rows
        return QSize(300, math.ceil((bottom - top) * LANE_MIN) + AXIS_H + 20 if self.model.bars else 160)

    def _refit(self) -> None:
        """What depends on how large an hour is on the screen: gaps, counts and the names of sessions."""
        if not self._plots:
            return
        px = self._plots[0].vb.viewPixelSize()[0] or 1.0
        for item, color in self._solid:
            widths = np.asarray(item.opts["x1"]) - np.asarray(item.opts["x0"])
            gap = float(np.median(widths)) / px > GAP_FROM_PX
            wanted = pg.mkPen(theme.PLOT_BG, width=2) if gap else pg.mkPen(color, width=1)
            if item.opts["pen"] != wanted:
                item.setOpts(pen=wanted)
        at = sorted(t.pos().x() for t in self._counts)
        close = min((b - a for a, b in zip(at, at[1:], strict=False) if b > a), default=1e9) / px
        for text in self._counts:
            text.setVisible(close > 9)
        for text, width in self._names:
            text.setVisible(text.boundingRect().width() <= width / px + 40)
        self.zoom_changed.emit(self.zoomed)

    @property
    def zoomed(self) -> bool:
        if not self._plots:
            return False
        (x0, x1), w = self._plots[0].vb.viewRange()[0], max(self.model.time.width, 1e-3)
        return x1 - x0 < 0.98 * w

    def fit(self) -> None:
        w = max(self.model.time.width, 1e-3)
        if self._plots:
            self._plots[0].setXRange(-0.01 * w, 1.01 * w, padding=0)
            self._refit()

    # ---- pointer and keyboard ------------------------------------------------------------------
    def _hit(self, pos: QPointF) -> Item | None:
        m = self.model
        for number, p in enumerate(self._plots):
            if not p.isVisible() or not p.vb.sceneBoundingRect().contains(pos):
                continue
            at = p.vb.mapSceneToView(pos)
            reach = PICK_PX * (p.vb.viewPixelSize()[0] or 0.0)
            row = round(at.y()) if number == 0 else None
            marks = [x for x in m.markers if row_of(m, x.lane) == row]
            if marks:
                d = np.abs(m.time.x([x.jd for x in marks]) - at.x())
                if d.min() <= reach:
                    return marks[int(np.argmin(d))]
            lines = [x for x in m.lasting if row_of(m, x.lane) == row and m.time.x(x.start) - reach <= at.x() <= m.time.x(x.end) + reach]
            if lines:
                return min(lines, key=lambda x: abs(self._lasting_y(x) - at.y()))
            bars = [b for b in m.bars if row is None or b.lane == row]
            if bars and not marks:
                bar, away = self._nearest(at.x(), bars)
                return bar if away <= reach else None
        return None

    def _nearest(self, x: float, bars: Sequence[tm.Bar]) -> tuple[tm.Bar, float]:
        a, b = self.model.time.x([i.start for i in bars]), self.model.time.x([i.end for i in bars])
        d = np.maximum(np.maximum(a - x, x - b), 0)
        n = int(np.argmin(d))
        return bars[n], float(d[n])

    def _pause(self, pos: QPointF) -> str:
        """The pointer rests on a shortened pause: say how long it really was."""
        for p in self._plots:
            if p.vb.sceneBoundingRect().contains(pos) and (b := self.model.time.in_break(p.vb.mapSceneToView(pos).x())):
                return f"Idle for {fmt.duration((b.end - b.start) * 86400)}, drawn shortened"
        return ""

    def describe(self, item: Item | None) -> str:
        if item is None:
            return ""
        if isinstance(item, tm.Marker):
            return tm.describe(item, self.bar_of(item.exposure_id).exposure.name)
        text = tm.describe(item)
        if isinstance(item, tm.Bar):
            i = item.exposure.id or -1
            text += "".join(f"\n{s.title.replace(', ', ' in ')}: {fmt.number(s.values[i], 4)}" for s in self.model.strips if i in s.values)
        return text

    def bar_of(self, exposure_id: int) -> tm.Bar:
        return next(b for b in self.model.bars if b.exposure.id == exposure_id)

    def _moved(self, pos: QPointF) -> None:
        item = self._hit(pos)
        text = self.describe(item) or self._pause(pos)
        if (id(item), text) == self._over:
            return
        self._over = (id(item), text)
        self.setCursor(Qt.CursorShape.PointingHandCursor if item else Qt.CursorShape.ArrowCursor)
        where = self.graphics.viewport().mapToGlobal(self.graphics.mapFromScene(pos))
        QToolTip.showText(where, text, self)

    def _clicked(self, event: Any) -> None:
        self.setFocus()
        if event.button() != Qt.MouseButton.LeftButton:
            return
        item = self._hit(event.scenePos())
        if isinstance(item, tm.Marker):
            bar: tm.Bar | None = self.bar_of(item.exposure_id)
        elif isinstance(item, tm.Lasting):
            bar = self._nearest(self._plots[0].vb.mapSceneToView(event.scenePos()).x(), self.model.bars)[0]
        else:
            bar = item
        self.choose(bar)
        if item is not None and event.double():
            self.opened.emit(item)

    def choose(self, bar: tm.Bar | None) -> None:
        """Outline one exposure and bring it into view."""
        self.chosen = bar
        for line in self._cursors:
            line.setVisible(bar is not None)
        if self._outline is not None:
            self._outline.setVisible(bar is not None)
        if bar is not None and self._outline is not None:
            a, b = (float(v) for v in self.model.time.x([bar.start, bar.end]))
            self._outline.setOpts(x0=[a], x1=[b], y0=[bar.lane - 0.38])
            for line in self._cursors:
                line.setValue((a + b) / 2)
            (x0, x1), _y = self._plots[0].vb.viewRange()
            if a < x0 or b > x1:
                self._plots[0].setXRange((a + b - (x1 - x0)) / 2, (a + b + (x1 - x0)) / 2, padding=0)
        self.picked.emit(bar)

    def index(self) -> int | None:
        return next((n for n, b in enumerate(self.model.bars) if b is self.chosen), None)

    def step(self, by: int) -> None:
        bars, i = self.model.bars, self.index()
        if bars:
            self.choose(bars[0 if i is None else min(max(i + by, 0), len(bars) - 1)])

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = Qt.Key(event.key())
        if by := {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(key):
            self.step(by)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.chosen is not None:
            self.opened.emit(self.chosen)
        elif key == Qt.Key.Key_0:
            self.fit()
        else:
            super().keyPressEvent(event)
