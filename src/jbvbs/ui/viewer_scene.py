"""The zoomable image area of the viewer.

Coordinates: the view uses RAW pixels directly. A raw pixel (x, y) is centred on the integer point, so
it covers x-0.5 to x+0.5, and an image is therefore placed with its corner at (-0.5, -0.5). Row 0 is at
the top. Overlay positions are drawn at their stored values with no further offset.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainterPath, QPolygonF, QTransform
from PySide6.QtWidgets import QGraphicsPathItem, QToolTip

from . import names, theme

if TYPE_CHECKING:
    from ..imaging.display import DisplayImage

DETAIL_MAX_PIXELS = 4_000_000  # draw stored pixels one by one once no more than this many are in view
SYMBOL_PX = 17  # size of a mark on the screen
REACH_PX = 14  # how far from a mark a click still counts


@dataclass(slots=True)
class Mark:
    """One candidate sighting to draw."""

    candidate_id: int
    category: str
    uid: str
    title: str
    quality: str
    status: str
    x: float | None
    y: float | None
    shape: dict[str, Any] | None = None


def pixel_at(x: float, y: float, shape: tuple[int, int]) -> tuple[int, int] | None:
    """(column, row) of the raw pixel containing a point, or None outside the image."""
    col, row = math.floor(x + 0.5), math.floor(y + 0.5)
    return (col, row) if 0 <= col < shape[1] and 0 <= row < shape[0] else None


def shape_path(x: float | None, y: float | None, shape: dict[str, Any]) -> QPainterPath:
    """Outline in raw pixels for the geometry stored on a sighting."""
    path = QPainterPath()
    kind = shape.get("type")
    if kind == "line":
        x1, y1, x2, y2 = (float(shape[k]) for k in ("x1", "y1", "x2", "y2"))
        length = math.hypot(x2 - x1, y2 - y1)
        if length > 0:
            # Outline beside the trail, so the trail itself stays visible.
            half = float(shape.get("width") or 0) / 2 + 3
            ux, uy = (x2 - x1) / length * half, (y2 - y1) / length * half
            corners = [(x1 - ux - uy, y1 - uy + ux), (x2 + ux - uy, y2 + uy + ux),
                       (x2 + ux + uy, y2 + uy - ux), (x1 - ux + uy, y1 - uy - ux)]  # fmt: skip
            path.addPolygon(QPolygonF([QPointF(a, b) for a, b in corners]))
            path.closeSubpath()
    elif x is not None and y is not None:
        if kind == "circle":
            r = float(shape.get("r") or 0)
            path.addEllipse(QPointF(x, y), r, r)
        elif kind == "box":
            w, h = float(shape.get("w") or 0), float(shape.get("h") or 0)
            path.addRect(QRectF(x - w / 2, y - h / 2, w, h))
    return path


def _curves(display: DisplayImage) -> list[tuple[np.ndarray, np.ndarray]]:
    """The ADU -> brightness curve of each channel, read off the displayed picture itself.

    Using the same curve keeps the close-up at the same brightness as the overview.
    """
    linear = display.linear[..., None] if display.linear.ndim == 2 else display.linear
    data = display.data[..., None] if display.data.ndim == 2 else display.data
    out = []
    for c in range(linear.shape[-1]):
        values, shown = linear[..., c].ravel(), data[..., c].ravel()
        step = max(1, values.size // 50_000)
        values, shown = values[::step], shown[::step]
        ok = np.isfinite(values)
        adu, first = np.unique(values[ok], return_index=True)
        level = shown[ok][first].astype(np.float32)
        if adu.size == 0:
            adu, level = np.array([0.0]), np.array([0.0], dtype=np.float32)
        ends = np.array([display.black[c], display.white[c]])
        adu, level = np.concatenate([adu, ends]), np.concatenate([level, [0.0, 255.0]])
        order = np.argsort(adu, kind="stable")
        out.append((adu[order], np.maximum.accumulate(level[order])))
    return out


def close_up(
    raw: np.ndarray,
    bayer: str | None,
    curves: list[tuple[np.ndarray, np.ndarray]],
    box: tuple[int, int, int, int],
    color: bool = False,
) -> np.ndarray:
    """uint8 picture of the stored pixels in columns x0..x1 and rows y0..y1, one for one.

    Nothing is interpolated, unless ``color`` asks for the missing colours of a mosaic to be filled in.
    """
    x0, y0, x1, y1 = box

    tables: dict[int, np.ndarray] = {}

    def shade(values: np.ndarray, c: int) -> np.ndarray:
        if raw.dtype == np.uint16:  # only 65536 values are possible: look them up, which is several times faster
            if c not in tables:
                tables[c] = np.interp(np.arange(65536), *curves[c]).astype(np.uint8)
            return tables[c][values if values.dtype == np.uint16 else (values + 0.5).astype(np.uint16)]
        level = np.interp(values.ravel(), *curves[c]).reshape(values.shape)
        return np.nan_to_num(level, nan=0.0).astype(np.uint8)

    if raw.ndim == 3:
        return np.stack([shade(raw[c, y0:y1, x0:x1], c) for c in range(3)], axis=-1)
    crop = raw[y0:y1, x0:x1]
    if not bayer or len(curves) != 3:
        return shade(crop, 0)
    if color:
        from ..imaging.display import fill_colours

        top, left = max(0, y0 - 1), max(0, x0 - 1)  # one more pixel all round, so that the edge has neighbours
        rgb = fill_colours(raw[top : y1 + 1, left : x1 + 1], bayer, top, left)
        rgb = rgb[y0 - top :, x0 - left :][: crop.shape[0], : crop.shape[1]]
        return np.stack([shade(rgb[..., c], c) for c in range(3)], axis=-1)
    out = np.empty(crop.shape, dtype=np.uint8)
    for i, colour in enumerate(bayer):  # each pixel with the curve of its own colour filter
        cell = (slice((i // 2 - y0) % 2, None, 2), slice((i % 2 - x0) % 2, None, 2))
        out[cell] = shade(crop[cell], "RGB".index(colour))
    return out


def extent(m: Mark) -> float:
    """The longer side of the outline of a mark in raw pixels; 0 without one."""
    if not m.shape:
        return 0.0
    r = shape_path(m.x, m.y, m.shape).boundingRect()
    return max(r.width(), r.height())


def marks_at(marks: Sequence[Mark], x: float, y: float, reach: float) -> list[Mark]:
    """The marks under a point of the picture, nearest first. ``reach`` is in raw pixels."""
    found = []
    for m in marks:
        distances = []
        if m.x is not None and m.y is not None:
            distances.append(math.hypot(m.x - x, m.y - y))
        limit = reach
        if m.shape and m.shape.get("type") == "line":
            x1, y1, x2, y2 = (float(m.shape[k]) for k in ("x1", "y1", "x2", "y2"))
            along = (x2 - x1) ** 2 + (y2 - y1) ** 2
            t = min(1.0, max(0.0, ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / along)) if along else 0.0
            distances.append(math.hypot(x1 + t * (x2 - x1) - x, y1 + t * (y2 - y1) - y))
            limit += float(m.shape.get("width") or 0) / 2
        elif m.shape:
            limit = max(limit, extent(m) / 2)
        if distances and min(distances) <= limit:
            found.append((min(distances), m))
    return [m for _, m in sorted(found, key=lambda f: f[0])]


def on_photo(color: str) -> QColor:
    """A data colour as it is drawn on a photograph, which is dark in every theme."""
    c = QColor(color)
    return c if theme.current.dark else c.lighter(150)


def _corners() -> QPainterPath:
    """Four corners around the selected mark. They leave the thing itself free."""
    path, a, b = QPainterPath(), 0.5, 0.24
    for sx in (-1, 1):
        for sy in (-1, 1):
            path.moveTo(sx * a, sy * b)
            path.lineTo(sx * a, sy * a)
            path.lineTo(sx * b, sy * a)
    return path


def _cross() -> QPainterPath:
    """A cross hair with a free middle."""
    path = QPainterPath()
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        path.moveTo(dx * 0.5, dy * 0.5)
        path.lineTo(dx * 0.2, dy * 0.2)
    return path


CORNERS, CROSS = _corners(), _cross()


class MarkLayer:
    """The marks of one category: an outline where it is large enough to see, a symbol where it is not.

    Everything is drawn twice, first wider and dark, so that it stands out on bright nebulae too.
    """

    def __init__(self, box: pg.ViewBox, category: str, marks: Sequence[Mark]):
        self.marks = [m for m in marks if m.shape or (m.x is not None and m.y is not None)]
        self._extent = np.array([extent(m) for m in self.marks])
        self._large: np.ndarray | None = None
        placed = [m for m in self.marks if m.x is not None and m.y is not None]
        self._placed = np.array([m.x is not None and m.y is not None for m in self.marks], dtype=bool)
        color = on_photo(theme.CATEGORY_COLORS.get(category, theme.PLOT_NEUTRAL))
        halo = QColor(theme.VIEW_BG)
        halo.setAlphaF(0.65)
        self.outlines: list[QGraphicsPathItem] = []
        self.symbols: list[pg.ScatterPlotItem] = []
        for pen in (pg.mkPen(halo, width=4), pg.mkPen(color, width=1.8)):
            pen.setCosmetic(True)
            outline = QGraphicsPathItem()
            outline.setPen(pen)
            self.outlines.append(outline)
            self.symbols.append(pg.ScatterPlotItem(
                x=[m.x for m in placed], y=[m.y for m in placed], symbol=theme.CATEGORY_SYMBOLS.get(category, "o"),
                size=SYMBOL_PX, pxMode=True, pen=pen, brush=None,
            ))  # fmt: skip
        for z, item in enumerate((self.outlines[0], self.symbols[0], self.outlines[1], self.symbols[1])):
            item.setZValue(10 + z / 10)
            box.addItem(item, ignoreBounds=True)

    @property
    def items(self) -> list[Any]:
        return [*self.outlines, *self.symbols]

    def set_scale(self, scale: float) -> None:
        """``scale`` is in screen units per raw pixel."""
        large = self._extent * scale > SYMBOL_PX
        if self._large is not None and np.array_equal(large, self._large):
            return
        self._large = large
        path = QPainterPath()
        for m, on in zip(self.marks, large, strict=True):
            if on and m.shape:
                path.addPath(shape_path(m.x, m.y, m.shape))
        for outline in self.outlines:
            outline.setPath(path)
        for symbols in self.symbols:
            symbols.setPointsVisible(~large[self._placed])

    def set_visible(self, on: bool) -> None:
        for item in self.items:
            item.setVisible(on)


class ImageScene(pg.GraphicsView):
    hovered = Signal(object)  # (x, y) in raw pixels, or None
    picked = Signal(object)  # the Mark that was clicked
    detail_changed = Signal(bool)  # stored pixels are being shown one for one
    zoomed = Signal(float)  # screen pixels per raw pixel

    def __init__(self) -> None:
        super().__init__(background=theme.VIEW_BG)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Exposure image")
        self.setMinimumSize(260, 160)
        self.box = pg.ViewBox(lockAspect=True, invertY=True, enableMenu=False)
        self.setCentralItem(self.box)
        self.overview = pg.ImageItem(axisOrder="row-major")
        self.detail = pg.ImageItem(axisOrder="row-major")
        self.detail.setZValue(1)
        self.detail.hide()
        self.box.addItem(self.overview)
        self.box.addItem(self.detail)
        focus = on_photo(theme.FOCUS)
        halo = QColor(theme.VIEW_BG)
        halo.setAlphaF(0.65)
        self._cross_halo = pg.ScatterPlotItem(pxMode=True, size=44, symbol=CROSS, brush=None, pen=pg.mkPen(halo, width=5))
        self._cross = pg.ScatterPlotItem(pxMode=True, size=44, symbol=CROSS, brush=None, pen=pg.mkPen(focus, width=2))
        self._frame = pg.ScatterPlotItem(pxMode=True, size=34, symbol=CORNERS, brush=None, pen=pg.mkPen(focus, width=2.4))
        self._frame_outline = QGraphicsPathItem()
        pen = pg.mkPen(focus, width=2.2)
        pen.setCosmetic(True)
        self._frame_outline.setPen(pen)
        for item in (self._cross_halo, self._cross, self._frame, self._frame_outline):
            item.setZValue(20)
            self.box.addItem(item, ignoreBounds=True)
        self.selected: Mark | None = None
        self.layers: dict[str, MarkLayer] = {}
        self._hidden: set[str] = set()
        self._marks_on = True
        self._last_hits: list[Mark] = []
        self._over: Mark | None = None
        self._raw: np.ndarray | None = None
        self._bayer: str | None = None
        self._display: DisplayImage | None = None
        self.raw_shape: tuple[int, int] | None = None  # of the picture on the screen, also while the next one loads
        self._curves: list[tuple[np.ndarray, np.ndarray]] = []
        self._detail_box: tuple[int, int, int, int] | None = None
        self._color = False
        self._placement: QTransform | None = None  # moves the picture under the view, see place()
        self.fitted = True  # follow the size of the window until the user zooms or moves
        self._kept = (0.0, 0.0, 1.0)  # centre and scale, to keep them when the window changes its size
        self._size = (0.0, 0.0)
        self._pending = QTimer(self, singleShot=True, interval=60)
        self._pending.timeout.connect(self._update_detail)
        self.box.sigRangeChanged.connect(lambda *_: self._range_changed())
        self.box.sigRangeChangedManually.connect(lambda *_: self._moved_by_user())
        self.box.sigResized.connect(lambda *_: self._resized())
        self.scene().sigMouseMoved.connect(self._mouse_moved)
        self.scene().sigMouseClicked.connect(self._mouse_clicked)

    # ---- image ---------------------------------------------------------------------------------
    def clear_image(self) -> None:
        """Drop every reference to the pixels so the memory is free before the next file is read."""
        self.hold_image()
        self.raw_shape = None
        self.overview.clear()
        self.detail.clear()
        self.detail.hide()

    def hold_image(self) -> None:
        """The next exposure is being read: free the large arrays and keep only the small picture on the screen."""
        self._raw = self._display = None
        self._curves = []

    def blank(self) -> None:
        """Nothing in place of the picture, while zoom and position stay for the next one."""
        self.hold_image()
        self.overview.clear()
        self.detail.clear()
        self.detail.hide()

    @property
    def has_stored_pixels(self) -> bool:
        return self._raw is not None

    def place(self, to: QTransform | None) -> None:
        """Draw the following pictures shifted and turned, from their own raw pixels to those of another exposure."""
        self._placement = to

    def _lay(self, item: pg.ImageItem, rect: QRectF) -> None:
        item.setRect(rect)
        if self._placement is not None:
            item.setTransform(item.transform() * self._placement)

    def set_picture(self, data: np.ndarray, scale: float, offset: float, raw_shape: tuple[int, int]) -> None:
        """A finished reduced picture without the stored pixels behind it, as quickly as possible."""
        self.hold_image()
        self.detail.hide()
        h, w = raw_shape
        new = self.raw_shape != raw_shape
        if new:
            self.raw_shape = raw_shape
            self.box.setLimits(xMin=-w, xMax=2 * w, yMin=-h, yMax=2 * h, minXRange=4, minYRange=4)
        self.overview.setImage(data, autoLevels=False, levels=None)  # finished 8-bit values: no time is spent on scaling them
        edge = offset - scale / 2
        self._lay(self.overview, QRectF(edge, edge, data.shape[1] * scale, data.shape[0] * scale))
        self.set_dimmed(False)
        if new:
            self.fit()

    def set_dimmed(self, on: bool) -> None:
        for item in (self.overview, self.detail):
            item.setOpacity(0.35 if on else 1.0)

    def set_image(self, raw: np.ndarray, bayer: str | None, display: DisplayImage, keep_view: bool) -> None:
        self._raw, self._bayer = raw, bayer
        h, w = self.raw_shape = display.raw_shape
        self.box.setLimits(xMin=-w, xMax=2 * w, yMin=-h, yMax=2 * h, minXRange=4, minYRange=4)
        self.set_display(display)
        self.set_dimmed(False)
        if self.fitted or not keep_view:
            self.fit()

    def set_display(self, display: DisplayImage) -> None:
        self._display = display
        h, w = display.data.shape[:2]
        edge = display.offset - display.scale / 2  # outer edge of the first display pixel: exactly -0.5
        self.overview.setImage(display.data, autoLevels=False, levels=(0, 255))
        self._lay(self.overview, QRectF(edge, edge, w * display.scale, h * display.scale))
        self._curves = _curves(display)
        self._detail_box = None
        self._update_detail()

    def set_color(self, on: bool) -> None:
        """Close-ups in colour, or as the stored pixels."""
        self._color = on
        self._detail_box = None
        self._update_detail()

    def _update_detail(self) -> None:
        raw, shape = self._raw, self.raw_shape
        if raw is None or shape is None or self._display is None:
            return
        show = False
        if self._display.scale != 1:
            view = self.box.viewRect()
            if self._placement is not None:
                view = self._placement.inverted()[0].mapRect(view)
            vx0, vx1, vy0, vy1 = view.left(), view.right(), view.top(), view.bottom()
            x0, x1 = max(0, math.floor(vx0)), min(shape[1], math.ceil(vx1) + 1)
            y0, y1 = max(0, math.floor(vy0)), min(shape[0], math.ceil(vy1) + 1)
            # Below that zoom the reduced picture already has a pixel of its own for every pixel of the screen.
            fine = self.zoom() * self._display.scale > 1
            show = fine and x1 > x0 and y1 > y0 and (x1 - x0) * (y1 - y0) <= DETAIL_MAX_PIXELS
        if show and (x0, y0, x1, y1) != self._detail_box:
            self._detail_box = (x0, y0, x1, y1)
            self.detail.setImage(
                close_up(raw, self._bayer, self._curves, self._detail_box, self._color), autoLevels=False, levels=(0, 255)
            )
            self._lay(self.detail, QRectF(x0 - 0.5, y0 - 0.5, x1 - x0, y1 - y0))
        if show != self.detail.isVisible():
            self.detail.setVisible(show)
            self.detail_changed.emit(show)

    # ---- view ----------------------------------------------------------------------------------
    def _ratio(self) -> float:
        return self.devicePixelRatioF() or 1.0

    def scale_now(self) -> float:
        """Screen units (which Windows may enlarge) per raw pixel."""
        return self.box.width() / max(1e-9, self.box.viewRect().width())

    def zoom(self) -> float:
        """True screen pixels per raw pixel: 1.0 is one for one, whatever the scaling of the display."""
        return self.scale_now() * self._ratio()

    def _view(self, x: float, y: float, scale: float) -> None:
        w, h = self.box.width() / scale, self.box.height() / scale
        self.box.setRange(QRectF(x - w / 2, y - h / 2, w, h), padding=0)

    def fit(self) -> None:
        self.fitted = True
        if self.raw_shape and self.box.width() > 0:
            h, w = self.raw_shape
            scale = min(max(1.0, self.box.width() - 4) / w, max(1.0, self.box.height() - 4) / h)
            self._view(w / 2 - 0.5, h / 2 - 0.5, scale)

    def set_zoom(self, zoom: float, at: tuple[float, float] | None = None) -> None:
        """Show ``zoom`` true screen pixels per raw pixel, around a point or the current centre."""
        c = self.box.viewRect().center()
        x, y = at or (c.x(), c.y())
        self.fitted = False
        self._view(x, y, zoom / self._ratio())

    def zoom_by(self, factor: float) -> None:
        self.set_zoom(self.zoom() * factor)

    def look_at(self, x: float, y: float, span: float = 160) -> None:
        self.fitted = False
        self._view(x, y, max(1.0, min(self.box.width(), self.box.height())) / span)

    def move_by(self, dx: float, dy: float) -> None:
        self.fitted = False
        c = self.box.viewRect().center()
        self._view(c.x() + dx, c.y() + dy, self.scale_now())

    def _moved_by_user(self) -> None:
        self.fitted = False

    def _range_changed(self) -> None:
        if (self.box.width(), self.box.height()) == self._size:  # otherwise the resize below puts it right first
            c = self.box.viewRect().center()
            self._kept = (c.x(), c.y(), self.scale_now())
        self._pending.start()
        self._rescale_marks()
        self.zoomed.emit(self.zoom())

    def _resized(self) -> None:
        """A picture that filled the window still does; otherwise centre and enlargement stay."""
        self._size = (self.box.width(), self.box.height())
        if self.fitted:
            self.fit()
        elif self._size[0] > 0:
            self._view(*self._kept)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        directions = {Qt.Key.Key_Left: (-0.1, 0), Qt.Key.Key_Right: (0.1, 0), Qt.Key.Key_Up: (0, -0.1), Qt.Key.Key_Down: (0, 0.1)}
        d = directions.get(Qt.Key(event.key()))
        if d is None:
            super().keyPressEvent(event)
            return
        r = self.box.viewRect()
        self.move_by(d[0] * r.width(), d[1] * r.height())
        event.accept()

    # ---- pointer -------------------------------------------------------------------------------
    def _mouse_moved(self, scene_pos: QPointF) -> None:
        p = self.box.mapSceneToView(scene_pos)
        self.hovered.emit((p.x(), p.y()))
        hits = self.marks_under(p.x(), p.y())
        over = hits[0] if hits else None
        if over is not self._over:
            self._over = over
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor)
            QToolTip.showText(self.viewport().mapToGlobal(self.mapFromScene(scene_pos)), tip_of(hits), self)

    def leaveEvent(self, event: Any) -> None:
        self._over = None
        self.hovered.emit(None)
        super().leaveEvent(event)

    def marks_under(self, x: float, y: float) -> list[Mark]:
        return marks_at(self.visible_marks(), x, y, REACH_PX / self.scale_now())

    def _mouse_clicked(self, event: Any) -> None:
        self.setFocus()
        if event.button() == Qt.MouseButton.LeftButton:
            p = self.box.mapSceneToView(event.scenePos())
            self.click(p.x(), p.y(), event.double())

    def click(self, x: float, y: float, double: bool = False) -> None:
        """Pick the nearest mark, or the next one when the same place is clicked again. Elsewhere a double click zooms."""
        hits = self.marks_under(x, y)
        if hits:
            i = 0
            if self.selected in hits and {id(m) for m in hits} == {id(m) for m in self._last_hits}:
                hits = self._last_hits  # in the order of the first click, or two marks would take turns
                i = (hits.index(self.selected) + 1) % len(hits)
            self._last_hits = hits
            self.picked.emit(hits[i])
        elif double:
            if self.fitted:
                self.set_zoom(1.0, (x, y))
            else:
                self.fit()

    # ---- marks ---------------------------------------------------------------------------------
    def set_marks(self, marks: Sequence[Mark], hidden: set[str]) -> None:
        for layer in self.layers.values():
            for item in layer.items:
                self.box.removeItem(item)
        self._hidden = set(hidden)
        self._last_hits, self._over = [], None
        self.layers = {k: MarkLayer(self.box, k, [m for m in marks if m.category == k])
                       for k in dict.fromkeys(m.category for m in marks)}  # fmt: skip
        self._rescale_marks()
        self._show_layers()

    def visible_marks(self) -> list[Mark]:
        return [m for k, layer in self.layers.items() if self._marks_on and k not in self._hidden for m in layer.marks]

    def show_category(self, category: str, on: bool) -> None:
        (self._hidden.discard if on else self._hidden.add)(category)
        self._show_layers()

    def show_marks(self, on: bool) -> None:
        self._marks_on = on
        self._show_layers()

    def _show_layers(self) -> None:
        for k, layer in self.layers.items():
            layer.set_visible(self._marks_on and k not in self._hidden)

    def select(self, mark: Mark | None) -> None:
        """Frame one mark. It is drawn even when marks of its kind are hidden."""
        self.selected = mark
        placed = mark is not None and mark.x is not None and mark.y is not None
        self._frame.setData([mark.x] if placed else [], [mark.y] if placed else [])
        self._frame_outline.setPath(shape_path(mark.x, mark.y, mark.shape) if mark and mark.shape else QPainterPath())
        self._rescale_marks()

    def set_cross(self, at: tuple[float, float] | None, dim: bool = False) -> None:
        """A cross hair at a position. Dim: this is where something was in another exposure."""
        for item in (self._cross_halo, self._cross):
            item.setData([at[0]] if at else [], [at[1]] if at else [])
        self._cross.setOpacity(0.85 if dim else 1.0)

    def _rescale_marks(self) -> None:
        scale = self.scale_now()
        for layer in self.layers.values():
            layer.set_scale(scale)
        if self.selected is not None:
            size = extent(self.selected) * scale
            self._frame_outline.setVisible(size > SYMBOL_PX)
            self._frame.setVisible((self.selected.shape or {}).get("type") != "line")
            self._frame.setSize(max(34.0, min(size + 16, 4000.0)))


def tip_of(hits: Sequence[Mark]) -> str:
    """What is said beside the pointer about the marks below it, nearest first."""
    if not hits:
        return ""
    first = hits[0]
    text = f"{first.title}\n{first.uid}, {names.kind_name(first.category).lower()}, unverified"
    more = len({m.candidate_id for m in hits} - {first.candidate_id})
    return text + (f"\n{more} more here: click again for the next" if more else "")
