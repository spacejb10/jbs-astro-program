"""The picture of the Deep Sky page with outlines and names on it, and the same drawing for the exported PNG."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPen
from PySide6.QtWidgets import QGraphicsView

from ..catalogues import deepsky as ds
from ..ingest.pictures import Picture
from . import theme
from .viewer_scene import ImageScene, close_up, on_photo

SERIES = {ds.GALAXY: 3, ds.QUASAR: 4, ds.NEBULA: 2, ds.CLUSTER: 0, ds.STAR: 1, ds.OTHER: 6}  # place in Palette.SERIES
KIND_NAMES = {
    ds.GALAXY: "Galaxies", ds.QUASAR: "Quasars", ds.NEBULA: "Nebulae", ds.CLUSTER: "Star clusters", ds.STAR: "Stars",
    ds.OTHER: "Other points of light",
}  # fmt: skip
ORDER = (ds.NEBULA, ds.CLUSTER, ds.GALAXY, ds.QUASAR, ds.STAR, ds.OTHER)  # who gets the room first
MIN_RADIUS = 9.0  # of an outline on the screen
GAP = 4.0
REACH = 12.0  # screen units around a small object that still count as a click on it
MAX_NAMES = 150
MAX_OUTLINES = 600
MAX_STARS = 60  # the brightest in view; zooming in brings more


def color_of(kind: str) -> QColor:
    return on_photo(theme.PLOT_SERIES[SERIES[kind]])


def importance(t: ds.Thing) -> tuple[Any, ...]:
    """Smaller comes first: by kind, then what is really visible, then brightness and size."""
    return ORDER.index(t.kind), t.seen != "seen", t.mag if t.mag is not None else 99.0, -(t.size or 0)


def place_labels(
    spots: Sequence[tuple[float, float, float]], sizes: Sequence[tuple[float, float]], area: tuple[float, float]
) -> list[tuple[float, float] | None]:
    """Top left corner of each label, or None where there is no room for it. Earlier ones go first.

    ``spots`` are (x, y, radius) of the outlines. A label touches no other label, stays inside the area, and keeps off
    the middle of every other object.
    """
    taken = np.empty((0, 4))
    points = np.array([(s[0], s[1]) for s in spots], float).reshape(-1, 2)
    out: list[tuple[float, float] | None] = []
    w, h = area

    def free(x: float, y: float, lw: float, lh: float, own: int) -> bool:
        if x < 0 or y < 0 or x + lw > w or y + lh > h:
            return False
        a, b, c, d = taken.T
        if ((x < a + c) & (a < x + lw) & (y < b + d) & (b < y + lh)).any():
            return False
        sx, sy = points.T
        on = (x - 3 < sx) & (sx < x + lw + 3) & (y - 3 < sy) & (sy < y + lh + 3)
        on[own] = False
        return not on.any()

    for i, ((x, y, r), (lw, lh)) in enumerate(zip(spots, sizes, strict=True)):
        r = min(r, max(w, h))
        ways = [(x + r + GAP, y - lh / 2), (x - r - GAP - lw, y - lh / 2), (x - lw / 2, y - r - GAP - lh), (x - lw / 2, y + r + GAP)]
        d = r * 0.71 + 2
        ways += [(x + d, y - d - lh), (x + d, y + d), (x - d - lw, y - d - lh), (x - d - lw, y + d)]
        if r > 60:  # the outline can be larger than the window: then the name goes inside
            ways.append((x - lw / 2, y - lh / 2))
        spot = next(((a, b) for a, b in ways if 0 <= x <= w and 0 <= y <= h and free(a, b, lw, lh, i)), None)
        if spot is not None:
            taken = np.vstack([taken, (*spot, lw, lh)])
        out.append(spot)
    return out


def radius_px(t: ds.Thing, arcsec_per_px: float) -> float:
    return (t.size or 0.0) * 30 / arcsec_per_px


def paint_names(
    p: QPainter, things: Iterable[ds.Thing], to_screen: Callable[[float, float], tuple[float, float]], zoom: float,
    arcsec_per_px: float, north: float, mirrored: bool, area: tuple[float, float], font_px: int, chosen: ds.Thing | None = None,
) -> list[QRectF]:  # fmt: skip
    """Outlines and names in screen units. Returns the places of the names, for tests."""
    k = font_px / 12
    shown: list[tuple[ds.Thing, float, float, float]] = []
    stars = 0
    for t in sorted(things, key=importance):
        if t.kind in (ds.STAR, ds.OTHER) and t is not chosen and stars >= MAX_STARS:
            continue
        x, y = to_screen(t.x, t.y)
        if -50 <= x <= area[0] + 50 and -50 <= y <= area[1] + 50:
            stars += t.kind in (ds.STAR, ds.OTHER)
            shown.append((t, x, y, max(MIN_RADIUS * k, radius_px(t, arcsec_per_px) * zoom)))
    if chosen is not None and any(t is chosen for t, *_ in shown):
        shown.sort(key=lambda s: s[0] is not chosen)
    shown = shown[:MAX_OUTLINES]
    named = shown[:MAX_NAMES]
    font = theme.ui_font(font_px)
    p.setFont(font)
    m = QFontMetricsF(font)
    sizes = [(m.horizontalAdvance(t.name) + 6 * k, m.height() + 2 * k) for t, *_ in named]
    halo = QColor(theme.VIEW_BG)
    halo.setAlphaF(0.7)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(Qt.BrushStyle.NoBrush)
    for t, x, y, r in shown:
        color = QColor(theme.TEXT if theme.current.dark else "white") if t is chosen else color_of(t.kind)
        for pen in (QPen(halo, 3.6 * k), QPen(color, (2.4 if t is chosen else 1.4) * k)):
            if t.kind == ds.GALAXY and t.seen == "not seen":
                pen.setStyle(Qt.PenStyle.DotLine)
            p.setPen(pen)
            p.save()
            p.translate(x, y)
            ratio = 1.0
            if t.ratio and t.angle is not None and r > MIN_RADIUS * k:
                p.rotate(north + (t.angle if mirrored else -t.angle))  # east is to the left of north
                ratio = max(0.25, t.ratio)
            p.drawEllipse(QPointF(0, 0), r * ratio, r)
            p.restore()
    rects = []
    for (t, *_), spot, (lw, lh) in zip(named, place_labels([(x, y, r) for _, x, y, r in named], sizes, area), sizes, strict=True):
        if spot is None:
            continue
        rect = QRectF(*spot, lw, lh)
        rects.append(rect)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(halo)
        p.drawRoundedRect(rect, 3 * k, 3 * k)
        p.setPen(QColor("white") if t is chosen else color_of(t.kind).lighter(125))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, t.name)
    return rects


class DeepScene(ImageScene):
    clicked = Signal(float, float)  # full pixels

    def __init__(self) -> None:
        super().__init__()
        self.setAccessibleName("Deep sky image")
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.picture: Picture | None = None
        self.things: list[ds.Thing] = []
        self.kinds: set[str] = set()
        self.chosen: ds.Thing | None = None
        self._north = 0.0
        self.label_places: list[QRectF] = []

    def show_things(self, picture: Picture | None, things: Sequence[ds.Thing], kinds: set[str]) -> None:
        self.picture, self.things, self.kinds = picture, list(things), set(kinds)
        self._north = picture.north() if picture is not None and picture.wcs is not None else 0.0
        self.viewport().update()

    def choose(self, t: ds.Thing | None) -> None:
        self.chosen = t
        self.viewport().update()

    def visible_things(self) -> list[ds.Thing]:
        shown = [t for t in self.things if t.kind in self.kinds]
        if self.chosen is not None and not any(t is self.chosen for t in shown):
            shown.append(self.chosen)
        return shown

    def drawForeground(self, painter: QPainter, _rect: Any) -> None:
        if self.picture is None or self.picture.wcs is None:
            return
        zoom = self.scale_now()
        painter.save()
        painter.resetTransform()

        def to_screen(x: float, y: float) -> tuple[float, float]:
            q = self.mapFromScene(self.box.mapViewToScene(QPointF(x, y)))
            return float(q.x()), float(q.y())

        area = (float(self.viewport().width()), float(self.viewport().height()))
        self.label_places = paint_names(painter, self.visible_things(), to_screen, zoom, self.picture.scale, self._north, False, area, 12, self.chosen)
        painter.restore()

    # ---- clicks --------------------------------------------------------------------------------
    def thing_at(self, x: float, y: float) -> ds.Thing | None:
        """What was clicked: a small object under the pointer before a large one around it, also if its label is off."""
        if self.picture is None or self.picture.wcs is None:
            return None
        reach, best = REACH / self.scale_now(), []
        for t in self.things:
            gap = math.hypot(t.x - x, t.y - y)
            r = radius_px(t, self.picture.scale)
            hidden = t.kind not in self.kinds
            if gap <= reach or gap <= r:
                near = gap / reach if gap <= reach else 1 + r / reach  # centre first, then the smallest outline
                best.append((near + (0.25 if hidden and gap > reach / 3 else 0), t.mag if t.mag is not None else 99.0, t))
        return min(best, key=lambda b: b[:2])[2] if best else None

    def click(self, x: float, y: float, double: bool = False) -> None:
        h, w = self.raw_shape or (0, 0)
        if double:
            self.set_zoom(1.0, (x, y)) if self.fitted else self.fit()
        elif -0.5 <= x < w - 0.5 and -0.5 <= y < h - 0.5:
            self.clicked.emit(x, y)


# ---- pieces of the picture -----------------------------------------------------------------------
def image_of(data: np.ndarray) -> QImage:
    """A QImage with its own copy of uint8 gray or RGB pixels."""
    data = np.ascontiguousarray(data)
    h, w = data.shape[:2]
    kind = QImage.Format.Format_Grayscale8 if data.ndim == 2 else QImage.Format.Format_RGB888
    return QImage(data.data, w, h, data.strides[0], kind).copy()


def crop_side(t: ds.Thing, arcsec_per_px: float) -> float:
    """Side of the square to cut out, in pixels: the object with some sky around it."""
    arcsec = max(45.0, (t.size or 0) * 60 * 1.7)
    return max(24.0, arcsec / arcsec_per_px)


def crop(picture: Picture, display: Any, curves: list[Any], t: ds.Thing, size: int) -> QImage:
    """The object cut out of the full picture and enlarged to ``size`` pixels. Parts outside the picture stay dark."""
    side = min(round(crop_side(t, picture.scale)), max(picture.shape))
    return cut_out(picture, display, curves, round(t.x - side / 2), round(t.y - side / 2), side, side, size)


def cut_out(picture: Picture, display: Any, curves: list[Any], x0: int, y0: int, cw: int, ch: int, size: int) -> QImage:
    """A rectangle of the full picture, its longer side made ``size`` pixels. Parts outside the picture stay dark."""
    side = max(cw, ch)
    h, w = picture.shape
    a0, b0, a1, b1 = max(0, x0), max(0, y0), min(w, x0 + cw), min(h, y0 + ch)
    out = QImage(max(1, round(size * cw / side)), max(1, round(size * ch / side)), QImage.Format.Format_RGB32)
    out.fill(QColor(theme.VIEW_BG))
    k = display.scale
    if side > size * k:  # the reduced picture on the screen has enough detail for this, and is much quicker
        h, w = display.data.shape[:2]
        c0, r0 = min(w - 1, round(a0 / k)), min(h - 1, round(b0 / k))
        piece = image_of(display.data[r0 : max(r0 + 1, round(b1 / k)), c0 : max(c0 + 1, round(a1 / k))])
    else:
        piece = image_of(close_up(picture.raw, picture.bayer, curves, (a0, b0, a1, b1), True))
    k = size / side
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    target = QRectF((a0 - x0) * k, (b0 - y0) * k, (a1 - a0) * k, (b1 - b0) * k)
    if target.width() < piece.width():  # shrinking needs averaging, or the noise is all that is left
        piece = piece.scaled(max(1, round(target.width())), max(1, round(target.height())),
                             Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)  # fmt: skip
    p.drawImage(target, piece)
    p.end()
    return out
