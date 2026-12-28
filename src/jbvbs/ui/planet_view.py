"""The big picture of a planet, and the strip that shows its moons to scale. Everything in them stands where it is calculated to be.

Places are in radii of the planet, x towards the west of the sky and y towards the planet's north pole.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFontMetricsF,
    QImage,
    QPainter,
    QPen,
    QRadialGradient,
    QResizeEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..planetary import maps
from . import globe, theme
from .palettes import PLANETS

BINOCULARS, UPSIDE_DOWN, MIRRORED = "binoculars", "upside down", "mirrored"
VIEWS = [(BINOCULARS, "As in binoculars"), (UPSIDE_DOWN, "Upside down (most telescopes)"), (MIRRORED, "Mirrored (telescope with a diagonal)")]
CAPTION = "Real map, turned to the calculated position. Not a live photo."
SETTLES = 160  # milliseconds without a change after which the globe is drawn in full detail


def ink(name: str) -> QColor:
    return QColor(PLANETS.get(name.upper(), PLANETS["MOON"]))


@dataclass(frozen=True, slots=True)
class Dot:
    """A moon in a drawing."""

    name: str
    x: float
    y: float
    radius: float  # its true size, in radii of the planet
    in_front: bool
    light: float = 1.0
    why: str = ""  # why it cannot be seen


# ---- names that never overlap ------------------------------------------------------------------
@dataclass(slots=True)
class Label:
    text: str
    at: QPointF
    gap: float  # how far from the middle of the thing the text starts
    color: QColor
    avoid: QRectF | None = None  # the planet, for things that stand beside it


def touches(r: QRectF, disc: QRectF) -> bool:
    """Whether a name runs over a round thing that fills ``disc``."""
    c = disc.center()
    x, y = min(max(c.x(), r.left()), r.right()) - c.x(), min(max(c.y(), r.top()), r.bottom()) - c.y()
    return math.hypot(2 * x / disc.width(), 2 * y / disc.height()) < 1.02


def _spots(at: QPointF, gap: float, w: float, h: float) -> list[QRectF]:
    """Places for a name, the best first: beside the thing, under it, over it, then further away."""
    x, y = at.x(), at.y()
    out = [QRectF(x + gap, y - h / 2, w, h), QRectF(x - gap - w, y - h / 2, w, h), QRectF(x - w / 2, y + gap, w, h), QRectF(x - w / 2, y - gap - h, w, h)]
    for i in range(7):
        d = gap + i * (h + 1)
        for top in (y + d, y - d - h):
            out += [QRectF(x - w / 2, top, w, h), QRectF(x + 4, top, w, h), QRectF(x - 4 - w, top, w, h)]
    for i in range(1, 8):  # crowded: well to the side, with a line back to the thing
        for top in (y + gap, y - gap - h, y - h / 2):
            out += [QRectF(x + 40 * i, top, w, h), QRectF(x - 40 * i - w, top, w, h)]
    return out


def place_labels(labels: Sequence[Label], blocked: Sequence[QRectF], area: QRectF, m: QFontMetricsF, before: dict[str, int]) -> list[tuple[Label, QRectF]]:
    """A place for each name inside the area, clear of the others and of what is blocked. A name without a free place is left out.

    ``before`` remembers on which side a name stood, so that names do not jump about while time runs.
    """
    taken = [QRectF(b) for b in blocked]
    out = []
    for label in labels:
        w, h = m.horizontalAdvance(label.text) + 6, m.height()
        options = list(enumerate(_spots(label.at, label.gap, w, h)))
        last = before.get(label.text)
        if last is not None and last < len(options):
            options.insert(0, options[last])
        for i, r in options:
            r = QRectF(r)
            if i > 1:  # above and below there is room to slide sideways at the edge of the drawing
                r.moveLeft(min(max(r.left(), area.left()), area.right() - w))
            if area.contains(r) and not any(r.intersects(t) for t in taken) and not (label.avoid and touches(r, label.avoid)):
                before[label.text] = i
                taken.append(r)
                out.append((label, r))
                break
        else:
            before.pop(label.text, None)
    return out


def draw_labels(p: QPainter, placed: Sequence[tuple[Label, QRectF]]) -> None:
    halo = QColor(PLANETS["SKY"])
    for label, r in placed:
        near = QPointF(min(max(label.at.x(), r.left()), r.right()), min(max(label.at.y(), r.top()), r.bottom()))
        dx, dy = near.x() - label.at.x(), near.y() - label.at.y()
        far = math.hypot(dx, dy)
        if far > label.gap + 6:  # not right beside it, so a thin line shows what it belongs to
            line = QColor(label.color)
            line.setAlpha(120)
            p.setPen(QPen(line, 1))
            k = (label.gap - 2) / far
            p.drawLine(QPointF(label.at.x() + dx * k, label.at.y() + dy * k), near)
    for label, r in placed:  # on a soft dark plate, to be read on the bright globe as well
        halo.setAlpha(165)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(halo)
        p.drawRoundedRect(r, 4, 4)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(label.color)
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, label.text)


def draw_moon(p: QPainter, at: QPointF, r: float, name: str, light: float) -> None:
    """A small ball. In the shadow it goes dark, and only a dotted ring says where it is."""
    if light < 0.5:
        ring = QColor(PLANETS["FAINT"])
        ring.setAlphaF(0.9 * (1 - 2 * light))
        p.setPen(QPen(ring, 1, Qt.PenStyle.DotLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(at, max(r, 3.0) + 0.5, max(r, 3.0) + 0.5)
    if light <= 0:
        return
    base = ink(name)
    base.setAlphaF(light**0.45)  # the eye still sees a moon that has lost most of its light
    rim = base.darker(145)
    g = QRadialGradient(at, r)
    g.setColorAt(0, base)
    g.setColorAt(0.45, base)
    g.setColorAt(1, rim if r > 4 else base)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(g)
    p.drawEllipse(at, r, r)
    p.setBrush(Qt.BrushStyle.NoBrush)


# ---- widgets -------------------------------------------------------------------------------------
class SkyView(QWidget):
    """A piece of dark sky with a globe in it. The globe is drawn roughly while things move, and finely once they rest."""

    def __init__(self, name: str, least: tuple[int, int]):
        super().__init__()
        self.setAccessibleName(name)
        self.setMinimumSize(*least)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.sx = self.sy = 1
        self.scene: globe.Scene | None = None
        self.dots: Sequence[Dot] = ()
        self.names: list[tuple[Label, QRectF]] = []  # as drawn last
        self._sides: dict[str, int] = {}
        self._image: QImage | None = None
        self._made: tuple[object, ...] = ()
        self._changed, self._moving = 0.0, False
        self._rest = QTimer(self, interval=SETTLES, singleShot=True)
        self._rest.timeout.connect(self.update)

    def turn(self, view: str, south: bool) -> None:
        """From the southern half of the Earth everything stands on its head."""
        self.sx, self.sy = {BINOCULARS: (1, 1), UPSIDE_DOWN: (-1, -1), MIRRORED: (-1, 1)}[view]
        if south:
            self.sx, self.sy = -self.sx, -self.sy
        self._sides.clear()
        self.update()

    def show_scene(self, scene: globe.Scene, dots: Sequence[Dot] = ()) -> None:
        if self.scene is not None and scene.body != self.scene.body:
            self._sides.clear()
        if scene != self.scene or tuple(dots) != tuple(self.dots):
            now = time.monotonic()
            self._moving = now - self._changed < SETTLES / 1000  # one change alone is drawn finely at once
            self._changed = now
            self.scene, self.dots = scene, tuple(dots)
            self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._sides.clear()
        super().resizeEvent(event)

    # where the planet is: for the pictures and for the tests
    def middle(self) -> QPointF:
        return QPointF(self.width() / 2, self.height() / 2)

    def radius(self) -> float:
        raise NotImplementedError

    def at(self, x: float, y: float) -> QPointF:
        c, r = self.middle(), self.radius()
        return QPointF(c.x() + self.sx * x * r, c.y() - self.sy * y * r)

    def draw_globe(self, p: QPainter) -> None:
        if self.scene is None:
            return
        quick = self._moving and time.monotonic() - self._changed < SETTLES / 1000
        r, dots = self.radius(), self.devicePixelRatioF()
        pixels = max(4, round(min(r * dots, 330.0 if self.scene.body == "saturn" else 460.0) * (0.75 if quick and r * dots > 130 else 1)))
        key = (self.scene, pixels, self.sx, self.sy, quick)
        if key != self._made:
            a = globe.render(self.scene, pixels, (self.sx, self.sy), quick)
            self._image = QImage(a.tobytes(), a.shape[1], a.shape[0], a.shape[1] * 4, QImage.Format.Format_RGBA8888_Premultiplied).copy()
            self._made = key
        assert self._image is not None
        wide, tall = self._image.width() / 2 * r / pixels, self._image.height() / 2 * r / pixels
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        c = self.middle()
        p.drawImage(QRectF(c.x() - wide, c.y() - tall, 2 * wide, 2 * tall), self._image)
        if quick:
            self._rest.start()

    def paintEvent(self, _event: object) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(PLANETS["SKY"]))
        p.setFont(theme.ui_font(12))
        self.draw(p)

    def draw(self, p: QPainter) -> None:
        raise NotImplementedError

    def draw_dots(self, p: QPainter, dots: Sequence[Dot], front: bool, least: float) -> None:
        for d in dots:
            if d.in_front == front:
                at, r = self.at(d.x, d.y), max(d.radius * self.radius(), least)
                if QRectF(self.rect()).adjusted(-r, -r, r, r).contains(at):
                    draw_moon(p, at, r, d.name, d.light)

    def corner(self, p: QPainter, text: str, where: Qt.AlignmentFlag, color: str = "FAINT", width: float = 0) -> QRectF:
        area = QRectF(self.rect()).adjusted(12, 8, -12, -8)
        flags = int(where) | (int(Qt.TextFlag.TextWordWrap) if width else 0)
        if width:
            area.setWidth(width)
        p.setPen(QColor(PLANETS[color]))
        box = p.boundingRect(area, flags, text)
        p.drawText(area, flags, text)
        return box.adjusted(-4, -2, 4, 2)

    def compass(self) -> str:
        return f"{'North' if self.sy > 0 else 'South'} up, {'west' if self.sx > 0 else 'east'} right"


TOP, BOTTOM = Qt.AlignmentFlag.AlignTop, Qt.AlignmentFlag.AlignBottom
LEFT, RIGHT = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight


class GlobeView(SkyView):
    """One large planet in the middle, with whatever passes close to it."""

    def __init__(self, name: str = "The planet as it is now"):
        super().__init__(name, (260, 180))
        self.reach = 1.0  # radii of the equator that must fit in to the side: more for a planet with rings
        self.caption = CAPTION
        self.marks: Sequence[tuple[str, float, float, QColor]] = ()  # names for places on the globe

    def radius(self) -> float:
        # room for the two lines of small text only where the window is narrow
        return max(20.0, min((self.width() / 2 - 14) / self.reach, self.height() / 2 - 16))

    def draw(self, p: QPainter) -> None:
        self.draw_dots(p, self.dots, False, 2.5)
        self.draw_globe(p)
        self.draw_dots(p, self.dots, True, 2.5)
        blocked = [self.corner(p, self.compass(), TOP | RIGHT), QRectF(0, 0, 52, 48)]
        r = self.radius()
        aside = max(self.width() / 2 - r - 24, 90)  # in a narrow window it takes two or three lines
        blocked.append(self.corner(p, self.caption, BOTTOM | LEFT, width=aside))
        high = r * globe.outline(maps.BODIES[self.scene.body].flat, self.scene.tilt) if self.scene else r
        disc = QRectF(self.middle().x() - r, self.middle().y() - high, 2 * r, 2 * high)
        labels = []
        for d in self.dots:
            at = self.at(d.x, d.y)
            if self.rect().contains(at.toPoint()) and not (d.why and not d.why.startswith("in ")):
                size = max(d.radius * r, 3.0)
                blocked.append(QRectF(at.x() - size, at.y() - size, 2 * size, 2 * size))
                far = disc if math.hypot(d.x, d.y) > 1 else None
                color = QColor(PLANETS["FAINT"]) if d.why else ink(d.name)
                labels.append(Label(f"{d.name}: {d.why}" if d.why else d.name, at, size + 4, color, far))
        for text, x, y, color in self.marks:
            at = self.at(x, y)
            blocked.append(QRectF(at.x() - 5, at.y() - 5, 10, 10))
            labels.append(Label(text, at, max(0.03 * r, 5) + 5, color))
        self.names = place_labels(labels, blocked, QRectF(self.rect()).adjusted(6, 4, -6, -4), QFontMetricsF(p.font()), self._sides)
        draw_labels(p, self.names)


class Night(QWidget):
    """The dark behind the picture and the strip, so that no line shows between them on any screen."""

    def paintEvent(self, _event: object) -> None:
        QPainter(self).fillRect(self.rect(), QColor(PLANETS["SKY"]))


class MoonStrip(SkyView):
    """The planet among its moons, over the whole width: distances and the planet to scale."""

    def __init__(self, planet: str, reach: float):
        super().__init__(f"The moons of {planet}, to scale", (260, 112))
        self.planet, self.reach = planet, reach  # radii of the planet to each side
        self.setToolTip(f"{planet}, its moons and the distances between them are to scale. The moons themselves would be too small to see, so their dots are larger.")

    def radius(self) -> float:
        return (self.width() / 2 - 16) / self.reach

    def middle(self) -> QPointF:
        return QPointF(self.width() / 2, self.height() / 2 + 6)

    def draw(self, p: QPainter) -> None:
        shown = [d for d in self.dots if not d.why or d.light < 0.5]  # an enlarged dot would peep out from behind the planet
        self.draw_dots(p, shown, False, 3.4)
        self.draw_globe(p)
        self.draw_dots(p, shown, True, 3.4)
        r, c = self.radius(), self.middle()
        blocked = [self.corner(p, "Moons, to scale", TOP | LEFT, "INK"), QRectF(c.x() - r - 2, c.y() - r - 2, 2 * r + 4, 2 * r + 4)]
        labels, far = [], []
        for d in self.dots:
            at = self.at(d.x, d.y)
            if abs(d.x) > self.reach:
                far.append(d)
                continue
            hidden = d.why and d.light >= 0.5
            if not hidden:
                blocked.append(QRectF(at.x() - 4.5, at.y() - 4.5, 9, 9))
            color = QColor(PLANETS["FAINT"]) if d.why else ink(d.name)
            labels.append(Label(f"{d.name}: {d.why}" if d.why else d.name, at, max(r, 4) + 5 if hidden else 8.5, color))
        if far:
            text = ", ".join(f"{d.name} {'left' if self.sx * d.x < 0 else 'right'} of here" for d in far)
            blocked.append(self.corner(p, text, TOP | RIGHT))
        self.names = place_labels(labels, blocked, QRectF(self.rect()).adjusted(6, 4, -6, -4), QFontMetricsF(p.font()), self._sides)
        draw_labels(p, self.names)
