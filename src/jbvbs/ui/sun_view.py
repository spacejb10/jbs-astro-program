"""Drawings of the Sun: a picture with the sunspot groups named, a guide to which way it leans, and an eclipse as one place sees it.

Built on the views of the planets. Places are in radii of the Sun; in the guide and the eclipse they are first turned so that the
chosen direction (north in the sky, or straight up) is at the top.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap

from ..solar.online import View
from . import globe
from .palettes import PLANETS
from .planet_view import BOTTOM, LEFT, RIGHT, TOP, Label, SkyView, draw_labels, place_labels

SKY_NORTH, UPWARDS = "north", "zenith"
UPS = [(SKY_NORTH, "Sky's north up"), (UPWARDS, "Horizon level")]
WHOLE = globe.Scene("sun", 0.0, 0.0, (0.0, 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class Group:
    """A sunspot group in a drawing, seen with the Sun's north up."""

    name: str
    west: float
    north: float


def groups_at(found: Sequence[tuple[str, float, float]], tilt: float) -> list[Group]:
    """From (name, latitude, degrees west of the middle); those on the far side are left out."""
    out = []
    for name, lat, lead in found:
        if abs(lead) < 88:
            x, y, z = globe.place(lat, lead, tilt, 1.0)
            if z > 0.02:
                out.append(Group(name, x, y))
    return out


class SunPicture(SkyView):
    """A picture by the Solar Dynamics Observatory. It always carries its time, and says so itself when it is not a new one."""

    def __init__(self) -> None:
        super().__init__("Picture of the Sun with its sunspot groups", (260, 180))
        self.picture: QPixmap | None = None
        self.view: View | None = None
        self.size_arcsec = 1920.0
        self.groups: Sequence[Group] = ()
        self.when, self.old, self.empty = "", "", ""

    def show_picture(self, picture: QPixmap | None, view: View, size: float, groups: Sequence[Group], when: str, old: str, empty: str = "") -> None:
        self.picture, self.view, self.size_arcsec, self.groups, self.when, self.old, self.empty = picture, view, size, groups, when, old, empty
        self._sides.clear()
        self.update()

    def side(self) -> float:
        return max(40.0, min(self.width(), self.height()) - 4)

    def radius(self) -> float:
        scale = self.view.scale if self.view else 0.504
        return self.size_arcsec / 2 / (scale * 4096) * self.side()

    def draw(self, p: QPainter) -> None:
        self.names = []
        if self.picture is None or self.view is None:
            p.setPen(QColor(PLANETS["FAINT"]))
            p.drawText(QRectF(self.rect()).adjusted(24, 24, -24, -24), int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap), self.empty)
            return
        c, s = self.middle(), self.side()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        ratio = self.devicePixelRatioF()
        ready = self.picture.scaled(round(s * ratio), round(s * ratio), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.drawPixmap(QRectF(c.x() - s / 2, c.y() - s / 2, s, s), ready, QRectF(ready.rect()))
        aside = max((self.width() - s) / 2 - 16, 110)
        blocked = [self.corner(p, "Solar north up, west right", TOP | RIGHT, width=0)]
        blocked.append(self.corner(p, self.when, TOP | LEFT, "OLD" if self.old else "INK", width=aside))
        if self.old:
            blocked.append(self.corner(p, self.old, BOTTOM | LEFT, "OLD", width=aside))
        labels = []
        for g in self.groups:
            at = self.at(g.west, g.north)
            p.setPen(QPen(QColor(PLANETS["INK"]), 1.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(at, 11, 11)
            blocked.append(QRectF(at.x() - 12, at.y() - 12, 24, 24))
            labels.append(Label(g.name, at, 15, QColor(PLANETS["INK"])))
        self.names = place_labels(labels, blocked, QRectF(self.rect()).adjusted(6, 4, -6, -4), QFontMetricsF(p.font()), self._sides)
        draw_labels(p, self.names)


class TurnedSun(SkyView):
    """The Sun with a chosen direction of the sky at the top."""

    def __init__(self, name: str) -> None:
        super().__init__(name, (260, 180))
        self.scene = WHOLE
        self.up = 0.0  # which direction is at the top: degrees from the sky's north towards the east

    def sky(self, west: float, north: float) -> QPointF:
        """Where a place given towards the west and north of the sky is drawn."""
        a = math.radians(self.up)
        return self.at(west * math.cos(a) + north * math.sin(a), -west * math.sin(a) + north * math.cos(a))

    def towards(self, angle: float, far: float) -> QPointF:
        a = math.radians(angle)
        return self.sky(-math.sin(a) * far, math.cos(a) * far)

    def letters(self, p: QPainter, far: float) -> list[QRectF]:
        """North, east, south and west of the sky around the Sun."""
        out = []
        p.setPen(QColor(PLANETS["FAINT"]))
        for angle, letter in ((0, "N"), (90, "E"), (180, "S"), (270, "W")):
            at = self.towards(angle, far)
            r = QRectF(at.x() - 9, at.y() - 9, 18, 18)
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, letter)
            out.append(r)
        return out


class SunGuide(TurnedSun):
    """Which way the Sun's axis leans, with a grid and the sunspot groups in their places."""

    def __init__(self) -> None:
        super().__init__("How the Sun stands in the sky")
        self.axis = self.tilt = 0.0
        self.groups: Sequence[Group] = ()
        self.note = ""

    def show_stand(self, axis: float, tilt: float, up: float, groups: Sequence[Group], note: str) -> None:
        self.axis, self.tilt, self.up, self.groups, self.note = axis, tilt, up, groups, note
        self._sides.clear()
        self.update()

    def radius(self) -> float:
        return max(20.0, min(self.width() / 2 - 90, self.height() / 2 - 38))

    def solar(self, x: float, y: float) -> QPointF:
        """Where a place given with the Sun's own north up is drawn."""
        a = math.radians(self.axis)
        return self.sky(x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))

    def _line(self, points: Sequence[tuple[float, float]]) -> QPainterPath:
        path, pen_down = QPainterPath(), False
        for lat, lead in points:
            x, y, z = globe.place(lat, lead, self.tilt, 1.0)
            if z < 0:
                pen_down = False
                continue
            at = self.solar(x, y)
            path.lineTo(at) if pen_down else path.moveTo(at)
            pen_down = True
        return path

    def draw(self, p: QPainter) -> None:
        self.draw_globe(p)
        ink = QColor(PLANETS["SKY"])
        p.setBrush(Qt.BrushStyle.NoBrush)
        for lat in (-60, -30, 0, 30, 60):
            ink.setAlpha(210 if lat == 0 else 90)
            p.setPen(QPen(ink, 1.8 if lat == 0 else 1))
            p.drawPath(self._line([(lat, k) for k in range(-180, 181, 4)]))
        ink.setAlpha(90)
        p.setPen(QPen(ink, 1))
        for lead in range(-60, 61, 30):
            p.drawPath(self._line([(k, lead) for k in range(-88, 89, 4)]))
        p.setPen(QPen(QColor(PLANETS["INK"]), 1.6))
        for side in (1, -1):
            p.drawLine(self.solar(0, side), self.solar(0, side * 1.1))
        r = self.radius()
        blocked = [*self.letters(p, 1 + 24 / r), self.corner(p, "Letters: directions in the sky", TOP | RIGHT)]
        blocked.append(self.corner(p, self.note, BOTTOM | LEFT, width=max(self.width() / 2 - r - 30, 110)))
        color = QColor(PLANETS["INK"])
        labels = [Label("Sun's north pole", self.solar(0, 1.1), 5, color), Label("Sun's south pole", self.solar(0, -1.1), 5, color)]
        dark = QColor(PLANETS["SKY"])
        for g in self.groups:
            at = self.solar(g.west, g.north)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(dark)
            p.drawEllipse(at, 3.5, 3.5)
            blocked.append(QRectF(at.x() - 4, at.y() - 4, 8, 8))
            labels.append(Label(g.name, at, 8, color))
        self.names = place_labels(labels, blocked, QRectF(self.rect()).adjusted(6, 4, -6, -4), QFontMetricsF(p.font()), self._sides)
        draw_labels(p, self.names)


class EclipseView(TurnedSun):
    """The Moon in front of the Sun, as one place sees it at one moment."""

    def __init__(self) -> None:
        super().__init__("The eclipse at the chosen time, seen from your place")
        self.moon: tuple[float, float, float] | None = None  # west, north, radius, in radii of the Sun
        self.note = self.word = ""

    def show_moment(self, moon: tuple[float, float, float] | None, up: float, word: str, note: str) -> None:
        self.moon, self.up, self.word, self.note = moon, up, word, note
        self.update()

    def radius(self) -> float:
        return max(20.0, min(self.width() / 2 - 60, self.height() / 2 - 34) * 0.86)

    def draw(self, p: QPainter) -> None:
        r = self.radius()
        self.draw_globe(p)
        if self.moon:
            west, north, size = self.moon
            at = self.sky(west, north)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(PLANETS["SKY"]))
            p.drawEllipse(at, size * r, size * r)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(PLANETS["FAINT"]), 1, Qt.PenStyle.DotLine))
            p.drawEllipse(at, size * r, size * r)
        self.letters(p, 1 + 20 / r)
        self.corner(p, self.word, TOP | LEFT, "INK")
        self.corner(p, self.note, BOTTOM | LEFT, width=max(self.width() / 2 - r - 30, 110))
