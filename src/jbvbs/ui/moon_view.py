"""The big Moon: drag, zoom and click it. The light, the lean and the names are those of the chosen moment.

While something moves it is drawn roughly at once; the fine picture is made by a worker, so the window never waits for it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFontMetricsF,
    QImage,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import QToolButton, QWidget

from ..lunar import best, places, relief
from ..lunar import drawing as moon_globe
from ..lunar.drawing import Light, View
from ..lunar.places import APOLLO, CRATER, MOUNTAIN, SATELLITE, SEAS, Place
from . import icons, theme
from .background import Latest, run
from .palettes import PLANETS
from .planet_view import BINOCULARS, BOTTOM, LEFT, MIRRORED, RIGHT, SETTLES, TOP, UPSIDE_DOWN, SkyView
from .widgets import row, tool

VIEWS = [(BINOCULARS, "Naked eye or binoculars"), (UPSIDE_DOWN, "Upside down (most telescopes)"), (MIRRORED, "Mirrored (telescope with a diagonal)")]
CLOSEST = 3200.0  # pixels in the Moon's radius
ROUGH, FINE = 150_000, 1_600_000  # pixels at most in the two kinds of picture
ROUGHEST = 45_000  # on a slow computer
QUICK = 0.045  # seconds that a rough picture may take
STEP = 1.35


_letters: dict[tuple[str, str, str, float], QPixmap] = {}  # names as drawn before: the rim takes long


def _name(p: QPainter, r: QRectF, text: str, color: QColor, dots: float) -> None:
    key = (text, color.name(), p.font().key(), dots)
    if key not in _letters:
        if len(_letters) > 600:
            _letters.clear()
        m = QPixmap(math.ceil(r.width() * dots), math.ceil(r.height() * dots))
        m.setDevicePixelRatio(dots)
        m.fill(Qt.GlobalColor.transparent)
        q = QPainter(m)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        q.setFont(p.font())
        _plate(q, QRectF(0, 0, r.width(), r.height()), text, color)
        q.end()
        _letters[key] = m
    p.drawPixmap(r.topLeft(), _letters[key])


def _plate(p: QPainter, r: QRectF, text: str, color: QColor) -> None:
    """Letters with a dark rim, to be read on bright and dark ground."""
    path = QPainterPath()
    m = QFontMetricsF(p.font())
    path.addText(QPointF(r.left() + 3, r.top() + m.ascent()), p.font(), text)
    rim = QColor(PLANETS["SKY"])
    rim.setAlpha(215)
    p.strokePath(path, QPen(rim, 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.fillPath(path, color)


class MoonView(SkyView):
    picked = Signal(object)  # a Place, or None for a click beside the Moon

    def __init__(self, name: str = "The Moon at the chosen time", still: bool = False):
        super().__init__(name, (240, 170))
        self.playing: Callable[[], bool] = lambda: False  # time runs: then only rough pictures, one after another
        self.still = still  # only a picture: no zoom, and a click only picks names
        self.light: Light | None = None
        self.up = 0.0  # degrees by which the Moon's north leans to the left on the screen
        self.level = False  # turned as it stands over the horizon
        self.x = self.y = 0.0
        self.zoom = 1.0
        self.closest = CLOSEST
        self.chosen: Place | None = None
        self.wanted: Sequence[Place] | None = None  # only these names, or None for whatever there is room for
        self.show_names = self.show_landings = True
        self.note = ""
        self.shown: list[tuple[Place, QRectF]] = []  # names as drawn last
        self.marks: list[tuple[Place, QPointF]] = []
        self.clear_of: QWidget | None = None  # lies on top: no names under it
        self._relief: relief.Relief | None = None
        self._asked = False
        self._whole_asked = False
        self._worker = Latest(self)
        self._picture: QImage | None = None
        self._of: tuple[Any, ...] = ()  # what the picture shows
        self._fine = False
        self._making: tuple[Any, ...] = ()  # what the worker draws
        self._rough = float(ROUGH)
        self._press: QPointF | None = None
        self._dragged = False
        self._rest.timeout.connect(self._make_fine)
        self.problem = ""
        if not still:
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.buttons = QWidget(self)
        make = (("zoom-out", "Zoom out", lambda: self.scale_by(1 / STEP)), ("zoom-in", "Zoom in", lambda: self.scale_by(STEP)), ("fit", "Show the whole Moon", self.whole))
        parts: list[QToolButton] = [tool(icon, tip, do) for icon, tip, do in make]
        for b, (icon, _, _) in zip(parts, make, strict=True):
            b.setIcon(icons.icon(icon, PLANETS["INK"]))
        self.buttons.setLayout(row(*parts, spacing=2))
        self.buttons.setVisible(not still)

    # ---- what to show ----------------------------------------------------------------------------
    def show_light(self, light: Light, up: float = 0.0) -> None:
        if (light, up) != (self.light, self.up):
            now = time.monotonic()
            self._moving = now - self._changed < SETTLES / 1000
            self._changed = now
            self.light, self.up = light, up
            self.update()

    def turn(self, view: str, south: bool) -> None:
        super().turn(view, south and not self.level)
        self._moved()

    def choose(self, place: Place | None, close: bool = False) -> None:
        """Marks a place, and with ``close`` goes there so that it fills a good part of the picture."""
        self.chosen = place
        if place is not None and close and self.light is not None:
            self.x, self.y, _ = moon_globe.on_disc(place.lat, place.lon, self.light)
            size = max(place.size, 25.0) / 1737.4
            self.zoom = min(max(0.28 * min(self.width(), self.height()) / size, self.fit_radius() * 1.6), self.closest) / self.fit_radius()
            self._moved()
        self.update()

    def look_at(self, lat: float, lon: float, km: float) -> None:
        """Goes to a place so that this many kilometres fill about half of the picture."""
        if self.light is not None:
            self.x, self.y, _ = moon_globe.on_disc(lat, lon, self.light)
            self.zoom = min(max(0.5 * min(self.width(), self.height()) * 1737.4 / km, self.fit_radius()), self.closest) / self.fit_radius()
            self._moved()

    def whole(self) -> None:
        self.x = self.y = 0.0
        self.zoom = 1.0
        self._moved()

    def scale_by(self, k: float, at: QPointF | None = None) -> None:
        """Zooms so that what lies under ``at`` stays there."""
        c = at or self.middle()
        before = self.view().to_disc(c.x(), c.y(), self.width(), self.height())
        self.zoom = min(max(self.zoom * k, 1.0), self.closest / self.fit_radius())
        after = self.view().to_disc(c.x(), c.y(), self.width(), self.height())
        self.x += before[0] - after[0]
        self.y += before[1] - after[1]
        self._moved()

    def _moved(self) -> None:
        """Keeps the Moon in the picture. At the widest view it stands in the middle."""
        reach = min(1.0, max(0.0, 1.05 - 0.45 * min(self.width(), self.height()) / self.radius())) if self.zoom > 1.001 else 0.0
        far = math.hypot(self.x, self.y)
        if far > reach:
            self.x, self.y = (self.x * reach / far, self.y * reach / far) if far else (0.0, 0.0)
        self._changed, self._moving = time.monotonic(), True
        self.update()

    # ---- where things are ------------------------------------------------------------------------
    def fit_radius(self) -> float:
        return max(20.0, min(self.width() / 2 - 14, self.height() / 2 - 12))

    def radius(self) -> float:
        return self.fit_radius() * self.zoom

    def view(self) -> View:
        return View(self.x, self.y, self.radius(), self.up, self.sx, self.sy)

    def screen(self, place: Place) -> tuple[QPointF, float]:
        """(where it is drawn, 1 in the middle of the disc and below 0 on the far side)."""
        assert self.light is not None
        x, y, z = moon_globe.on_disc(place.lat, place.lon, self.light)
        return QPointF(*self.view().to_screen(x, y, self.width(), self.height())), z

    def place_at(self, at: QPointF) -> Place | None:
        for p, r in self.shown:
            if r.contains(at):
                return p
        for p, q in self.marks:
            if math.hypot(q.x() - at.x(), q.y() - at.y()) < 11:
                return p
        if self.light is None:
            return None
        where = moon_globe.on_moon(*self.view().to_disc(at.x(), at.y(), self.width(), self.height()), self.light)
        if where is None:
            return None
        km = 1737.4 / self.radius()  # in one pixel
        return places.at(*where, least_km=7 * km, reach_km=9 * km)

    # ---- pictures --------------------------------------------------------------------------------
    def _key(self) -> tuple[Any, ...]:
        return self.light, self.view(), self.width(), self.height(), self.devicePixelRatioF()

    def _size(self, most: int) -> tuple[View, int, int]:
        """The view and picture size that keep within so many pixels."""
        v, dots = self.view(), self.devicePixelRatioF()
        wide, tall = self.width() * dots, self.height() * dots
        disc = min(wide * tall, math.pi * (v.radius * dots) ** 2)  # beside the Moon there is nothing to work out
        k = min(1.0, moon_globe.FINEST / (v.radius * dots), math.sqrt(most / disc)) * dots
        w, h = max(8, math.ceil(self.width() * k)), max(8, math.ceil(self.height() * k))
        return View(v.x, v.y, v.radius * w / self.width(), v.turn, v.sx, v.sy), w, h

    @staticmethod
    def _image_of(a: np.ndarray) -> QImage:
        return QImage(a.tobytes(), a.shape[1], a.shape[0], a.shape[1] * 4, QImage.Format.Format_RGBA8888_Premultiplied).copy()

    def _make_fine(self) -> None:
        if self._relief is None or self.light is None or not self.isVisible() or (self._fine and self._of == self._key()):
            return
        if self.playing():
            self._rest.start()
            return
        key, light, ground = self._key(), self.light, self._relief
        if key == self._making:
            return  # on its way
        self._making = key
        view, w, h = self._size(FINE)
        area = None
        if ground.finest == 0 and view.radius > moon_globe.FINE_FROM and (seen := moon_globe.in_view(light, view, w, h)):
            area = relief.area_of(*seen)
        patch = relief.ready_patch(area) if area else None

        def show(a: np.ndarray) -> None:
            if key == self._key():
                self._picture, self._of, self._fine = self._image_of(a), key, True
                self.update()

        def done(a: np.ndarray) -> None:
            self._making = ()
            show(a)
            if ground.finest > moon_globe.level_of(view.radius) and not self._whole_asked:
                # only now, since opening the whole map would hold up everything before this
                self._whole_asked = True
                run(self, relief.get, self._have_relief, self._no_relief)
            elif area and patch is None:
                self._worker.run(lambda _wanted: moon_globe.render(ground, light, view, w, h, patch=relief.patch(area)), show, failed)

        def failed(exc: Exception) -> None:
            self._making = key  # not again for the same view
            self.setToolTip(f"The fine picture could not be drawn. {exc}")

        self._worker.run(lambda _wanted: moon_globe.render(ground, light, view, w, h, patch=patch), done, failed)

    def _have_relief(self, r: relief.Relief) -> None:
        """First a coarse map, later the whole one. The picture stays until the finer one is drawn."""
        self._worker.cancel()
        self._relief, self._fine, self._making = r, False, ()
        self.update()

    def _no_relief(self, exc: Exception) -> None:
        self.problem = f"The Moon's map could not be opened. {exc}"
        self.update()

    def forget(self) -> None:
        """Nobody looks: the map and the pictures are let go."""
        self._worker.cancel()
        self._relief, self._picture, self._of, self._asked, self._fine, self._making = None, None, (), False, False, ()
        self._whole_asked = False

    def draw(self, p: QPainter) -> None:
        self.shown, self.marks = [], []
        if self.light is None or self._relief is None:
            if not self._asked:
                self._asked = True
                run(self, relief.first, self._have_relief, self._no_relief)
            p.setPen(QColor(PLANETS["FAINT"]))
            p.drawText(QRectF(self.rect()).adjusted(20, 20, -20, -20), int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap), self.problem or "Opening the map of the Moon")
            return
        key = self._key()
        if key != self._of:
            now = time.monotonic()
            only_light = bool(self._of) and self._fine and key[1:] == self._of[1:] and not self._moving and not self.playing()
            if not only_light:  # the light alone moves so slowly that the last picture will do until the new one is there
                view, w, h = self._size(int(self._rough))
                began = time.perf_counter()
                self._picture, self._of, self._fine = self._image_of(moon_globe.render(self._relief, self.light, view, w, h, True)), key, False
                took = time.perf_counter() - began
                self._rough = min(max(self._rough * min(max(QUICK / took, 0.7), 1.15), ROUGHEST), ROUGH)
            if self.playing() or self._moving and now - self._changed < SETTLES / 1000:
                self._rest.start()
            else:
                self._make_fine()
        elif not self._fine and not self._rest.isActive() and key != self._making:
            self._rest.start()
        assert self._picture is not None
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(QRectF(0, 0, self.width(), self.height()), self._picture)
        self._draw_names(p)

    # ---- names -----------------------------------------------------------------------------------
    def corner(self, p: QPainter, text: str, where: Qt.AlignmentFlag, color: str = "FAINT", width: float = 0) -> QRectF:
        """Text in a corner, on a dark plate where the Moon reaches behind it."""
        area = QRectF(self.rect()).adjusted(12, 8, -12, -8)
        flags = int(where) | (int(Qt.TextFlag.TextWordWrap) if width else 0)
        if width:
            area.setWidth(width)
        box = p.boundingRect(area, flags, text).adjusted(-6, -3, 6, 3)
        if self.zoom > 1.001 and text:
            plate = QColor(PLANETS["SKY"])
            plate.setAlpha(190)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(plate)
            p.drawRoundedRect(box, 4, 4)
            p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QColor(PLANETS["INK" if self.zoom > 1.001 else color]))
        p.drawText(area, flags, text)
        return box

    def _candidates(self) -> list[tuple[float, Place, QPointF, float]]:
        """(weight, place, where, pixels across) of what is in the picture, lit, and large enough; the most important first."""
        light = self.light
        assert light is not None
        v, size = places.table()
        eye, sun = moon_globe._direction(light.lon, light.lat), moon_globe._direction(light.sun_lon, light.sun_lat)
        near, high = v @ eye, v @ sun
        across = size / 1737.4 * self.radius()
        every = places.places()
        if self.wanted is not None:
            some = [(1000.0 - i, p) for i, p in enumerate(self.wanted)]
        else:
            some = []
            for i in np.flatnonzero((near > 0.17) & (high > 0.01) & (across > 9)):
                p, px = every[i], float(across[i])
                if p.kind in SEAS:
                    weight = min(px, 260) * 0.55
                elif p.kind == SATELLITE:
                    weight = px * 0.5
                elif p.kind in (CRATER, MOUNTAIN):
                    weight = min(px, 160) * (2.0 if p.name in best.SHOWPIECES else 0.8)
                else:
                    weight = min(px, 120) * (1.4 if p.name in best.SHOWPIECES else 0.35)
                if weight >= 24:
                    some.append((weight, p))
        if self.chosen is not None:
            some = [(9999.0, self.chosen), *((w, p) for w, p in some if p != self.chosen)]
        area = QRectF(self.rect()).adjusted(-20, -20, 20, 20)
        out = []
        for weight, p in sorted(some, key=lambda s: -s[0]):
            at, z = self.screen(p)
            if z > 0.02 and area.contains(at):
                out.append((weight, p, at, p.size / 1737.4 * self.radius()))
        return out

    def _draw_names(self, p: QPainter) -> None:
        p.setFont(theme.ui_font(12))
        m = QFontMetricsF(p.font())
        aside = max(self.width() / 2 - self.fit_radius() - 20, 118)
        blocked = [self.corner(p, self.note, BOTTOM | LEFT, width=aside)] if self.note else []
        blocked.append(self.corner(p, self.standing(), TOP | RIGHT, width=0) if self.width() > 420 else QRectF())
        blocked += [QRectF(w.geometry()).adjusted(-4, -4, 4, 4) for w in (self.buttons, self.clear_of) if w is not None and w.isVisible()]
        if self.zoom > 1.001 and self.buttons.isVisible():
            plate = QColor(PLANETS["SKY"])
            plate.setAlpha(190)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(plate)
            p.drawRoundedRect(QRectF(self.buttons.geometry()), theme.corner(5), theme.corner(5))
        ink, special = QColor(PLANETS["INK"]), QColor(PLANETS["OLD"])
        if self.show_landings and self.wanted is None:
            for a in places.places():
                if a.kind == APOLLO:
                    at, z = self.screen(a)
                    if z > 0.02 and self.rect().contains(at.toPoint()):
                        self.marks.append((a, at))
        for _, at in self.marks:  # a small flag
            p.setPen(QPen(QColor(PLANETS["SKY"]), 3.4))
            p.drawLine(at, at + QPointF(0, -12))
            p.setPen(QPen(ink, 1.4))
            p.drawLine(at, at + QPointF(0, -12))
            p.setBrush(special)
            p.setPen(QPen(QColor(PLANETS["SKY"]), 0.8))
            p.drawRect(QRectF(at.x(), at.y() - 13, 9, 6))
            blocked.append(QRectF(at.x() - 3, at.y() - 14, 14, 16))
        p.setBrush(Qt.BrushStyle.NoBrush)
        room = QRectF(self.rect()).adjusted(5, 4, -5, -4)
        names: list[tuple[Place, QPointF, float, QColor]] = []
        most = max(8, int(self.width() * self.height() / 21000))
        if self.show_names or self.wanted is not None:
            names = [(q, at, px, ink) for _, q, at, px in self._candidates() if q.kind != APOLLO][:most]
        elif self.chosen is not None and self.chosen.kind != APOLLO:
            at, z = self.screen(self.chosen)
            names = [(self.chosen, at, self.chosen.size / 1737.4 * self.radius(), ink)] if z > 0.02 else []
        names[1 if self.chosen is not None and names and names[0][0] == self.chosen else 0 : 0] = [(a, at, 24.0, special) for a, at in self.marks]
        if self.chosen is not None and self.chosen.kind != APOLLO:
            at, z = self.screen(self.chosen)
            if z > 0.02:
                self._ring(p, self.chosen)
        if self.wanted is not None:  # a small ring on each, so that it is plain which place a name belongs to
            for color_name, wide in (("SKY", 3.0), ("OLD", 1.3)):
                p.setPen(QPen(QColor(PLANETS[color_name]), wide))
                for _, at, px, _ in names:
                    r = min(max(px / 2, 3.5), 12)
                    p.drawEllipse(at, r, r)
            for _, at, px, _ in names:
                r = min(max(px / 2, 3.5), 12)
                blocked.append(QRectF(at.x() - r, at.y() - r, 2 * r, 2 * r))
        for q, at, px, color in names:
            w, h = m.horizontalAdvance(q.name) + 6, m.height()
            for r in self._beside(at, px, w, h) if self.wanted is not None else self._spots(q, at, px, w, h):
                if room.contains(r) and not any(r.intersects(b) for b in blocked):
                    blocked.append(r)
                    self.shown.append((q, r))
                    _name(p, r, q.name, special if q == self.chosen else color, self.devicePixelRatioF())
                    break

    def _beside(self, at: QPointF, px: float, w: float, h: float) -> list[QRectF]:
        """Towards the night side first, where a name covers nothing."""
        assert self.light is not None
        x, y, _ = moon_globe.on_disc(self.light.sun_lat, self.light.sun_lon, self.light)
        a, b, _, _ = self.view().matrix()
        g = min(max(px / 2, 3.5), 12) + 5
        right, left = QRectF(at.x() + g, at.y() - h / 2, w, h), QRectF(at.x() - g - w, at.y() - h / 2, w, h)
        sides = [left, right] if a * x + b * y > 0 else [right, left]
        return [r.translated(0, k * h) for r in sides for k in (0, 0.5, -0.5, 0.9, -0.9)]

    @staticmethod
    def _spots(q: Place, at: QPointF, px: float, w: float, h: float) -> list[QRectF]:
        x, y = at.x(), at.y()
        middle = [QRectF(x - w / 2, y - h / 2 + k * h, w, h) for k in (0, 1.2, -1.2)]
        if q.kind in SEAS or (q.kind != CRATER and q.kind != APOLLO and px > w) or px > 190:
            return middle
        if q.kind == APOLLO:  # clear of its flag
            return [QRectF(x - w / 2, y + 4, w, h), QRectF(x + 13, y - h, w, h), QRectF(x - 5 - w, y - h, w, h), QRectF(x - w / 2, y - 16 - h, w, h), QRectF(x - 2, y + 4, w, h),
                    QRectF(x + 4 - w, y + 4, w, h)]  # fmt: skip
        g = min(px / 2, 95) + 2
        return [QRectF(x - w / 2, y + g, w, h), QRectF(x + g, y - h / 2, w, h), QRectF(x - g - w, y - h / 2, w, h), QRectF(x - w / 2, y - g - h, w, h),
                QRectF(x + 0.7 * g, y + 0.7 * g, w, h), QRectF(x - 0.7 * g - w, y + 0.7 * g, w, h)]  # fmt: skip

    def _ring(self, p: QPainter, q: Place) -> None:
        """Around the chosen place, as a circle lying on the Moon."""
        assert self.light is not None
        a = max(q.size / 2 * 1.12, 9 * 1737.4 / self.radius()) / 1737.4
        x, y, z = moon_globe.on_disc(q.lat, q.lon, self.light)
        n = np.array([x, y, z])
        side = np.cross(n, [0.0, 1.0, 0.0])
        side /= max(np.linalg.norm(side), 1e-6)
        top = np.cross(side, n)
        path, view, down = QPainterPath(), self.view(), False
        for t in np.linspace(0, 2 * math.pi, 61):
            v = n * math.cos(a) + (side * math.cos(t) + top * math.sin(t)) * math.sin(a)
            if v[2] < 0:
                down = False
                continue
            s = QPointF(*view.to_screen(float(v[0]), float(v[1]), self.width(), self.height()))
            path.lineTo(s) if down else path.moveTo(s)
            down = True
        for color, wide in (("SKY", 3.6), ("OLD", 1.6)):
            p.strokePath(path, QPen(QColor(PLANETS[color]), wide))

    def standing(self) -> str:
        if self.level:
            return {(1, 1): "As it stands over your horizon", (-1, -1): "Horizon level, upside down", (-1, 1): "Horizon level, mirrored"}.get((self.sx, self.sy), "")
        return f"Moon's {'north' if self.sy > 0 else 'south'} up, Mare Crisium {'right' if self.sx > 0 else 'left'}"

    # ---- hands on --------------------------------------------------------------------------------
    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.buttons.adjustSize()
        self.buttons.move(self.width() - self.buttons.width() - 8, self.height() - self.buttons.height() - 8)
        self.zoom = min(self.zoom, self.closest / self.fit_radius())
        self._moved()

    def wheelEvent(self, event: Any) -> None:
        if self.still or not event.angleDelta().y():
            event.ignore()
            return
        self.scale_by(1.0016 ** event.angleDelta().y(), event.position())
        event.accept()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press, self._dragged = event.position(), False

    def mouseMoveEvent(self, event: Any) -> None:
        if self._press is None or self.still:
            return
        d = event.position() - self._press
        if self._dragged or math.hypot(d.x(), d.y()) > 5:
            v = self.view()
            a, b = v.to_disc(self._press.x(), self._press.y(), self.width(), self.height()), v.to_disc(event.position().x(), event.position().y(), self.width(), self.height())
            self.x, self.y = self.x + a[0] - b[0], self.y + a[1] - b[1]
            self._press, self._dragged = event.position(), True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self._moved()

    def mouseReleaseEvent(self, event: Any) -> None:
        if self._press is not None and not self._dragged:
            self.picked.emit(self.place_at(event.position()))
        self._press = None
        if not self.still:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if not self.still:
            self.scale_by(STEP**2, event.position())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        step = 0.12 * min(self.width(), self.height()) / self.radius()
        moves = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, 1), Qt.Key.Key_Down: (0, -1)}
        if self.still:
            super().keyPressEvent(event)
        elif event.key() in moves:
            a, b = moves[Qt.Key(event.key())]
            dx, dy = View(radius=1.0, turn=self.up, sx=self.sx, sy=self.sy).to_disc(a * step, -b * step, 0, 0)
            self.x, self.y = self.x + dx, self.y + dy
            self._moved()
        elif event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.scale_by(STEP)
        elif event.key() == Qt.Key.Key_Minus:
            self.scale_by(1 / STEP)
        elif event.key() == Qt.Key.Key_0:
            self.whole()
        else:
            super().keyPressEvent(event)
