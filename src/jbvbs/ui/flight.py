"""Fly through: into the user's own picture, past its stars at their measured distances."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QSizePolicy, QSlider, QWidget

from ..catalogues import deepsky as ds
from ..catalogues import distance as dist
from ..catalogues.client import OfflineMiss
from ..core.errors import Cancelled, JbvbsError
from ..imaging.flight import LEAST_STARS, Layers, Route, eased, route
from . import exports, kit, theme
from .background import Latest, run
from .deep_sky_state import DeepSky
from .widgets import button, column, label, row

SECONDS = 14.0  # of the flight itself
HOLD = (1.0, 1.5)  # seconds at rest before and after it, in what is saved
FPS = 30
STEPS = 1000
WIDE, UPRIGHT, GIF = "wide", "upright", "gif"
SIZES = {WIDE: (1920, 1080, FPS), UPRIGHT: (1080, 1920, FPS), GIF: (640, 360, 10)}
MILKY_WAY = (40_000.0, 120_000.0)  # light years over which the stars without a distance are left behind: they belong to it
LARGEST_STAR = 5.0  # times its size in the picture
TYPED = "flight.distances"  # light years typed by the user, by the name of the object
SENT = "For the fly-through a list of the stars in your picture is needed once, from Gaia through VizieR. The centre and width of the field are sent, never your image."
TOO_FEW = "Only {} stars in this picture have a well measured distance, too few to fly through. A wider picture, or one nearer to the Milky Way, has more."
CREDIT = "Star distances: ESA Gaia"


def years(value: float) -> str:
    """Three figures are more than any of these distances is known to."""
    if value >= 1e6:
        return f"{value / 1e6:.3g} million"
    if value <= 0:
        return "0"
    step = 10 ** max(0, math.floor(math.log10(value)) - 2)
    return f"{round(value / step) * step:,.0f}"


def main_object(o: Any, chosen: ds.Thing | None) -> ds.Thing | None:
    """What to fly to: the chosen object, else the largest nebula, galaxy or cluster that fits into the picture."""
    kinds = (ds.NEBULA, ds.GALAXY, ds.CLUSTER)
    if chosen is not None and chosen.kind in kinds and chosen.x == chosen.x:
        return chosen
    widest = max(o.picture.shape) * o.picture.scale / 60
    for kind in kinds:
        if fits := [t for t in o.found.things if t.kind == kind and t.x == t.x and t.size and t.size <= widest]:
            return max(fits, key=lambda t: t.size or 0)
    return None


def image(a: np.ndarray) -> QImage:
    a = np.ascontiguousarray(a)
    return QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format.Format_RGB888).convertToFormat(QImage.Format.Format_RGB32)  # a copy


class Scene:
    """Draws the flight. A clip can be drawn in another thread at the same time: both only replace whole entries of ``_lit``."""

    def __init__(self, layers: Layers, way: Route):
        self.layers, self.way = layers, way
        self.height, self.width = layers.flat.shape[:2]
        self.flat = image(layers.flat)
        half = QSize(max(1, self.width // 2), max(1, self.height // 2))
        self.small = self.flat.scaled(half, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.stars = layers.stars
        self._lit: list[tuple[int, QImage | None]] = [(-1, None)] * len(layers.stars)  # each star as bright as it was drawn last

    def lit(self, i: int, level: int) -> QImage:
        """The star at a brightness from 0 to 255. Qt's own opacity would cut off bright light before it is made weaker."""
        kept, picture = self._lit[i]
        if kept != level or picture is None:
            picture = image(((self.stars[i].patch.astype(np.uint16) * level + 127) // 255).astype(np.uint8))
            self._lit[i] = (level, picture)
        return picture

    def centre(self, w: float, h: float, gone: float, look: QPointF) -> tuple[float, float, float, QPointF]:
        """(screen pixels per pixel of the layer, x, y, the part of ``look`` that was possible).

        x and y are the middle of the view, measured from the place flown to. The view never leaves the picture.
        """
        k = max(w / self.width, h / self.height)
        grow = self.way.growth(gone)
        most = self.way.growth(self.way.end)
        share = math.log(grow) / math.log(most) if most > 1 else gone / self.way.end if self.way.end else 0.0
        out, kept = [], []
        for size, seen, to, aside in ((self.width, w / k, self.way.x, look.x() / k), (self.height, h / k, self.way.y, look.y() / k)):
            low, high = -to * grow + seen / 2, (size - to) * grow - seen / 2
            start = size / 2 - to if seen > 0.75 * size else 0.0  # a narrow cut begins at the object
            rest = min(max(start * (1 - share), low), max(low, high))
            at = min(max(rest + aside, low), max(low, high))
            out.append(at)
            kept.append((at - rest) * k)
        return k, out[0], out[1], QPointF(*kept)

    def draw(self, p: QPainter, w: int, h: int, gone: float, look: QPointF | None = None) -> None:
        k, cx, cy, _ = self.centre(w, h, gone, look or QPointF())
        grow = self.way.growth(gone)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(QRectF(0, 0, w, h), QColor(0, 0, 0))
        at = QRectF((-self.way.x * grow - cx) * k + w / 2, (-self.way.y * grow - cy) * k + h / 2, self.width * grow * k, self.height * grow * k)
        source = self.small if grow * k < 0.6 else self.flat
        p.drawImage(at, source, QRectF(source.rect()))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        low, high = MILKY_WAY
        still = min(1.0, max(0.0, (high - gone) / (high - low)))
        for i, s in enumerate(self.stars):
            left = 1.0 if math.isinf(s.years) else 1 - gone / s.years
            if left <= 0.01:
                continue  # passed
            x = ((s.x + 0.5 - self.way.x) / left - cx) * k + w / 2
            y = ((s.y + 0.5 - self.way.y) / left - cy) * k + h / 2
            light = s.peak / left**2  # a star at half the distance is four times as bright
            shown = min(1.0, light)
            seen = min(1.0, (left - 0.01) * 25) if math.isfinite(s.years) else still
            side = s.patch.shape[1] * k * min(LARGEST_STAR, (light / shown) ** 0.25)
            if -side < x < w + side and -side < y < h + side:
                patch = self.lit(i, round(255 * shown * seen))
                p.drawImage(QRectF(x - side / 2, y - side / 2, side, side), patch, QRectF(patch.rect()))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)


class FlightView(QWidget):
    """The flight. The wheel moves along it, dragging looks aside."""

    moved = Signal(float)  # by the wheel, as a share of the way

    def __init__(self) -> None:
        super().__init__()
        self.scene: Scene | None = None
        self.gone = 0.0
        self.look = QPointF()
        self._from: QPointF | None = None
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setAccessibleName("Your picture, flown through")

    def sizeHint(self) -> QSize:
        return QSize(960, 540)

    def paintEvent(self, _event: Any) -> None:
        if self.scene is None:
            return
        scale = self.devicePixelRatioF()
        size = QSize(max(1, round(self.width() * scale)), max(1, round(self.height() * scale)))
        picture = QImage(size, QImage.Format.Format_RGB32)
        p = QPainter(picture)
        self.scene.draw(p, size.width(), size.height(), self.gone, self.look * scale)
        p.end()
        p = QPainter(self)
        p.drawImage(QRectF(self.rect()), picture, QRectF(picture.rect()))
        p.end()

    def wheelEvent(self, event: Any) -> None:
        self.moved.emit(event.angleDelta().y() / 120 * 0.02)
        event.accept()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._from = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: Any) -> None:
        if self._from is not None and self.scene is not None:
            want = self.look - (event.position() - self._from)
            self._from = event.position()
            self.look = self.scene.centre(self.width(), self.height(), self.gone, want)[3]
            self.update()

    def mouseReleaseEvent(self, _event: Any) -> None:
        self._from = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)


class SideView(QWidget):
    """Where everything is, seen from the side: the Earth at the left, the stars in the cone that the picture shows."""

    def __init__(self) -> None:
        super().__init__()
        self.scene: Scene | None = None
        self.gone, self.name = 0.0, ""
        self.setFixedHeight(132)
        self.setAccessibleName("The stars of your picture from the side")

    def reach(self) -> float:
        """Light years at the right edge."""
        assert self.scene is not None
        far = float(np.percentile([s.years for s in self.scene.layers.known] or [1000.0], 97))
        there = self.scene.way.object_years
        return max(far, there * 1.12) if there < 3 * far else far

    def paintEvent(self, _event: Any) -> None:
        if self.scene is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(8, 8, 10))
        reach, way, tall = self.reach(), self.scene.way, self.scene.height
        x0, across, high = 30.0, self.width() - 60.0, self.height() - 34.0
        mid = 8 + high / 2
        grey, dim = QColor(190, 190, 190), QColor(255, 255, 255, 40)

        def at(far: float, y: float) -> QPointF:
            return QPointF(x0 + across * far / reach, mid + (y / tall - 0.5) * high * far / reach)

        p.setPen(QPen(dim, 1))
        p.setBrush(QColor(255, 255, 255, 10))
        p.drawPolygon(QPolygonF([at(0, 0), at(reach, 0), at(reach, tall)]))
        p.setPen(Qt.PenStyle.NoPen)
        for s in self.scene.stars:
            if s.years <= reach:
                r = 0.7 + 1.5 * s.peak
                c = QColor(*(round(255 - 0.35 * (255 - v)) for v in s.color))  # a hint of it: faint stars are noisy
                c.setAlphaF(0.35 if s.years < self.gone else 0.95)
                p.setBrush(c)
                p.drawEllipse(at(s.years, s.y), r, r)
        font = QFont(p.font())
        font.setPixelSize(11)
        p.setFont(font)
        metrics = p.fontMetrics()
        if way.object_years <= reach:
            p.setPen(QPen(QColor(theme.ACCENT), 2))
            p.drawLine(at(way.object_years, 0), at(way.object_years, tall))
            text = self.name
        else:
            text = f"{self.name}: {years(way.object_years)} light years, far beyond" if math.isfinite(way.object_years) else ""
        if text:
            p.setPen(QColor(theme.ACCENT))
            where = x0 + across * min(1.0, way.object_years / reach) - metrics.horizontalAdvance(text) - 8
            p.drawText(QPointF(max(x0 + 60, where), 18), text)
        you = at(min(self.gone, reach), tall / 2).x()
        p.setPen(QPen(QColor(255, 255, 255), 1.5))
        p.drawLine(QPointF(you, 8), QPointF(you, 8 + high))
        p.setPen(grey)
        base = self.height() - 8.0
        p.drawText(QPointF(6, base), "Earth")
        step = 10 ** math.floor(math.log10(reach / 2))
        step *= next(n for n in (1, 2, 5, 10) if reach / (n * step) <= 5)
        n = 1
        while n * step <= reach:
            text = f"{n * step:,.0f}" + (" light years" if (n + 1) * step > reach else "")
            x = x0 + across * n * step / reach
            p.drawText(QPointF(min(x - metrics.horizontalAdvance(f"{n * step:,.0f}") / 2, self.width() - metrics.horizontalAdvance(text) - 4), base), text)
            n += 1
        p.end()


# ---- what is saved -----------------------------------------------------------------------------
def caption(p: QPainter, w: int, h: int, gone: float, name: str, flat: bool) -> None:
    unit = min(w, h) / 1080
    margin = 48 * unit
    font = QFont(p.font())

    def text(at_y: float, size: float, words: str, alpha: int) -> None:
        font.setPixelSize(max(9, round(size * unit)))
        p.setFont(font)
        p.setPen(QColor(0, 0, 0, alpha))
        p.drawText(QPointF(margin + 2 * unit, at_y + 2 * unit), words)
        p.setPen(QColor(255, 255, 255, alpha))
        p.drawText(QPointF(margin, at_y), words)

    low = h - (300 * unit if h > w else margin)  # the buttons of phone apps cover the lowest part
    text(low - 42 * unit, 44, f"{years(gone)} light years from Earth", 255)
    text(low, 24, f"{CREDIT}. {f'{name} is drawn flat.' if flat and name else ''}".strip(), 200)


def frames(scene: Scene, name: str, kind: str, check: Callable[[], None], step: Callable[[int], None]) -> Iterator[np.ndarray]:
    """The flight as pictures (height, width, 4) in the order blue, green, red, unused."""
    w, h, fps = SIZES[kind]
    total = count(kind)
    for i in range(total):
        check()
        gone = scene.way.gone(eased((i / fps - HOLD[0]) / SECONDS))
        picture = QImage(w, h, QImage.Format.Format_RGB32)
        p = QPainter(picture)
        scene.draw(p, w, h, gone)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        caption(p, w, h, gone, name, math.isfinite(scene.way.object_years))
        p.end()
        step(round(100 * (i + 1) / total))
        yield np.frombuffer(picture.constBits(), np.uint8).reshape(h, w, 4).copy()


def count(kind: str) -> int:
    return round((HOLD[0] + SECONDS + HOLD[1]) * SIZES[kind][2])


# ---- the window --------------------------------------------------------------------------------
class FlightDialog(QDialog):
    percent = Signal(int)

    def __init__(self, parent: QWidget | None, state: DeepSky, turn_on: Callable[[], None]):
        super().__init__(parent)
        assert state.now is not None and state.now.picture.wcs is not None
        self.state, self.opened, self._turn_on = state, state.now, turn_on
        self.target = main_object(self.opened, state.chosen)
        self.name = self.target.name if self.target else ""
        self.setWindowTitle("Fly through")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1040, 780)
        self.layers: Layers | None = None
        self._latest = Latest(self)
        self._closed = False
        self._last = 0.0
        self.view, self.side = FlightView(), SideView()
        self.view.moved.connect(self._wheel)
        self.message = kit.Banner()
        self.message.hide()
        self.waiting = label(role="dim", wrap=True)
        self.waiting.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.play = button("Play", self.toggle, "primary", tip="Fly in, or stop (Space)")
        self.play.setShortcut("Space")
        self.way = QSlider(Qt.Orientation.Horizontal)
        self.way.setRange(0, STEPS)
        self.way.setAccessibleName("How far you have flown")
        self.way.valueChanged.connect(self._show)
        self.counter = label()
        self.counter.setMinimumWidth(190)
        self.controls = QWidget()
        self.controls.setLayout(row(self.play, self.way, self.counter, spacing=theme.S3))
        self.controls.layout().setStretch(1, 1)
        self.typed = QDoubleSpinBox()
        self.typed.setRange(0, 1e10)
        self.typed.setDecimals(0)
        self.typed.setGroupSeparatorShown(True)
        self.typed.setSuffix(" light years")
        self.typed.setSpecialValueText("Not known")
        self.typed.setKeyboardTracking(False)
        self.typed.setAccessibleName("Distance of the object")
        self.typed.valueChanged.connect(self._typed)
        self.ask = QWidget()
        self.ask.setLayout(row(label(f"{self.name} cannot grow as you fly in, because no catalogue has a good distance for it. If you know it, type it here:", "dim", wrap=True), self.typed, spacing=theme.S2))
        self.ask.layout().setStretch(0, 1)
        self.about = label(role="dim", wrap=True)
        self.save = kit.menu_button("Save", ["The whole flight, 17 seconds", ("Wide video (MP4)...", lambda: self._save(WIDE)),
                                             ("Upright video for phones (MP4)...", lambda: self._save(UPRIGHT)), ("Small moving picture (GIF)...", lambda: self._save(GIF))],
                                    icon="export", tip="Save the flight as a video")  # fmt: skip
        self.saved = exports.SavedNote()
        self.percent.connect(lambda n: self.saved.working(f"Saving the flight, {n} %"))
        foot = row(label(CREDIT + ", through VizieR", "faint"), self.save, button("Close", self.accept), spacing=theme.S3)
        foot.setStretch(0, 1)
        lay = column(self.message, self.waiting, self.ask, self.view, self.controls, self.side, self.about, self.saved, foot,
                     spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S4, theme.S3))  # fmt: skip
        lay.setStretch(3, 1)
        lay.setStretch(1, 1)  # while there is no picture, so that the message above it stays small
        self.setLayout(lay)
        self._timer = QTimer(self, interval=1000 // FPS)
        self._timer.timeout.connect(self._tick)
        self._ready(False)
        self.load()

    def showEvent(self, event: Any) -> None:
        theme.tint_title_bar(self)
        super().showEvent(event)

    def done(self, result: int) -> None:
        self._closed = True  # a video that is still being written is given up
        self._timer.stop()
        self._latest.cancel()
        super().done(result)

    def _ready(self, on: bool) -> None:
        for w in (self.view, self.controls, self.side, self.about, self.save):
            w.setVisible(on)
        self.waiting.setVisible(not on)
        self.ask.setVisible(on and self.target is not None and self.target.distance is None)

    # ---- taking the picture apart --------------------------------------------------------------
    def load(self) -> None:
        self.message.hide()
        self.waiting.setText("Looking up how far away the stars in your picture are")
        o, state, target = self.opened, self.state, self.target

        def work(wanted: Callable[[], bool]) -> Layers:
            def check() -> None:
                if not wanted():
                    raise Cancelled

            return prepare(o, state.client(check), target, check)

        self._latest.run(work, self._have, self._failed)

    def _failed(self, exc: Exception) -> None:
        self.waiting.setText("")
        if isinstance(exc, OfflineMiss) and not self.state.online:
            self.message.show_message("info", SENT + " Online lookups are switched off.", ("Turn on lookups", self._allow), closable=False)
        else:
            text = str(exc) if isinstance(exc, JbvbsError) else "Something unexpected went wrong. The log file has the details."
            self.message.show_message("warn", text, ("Try again", self.load), closable=False)

    def _allow(self) -> None:
        self._turn_on()
        if self.state.online:
            self.load()

    def _have(self, layers: Layers) -> None:
        if len(layers.known) < LEAST_STARS:
            self.waiting.setText("")
            self.message.show_message("info", TOO_FEW.format(len(layers.known) or "no"), closable=False)
            return
        self.layers = layers
        kept = kit.recall(TYPED)
        known = kept.get(self.name) if isinstance(kept, dict) else None
        if isinstance(known, (int, float)) and known > 0:
            self.typed.blockSignals(True)
            self.typed.setValue(known)
            self.typed.blockSignals(False)
        self._arrange()
        self._ready(True)

    def distance(self) -> float | None:
        if self.target is None:
            return None
        return self.target.distance.years if self.target.distance else self.typed.value() or None

    def _typed(self, value: float) -> None:
        kept = kit.recall(TYPED)
        kit.remember(TYPED, (kept if isinstance(kept, dict) else {}) | {self.name: value})
        self._arrange()

    def _arrange(self) -> None:
        """Lay out the way for the distance that is known now."""
        if self.layers is None:
            return
        o, t, k = self.opened, self.target, self.opened.display.scale
        h, w = self.layers.flat.shape[:2]
        at = o.display.from_raw(t.x, t.y) if t else (w / 2, h / 2)
        size = (t.size or 0) * 60 / o.picture.scale / k if t else 0.0
        scene = Scene(self.layers, route(self.layers, at, size or min(w, h) / 3, self.distance()))
        self.view.scene = self.side.scene = scene
        self.view.look = QPointF()
        self.side.name = self.name
        self._describe()
        self.way.setValue(0)
        self._show()

    def _describe(self) -> None:
        assert self.layers is not None and self.view.scene is not None
        known, far = len(self.layers.known), self.view.scene.way.object_years
        others = len(self.layers.stars) - known
        text = f"{known} stars of your picture are at the distance Gaia measured, most of them good to a fifth or better. "
        if others:
            text += f"{others} more have no good distance and stay in the far background. "
        if self.target is not None and math.isfinite(far):
            d = self.target.distance
            text += f"{self.name} is {dist.number(d.years, d.error) if d else years(far)} light years away{'' if d else ', as you typed'}. It is flat here, because one picture cannot show how deep it is. "
            if self.view.scene.way.stars_end < self.view.scene.way.end:
                text += "It lies behind nearly all of the stars: you pass them first, then speed up. "
        elif self.target is not None:
            text += f"{self.name} stays in the background, because its distance is not known. "
        self.about.setText(f"{text}The view from the side is stretched a lot across: in truth it is as thin as a needle. Scroll to fly, drag to look around.")

    # ---- flying --------------------------------------------------------------------------------
    def toggle(self) -> None:
        if self._timer.isActive():
            self._stop()
            return
        if self.way.value() >= STEPS:
            self.way.setValue(0)
        self._share = self.way.value() / STEPS
        self._last = time.monotonic()
        self._timer.start()
        self.play.setText("Pause")

    def _stop(self) -> None:
        self._timer.stop()
        self.play.setText("Play")

    def _tick(self) -> None:
        now = time.monotonic()
        self._share += min(now - self._last, 0.2) / SECONDS
        self._last = now
        self.way.setValue(min(STEPS, round(self._share * STEPS)))
        if self._share >= 1:
            self._stop()

    def _wheel(self, by: float) -> None:
        self._stop()
        self.way.setValue(round(self.way.value() + by * STEPS))

    def _show(self) -> None:
        scene = self.view.scene
        if scene is None:
            return
        gone = scene.way.gone(self.way.value() / STEPS)
        self.view.gone = self.side.gone = gone
        self.view.look = scene.centre(self.view.width(), self.view.height(), gone, self.view.look)[3]
        self.counter.setText(f"{years(gone)} light years flown")
        self.view.update()
        self.side.update()

    # ---- saving --------------------------------------------------------------------------------
    def _save(self, kind: str) -> None:
        scene, name = self.view.scene, self.name
        if scene is None:
            return
        suffix = ".gif" if kind == GIF else ".mp4"
        stem = f"{Path(self.opened.picture.exposure.name).stem} fly through{' upright' if kind == UPRIGHT else ''}"
        path = exports.ask_path(self, "Save the flight", stem, suffix, "Moving picture" if kind == GIF else "Video", "flight.folder", exports.pictures_dir())
        if path is None:
            return
        self._stop()
        self.saved.working("Saving the flight")
        self.save.setEnabled(False)

        def check() -> None:
            if self._closed or self.state._stop:
                raise Cancelled

        def done(show: Callable[[Any], None], result: Any) -> None:
            self.save.setEnabled(True)
            show(result)

        run(self, lambda: write(scene, name, kind, path, check, self.percent.emit), lambda out: done(self.saved.saved, out), lambda exc: done(self.saved.failed, exc))


def write(scene: Scene, name: str, kind: str, path: Path, check: Callable[[], None], step: Callable[[int], None]) -> Path:
    w, h, fps = SIZES[kind]
    made = frames(scene, name, kind, check, step)
    if kind == GIF:
        from ..reporting.gif import write_gif

        return write_gif([f[..., 2::-1].copy() for f in made], path, 1000 // fps)
    from ..reporting.mp4 import write_mp4

    write_mp4(made, path, w, h, fps)
    return path


def prepare(o: Any, client: Any, target: ds.Thing | None, check: Callable[[], None]) -> Layers:
    """Ask for the stars of the field (the page has mostly done so already) and take the picture apart."""
    from ..catalogues.services import parse_vizier_tsv
    from ..imaging import flight

    p, d = o.picture, o.display
    rows = client.fetch(ds.STARS.service, ds.star_question(*p.field()), parse_vizier_tsv).payload
    check()
    ra, dec, far, mag = flight.rows_to_arrays(rows)
    x, y = p.to_pixels(ra, dec)
    use = np.isfinite(x)
    if target is not None and target.size:
        # Gaia also lists bright knots of nebulae and galaxies. Without a distance they stay part of the object.
        inside = np.hypot(x - target.x, y - target.y) < target.size * 30 / p.scale
        use &= ~(inside & ~np.isfinite(far))
    a, b = d.from_raw(x[use], y[use])
    shown = d.data if d.data.ndim == 3 else np.repeat(d.data[..., None], 3, 2)
    typical = o.lights.typical if o.lights is not None else math.nan
    width = max(1.5, typical / d.scale) if typical == typical else 2.5
    return flight.take_apart(shown, np.column_stack([a, b]), far[use], mag[use], width, check)
