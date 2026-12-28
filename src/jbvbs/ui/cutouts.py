"""Small pieces of the original exposures around a candidate. Stored pixels, unless the user asks for colour."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import QLineF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QWidget

from ..core.models import Candidate, Category, Exposure, Sighting
from . import format as fmt
from . import kit, theme
from .background import Latest
from .context import AppContext
from .widgets import Scroll, clear_layout, column, label, row

MAX_CUTOUTS = 4  # each one means reading a whole exposure, which is slow and keeps the disk busy
SIDE = 120  # screen size: four of them fit beside the list on a small laptop
SIDE_ALONE = 208  # of a single one
SIDE_TRAIL, SIDE_TRAILS = 440, 260  # the largest width of one whole trail, and of each when there are several
TALL = 290  # the largest height of a trail, so that it is seen from end to end without scrolling
FINE = 900  # a longer piece is averaged down to about this many points
HALF, MAX_HALF = 32, 256  # raw pixels from the centre to the edge
_read_lock = threading.Lock()  # one exposure in memory at a time


@dataclass(slots=True)
class Cutout:
    name: str
    x: float
    y: float
    x0: int  # first column and row of the piece
    y0: int
    pixels: np.ndarray | None  # (h, w) or (3, h, w), stored ADU
    bayer: str | None = None
    problem: str = ""
    step: int = 1  # raw pixels averaged into one, along each side
    line: tuple[float, float, float, float] | None = None  # ends of a trail, raw pixels


def centre_and_half(s: Sighting) -> tuple[float, float, int] | None:
    """Where to cut, and how far, so that the recorded outline fits."""
    shape, x, y = s.shape or {}, s.x, s.y
    size = 0.0
    try:
        if shape.get("type") == "line":
            x1, y1, x2, y2 = (float(shape[k]) for k in ("x1", "y1", "x2", "y2"))
            size = 0.6 * math.hypot(x2 - x1, y2 - y1)
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
        elif shape.get("type") == "circle":
            size = 3 * float(shape["r"])
        elif shape.get("type") == "box":
            size = 0.75 * max(float(shape["w"]), float(shape["h"]))
    except (KeyError, TypeError, ValueError):
        size = 0.0
    if x is None or y is None:
        return None
    return x, y, int(min(MAX_HALF, max(HALF, math.ceil(size))))


def bounds(x: float, y: float, half: int, width: int, height: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) with the end excluded, cut off at the image border. Empty when it lies outside."""
    cx, cy = math.floor(x + 0.5), math.floor(y + 0.5)
    x0, y0 = max(0, cx - half), max(0, cy - half)
    return x0, y0, max(x0, min(width, cx + half + 1)), max(y0, min(height, cy + half + 1))


def line_of(s: Sighting) -> tuple[float, float, float, float] | None:
    shape = s.shape or {}
    if shape.get("type") != "line":
        return None
    try:
        x1, y1, x2, y2 = (float(shape[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return None
    return x1, y1, x2, y2


def window_of(s: Sighting, width: int, height: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the piece to show, with the end excluded. A trail is shown from end to end."""
    line = line_of(s)
    if line is None:
        place = centre_and_half(s)
        assert place is not None
        return bounds(*place, width, height)
    x1, y1, x2, y2 = line
    length = math.hypot(x2 - x1, y2 - y1)
    # Some sky all round, and never a sliver when the trail is level or upright.
    w, h = (max(abs(b - a) + 2 * max(HALF, 0.06 * length), 0.4 * length) / 2 for a, b in ((x1, x2), (y1, y2)))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0, y0 = max(0, math.floor(cx - w)), max(0, math.floor(cy - h))
    return x0, y0, max(x0, min(width, math.ceil(cx + w))), max(y0, min(height, math.ceil(cy + h)))


def averaged(piece: np.ndarray, bayer: str | None, x0: int, y0: int, step: int) -> np.ndarray:
    """Means over ``step`` x ``step`` raw pixels (even), of each colour on its own: (h, w), or (3, h, w) for colour."""
    if piece.ndim == 3:
        return np.stack([averaged(p, None, x0, y0, step) for p in piece])

    def mean(plane: np.ndarray, k: int) -> np.ndarray:
        h, w = plane.shape[0] // k, plane.shape[1] // k
        return plane[: h * k, : w * k].reshape(h, k, w, k).mean(axis=(1, 3), dtype=np.float32)

    if not bayer:
        return mean(piece, step)
    piece = piece[: piece.shape[0] // step * step, : piece.shape[1] // step * step]
    planes: dict[str, list[np.ndarray]] = {}
    for i, colour in enumerate(bayer):
        planes.setdefault(colour, []).append(mean(piece[(i // 2 - y0) % 2 :: 2, (i % 2 - x0) % 2 :: 2], step // 2))
    return np.stack([np.mean(planes[c], axis=0) for c in "RGB"])


def pick(sightings: Sequence[Sighting], n: int = MAX_CUTOUTS) -> list[Sighting]:
    """Evenly spread over the sightings with a position, always with the first and the last."""
    placed = [s for s in sightings if centre_and_half(s) is not None]
    if len(placed) <= n or n < 2:
        return placed[:n]
    return [placed[round(i * (len(placed) - 1) / (n - 1))] for i in range(n)]


def _planes(c: Cutout) -> list[tuple[str, np.ndarray]]:
    """The pixels of each colour. A mosaic stays a mosaic: its colours are only levelled separately."""
    assert c.pixels is not None
    if c.pixels.ndim == 3:
        return [(name, plane) for name, plane in zip("RGB", c.pixels, strict=False)]
    if not c.bayer:
        return [("L", c.pixels)]
    out = []
    for i, colour in enumerate(c.bayer):
        out.append((colour, c.pixels[(i // 2 - c.y0) % 2 :: 2, (i % 2 - c.x0) % 2 :: 2]))
    return out


def shared_levels(cuts: Sequence[Cutout]) -> tuple[dict[str, float], float]:
    """(black level of each colour, range from black to white), the same for every cut-out so they can be compared."""
    black: dict[str, float] = {}
    top: dict[str, float] = {}
    for c in cuts:
        for colour, plane in _planes(c) if c.pixels is not None else ():
            v = plane[np.isfinite(plane)].astype(float)
            if not v.size:
                continue
            middle = float(np.median(v))
            noise = 1.4826 * float(np.median(np.abs(v - middle)))
            black[colour] = min(black.get(colour, np.inf), middle - 2 * noise)
            top[colour] = max(top.get(colour, -np.inf), float(np.percentile(v, 99.7)))
    return black, max([top[k] - black[k] for k in black], default=1.0) or 1.0


def render(c: Cutout, black: dict[str, float], span: float, color: bool = False) -> np.ndarray:
    """8-bit picture, linear between the shared levels. ``color`` fills in the missing colours of a mosaic."""
    assert c.pixels is not None

    def scaled(plane: np.ndarray, colour: str) -> np.ndarray:
        v = (plane.astype(np.float32) - black.get(colour, 0.0)) / span
        return np.rint(np.clip(np.nan_to_num(v, nan=0.0), 0, 1) * 255).astype(np.uint8)

    if c.pixels.ndim == 3:
        rgb = np.stack([scaled(p, name) for name, p in _planes(c)], axis=-1)
        return rgb if color or c.step == 1 else np.rint(rgb.mean(axis=-1)).astype(np.uint8)
    if not c.bayer:
        return scaled(c.pixels, "L")
    if color:
        from ..imaging.display import fill_colours

        rgb = fill_colours(c.pixels, c.bayer, c.y0, c.x0)
        return np.stack([scaled(rgb[..., i], name) for i, name in enumerate("RGB")], axis=-1)
    out = np.zeros(c.pixels.shape, dtype=np.uint8)
    for i, colour in enumerate(c.bayer):
        where = np.s_[(i // 2 - c.y0) % 2 :: 2, (i % 2 - c.x0) % 2 :: 2]
        out[where] = scaled(c.pixels[where], colour)
    return out


def load(jobs: Sequence[tuple[Exposure, Sighting]], wanted: Callable[[], bool]) -> list[Cutout] | None:
    """Read the pieces one exposure after the other. None when nobody waits for them any more."""
    from ..core.errors import JbvbsError
    from ..ingest.reader import read_raw

    out = []
    for e, s in jobs:
        place = centre_and_half(s)
        assert place is not None
        x, y, _half = place
        with _read_lock:
            if not wanted():
                return None
            try:
                raw = read_raw(e)
                x0, y0, x1, y1 = window_of(s, raw.shape[-1], raw.shape[-2])
                bayer = e.bayer_pattern if raw.ndim == 2 else None
                step = max(1, max(x1 - x0, y1 - y0) // FINE)
                if step > 1:
                    step += step % 2  # whole cells of the colour pattern
                    piece = averaged(raw[..., y0:y1, x0:x1], bayer, x0, y0, step)
                    bayer = None
                else:
                    piece = raw[..., y0:y1, x0:x1].copy()
                del raw
            except (JbvbsError, OSError) as exc:
                out.append(Cutout(e.name, x, y, 0, 0, None, problem=str(exc)))
                continue
        if piece.size == 0:
            out.append(Cutout(e.name, x, y, x0, y0, None, problem="The position lies outside this image."))
        else:
            out.append(Cutout(e.name, x, y, x0, y0, piece, bayer, step=step, line=line_of(s)))
    return out


class Picture(QWidget):
    """One cut-out with small marks around the recorded position, or a thin line beside a trail."""

    BESIDE = 8  # screen pixels between a trail and its line

    def __init__(self, c: Cutout, picture: np.ndarray, side: int = SIDE, tall: int | None = None):
        super().__init__()
        h, w = picture.shape[:2]
        data = np.ascontiguousarray(picture)
        kind = QImage.Format.Format_RGB888 if data.ndim == 3 else QImage.Format.Format_Grayscale8
        self._pixmap = QPixmap.fromImage(QImage(data.data, w, h, data.strides[0], kind).copy())
        self._at = ((c.x - c.x0 + 0.5) / (w * c.step), (c.y - c.y0 + 0.5) / (h * c.step))
        self._cut, self.line_shown = c, c.line is not None
        self._k = min(side / w, (tall or side) / h)
        self.setFixedSize(QSize(max(1, round(w * self._k)), max(1, round(h * self._k))))
        self.setAccessibleName(f"Cut-out from {c.name}")

    def beside(self) -> tuple[float, float, float, float]:
        """Ends of the thin line on the screen: along the trail, a little to its side, so that it hides nothing of it."""
        assert self._cut.line is not None
        k, c = self._k / self._cut.step, self._cut
        x1, x2 = ((v - c.x0 + 0.5) * k for v in c.line[::2])
        y1, y2 = ((v - c.y0 + 0.5) * k for v in c.line[1::2])
        length = math.hypot(x2 - x1, y2 - y1) or 1.0
        dx, dy = self.BESIDE * (y2 - y1) / length, -self.BESIDE * (x2 - x1) / length
        middle = ((x1 + x2) / 2, (y1 + y2) / 2)
        if (middle[0] + dx - self.width() / 2) * dx + (middle[1] + dy - self.height() / 2) * dy > 0:
            dx, dy = -dx, -dy  # towards the middle of the picture, where there is room
        return x1 + dx, y1 + dy, x2 + dx, y2 + dy

    def show_line(self, on: bool) -> None:
        self.line_shown = on and self._cut.line is not None
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._k < 1)  # enlarged pixels stay square
        p.drawPixmap(QRectF(self.rect()), self._pixmap, QRectF(self._pixmap.rect()))
        if self._cut.line is not None:
            if self.line_shown:
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                p.setPen(QPen(QColor(theme.FOCUS), 1))
                p.drawLine(QLineF(*self.beside()))
            return
        x, y = self._at[0] * self.width(), self._at[1] * self.height()
        p.setPen(QPen(QColor(theme.FOCUS), 1.5))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p.drawLine(QRectF(x + 16 * dx, y + 16 * dy, 0, 0).topLeft(), QRectF(x + 26 * dx, y + 26 * dy, 0, 0).topLeft())


class CutoutStrip(QWidget):
    """Loads after a short rest on one candidate, so that moving through the list reads nothing."""

    def __init__(self, ctx: AppContext, limit: int = MAX_CUTOUTS, bare: bool = False, side: int = SIDE) -> None:
        """``bare``: only the picture, for a comparison."""
        super().__init__()
        self.ctx, self._limit, self._bare = ctx, limit, bare
        self._side = side
        self._cuts: list[Cutout] = []
        self.color = QCheckBox("Show in colour")
        self.color.setToolTip("Each sensor pixel measures one colour only. The other two are filled in from its neighbours.")
        self.color.setChecked(ctx.settings.color_close_ups)
        self.color.toggled.connect(ctx.set_color)
        self.color.hide()
        ctx.color_changed.connect(self._color_changed)
        self.beside = QCheckBox("Line beside the trail")
        self.beside.setToolTip("The thin line shows where the trail was found. It is drawn beside it, not on it.")
        self.beside.setChecked(bool(kit.recall("candidates.trail_line", True)))
        self.beside.toggled.connect(self._line_changed)
        self.beside.hide()
        self._task = Latest(self)
        self._jobs: list[tuple[Exposure, Sighting]] = []
        self.kept: dict[str, list[Cutout]] = {}  # the last result, shared by the view that rebuilds this strip
        self._key = ""
        self._particle = False
        self._wait = QTimer(self, singleShot=True, interval=450)
        self._wait.timeout.connect(self._start)
        self.note = label(role="faint", wrap=True)
        area = Scroll()
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setMinimumWidth(side)  # it scrolls sideways instead of making the whole column wider
        self._area = area
        self._line = QHBoxLayout(area.inner)
        self._line.setContentsMargins(0, 0, 0, 0)
        self._line.setSpacing(theme.S3)
        self.setLayout(column(area, row(self.beside, self.color, None, spacing=theme.S4), self.note, spacing=4))
        area.hide()

    def _color_changed(self, on: bool) -> None:
        self.color.setChecked(on)
        if self._cuts:
            clear_layout(self._line)
            self._show(self._cuts)

    def _line_changed(self, on: bool) -> None:
        kit.remember("candidates.trail_line", on)
        for p in self.findChildren(Picture):
            p.show_line(on)

    def show_candidate(self, c: Candidate, exposures: dict[int, Exposure]) -> None:
        self._task.cancel()
        clear_layout(self._line)
        self._area.hide()
        self.color.hide()
        self.beside.hide()
        self._cuts = []
        placed = [s for s in c.sightings if centre_and_half(s) is not None]
        self._jobs = [(exposures[s.exposure_id], s) for s in pick(placed, self._limit) if s.exposure_id in exposures]
        if not self._jobs:
            self._wait.stop()
            self.note.setText("There is no position to cut out." if not placed else "The exposures are no longer in this dataset.")
            return
        self._particle = c.category == Category.COSMIC_RAY
        self._key = repr([(e.content_id, e.path, s.x, s.y, s.shape) for e, s in self._jobs])
        if self._key in self.kept:
            self._show(self.kept[self._key])
            return
        self.note.setText(f"Reading {fmt.count(len(self._jobs), 'exposure')}")
        self._wait.start()

    def _start(self) -> None:
        jobs = list(self._jobs)
        self._task.run(lambda wanted: load(jobs, wanted), self._show, lambda exc: self.note.setText(f"The cut-outs could not be read. {exc}"))

    def _show(self, cuts: list[Cutout] | None) -> None:
        if cuts is None:
            return
        self.kept.clear()
        if all(c.pixels is not None for c in cuts):  # a file that could not be read is tried again next time
            self.kept[self._key] = cuts
        self._cuts = cuts
        mosaic = any(c.pixels is not None and (c.bayer or (c.step > 1 and c.pixels.ndim == 3)) for c in cuts)
        trail = any(c.pixels is not None and c.line is not None for c in cuts)
        self.beside.setVisible(trail and not self._bare)
        self.color.setVisible(mosaic and not self._bare)
        color = mosaic and self.color.isChecked()
        black, span = shared_levels(cuts)
        side = SIDE_ALONE if len(cuts) == 1 and not self._bare else self._side
        if trail and not self._bare:
            side = SIDE_TRAIL if len(cuts) == 1 else SIDE_TRAILS
        tallest = 0
        for c in cuts:
            if c.pixels is None:
                top: QWidget = label(c.problem, "missing", wrap=True)
                top.setFixedSize(side, side)
            else:
                top = Picture(c, render(c, black, span, color), side, min(side, TALL))
                top.show_line(self.beside.isChecked())
            tallest = max(tallest, top.height())
            if self._bare:
                top.setToolTip(c.name)
                self._line.addWidget(top)
                continue
            name = QLabel(self.fontMetrics().elidedText(c.name, Qt.TextElideMode.ElideMiddle, side))
            name.setTextFormat(Qt.TextFormat.PlainText)
            name.setToolTip(c.name)
            size = f"{c.pixels.shape[-1] * c.step:,} x {c.pixels.shape[-2] * c.step:,} raw px" if c.pixels is not None else ""
            self._line.addLayout(column(top, name, label(size, "faint"), None, spacing=2))
        self._line.addStretch(1)
        self._area.setFixedHeight(tallest + (4 if self._bare else 52))
        self._area.show()
        if black:
            levels = ", ".join(f"{k + ' ' if k != 'L' else ''}{fmt.number(round(v, 1), 5)}" for k, v in black.items())
            text = "Colour filled in from neighbouring pixels." if color else "Original pixels."
            if (step := max(c.step for c in cuts)) > 1:
                text = f"Each point is the mean of {step} x {step} pixels, so that the whole trail fits."
            if color and self._particle:
                text += " A particle has no colour of its own: it takes that of the filters over the pixels it hit."
            self.note.setText(text)
            self.note.setToolTip(
                f"Linear, the same levels for every cut-out: black at {levels} ADU, white {fmt.number(round(span, 1), 5)} ADU above it. "
                "The marks show the recorded position. Row 0 of the file is at the top."
            )
            self.note.setVisible(not self._bare)
        else:
            self.note.setText("None of the exposures could be read.")
            self.note.show()
