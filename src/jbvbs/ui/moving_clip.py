"""A found asteroid moving across the stars: shown beside its evidence, and saved as a GIF with its name and speed."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QCheckBox, QLabel, QWidget

from ..core import paths
from ..core.models import Candidate, Exposure
from ..reporting import text as tx
from . import exports, kit, names, theme
from . import format as fmt
from .background import Latest, run
from .context import AppContext
from .widgets import button, column, label, row

if TYPE_CHECKING:
    from ..imaging.moving_clip import Clip

EACH_MS = 200
SHOWN = 320  # screen pixels


def can_move(c: Candidate) -> bool:
    return len({s.jd_utc_mid for s in c.sightings if None not in (s.x, s.y, s.jd_utc_mid)}) >= 3


def speed_of(c: Candidate) -> str:
    m = next((m for m in c.measurements if m.name == "Speed" and not fmt.missing(m.value)), None)
    return f"{fmt.number(m.value, 3)} {m.unit}" if m else ""


def headline(c: Candidate) -> str:
    """The name only if the catalogue check found exactly one known object there; never more certain than that."""
    name = names.asteroid_name(c)
    return ", ".join(t for t in (f"{name} (possible match)" if name else "Possible moving object", speed_of(c)) if t)


def drawn(clip: Clip, title: str, circle: bool) -> list[np.ndarray]:
    """The pictures as they are shown and saved: uint8 (h, w, 3). For any thread."""
    out = []
    for grey, (x, y), jd in zip(clip.pictures, clip.places, clip.times, strict=True):
        h, w = grey.shape
        data = np.ascontiguousarray(np.dstack([grey] * 3))
        image = QImage(data.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        p = QPainter(image)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        if circle:
            p.setPen(QPen(QColor(theme.FOCUS), 1.5))
            p.drawEllipse(QPointF(x + 0.5, y + 0.5), 13, 13)
        low = f"{fmt.date_time(tx.jd_to_iso(jd))} UTC" + (f", {clip.added} exposures averaged" if clip.added > 1 else "")
        for text, size, bottom in ((title, 15, False), (low, 12, True)):
            font = theme.ui_font(size)
            font.setPixelSize(size)
            p.setFont(font)
            while size > 7 and p.fontMetrics().horizontalAdvance(text) + 1.2 * size > w - 12:
                size -= 1
                font.setPixelSize(size)
                p.setFont(font)
            box = QRectF(6, 6, p.fontMetrics().horizontalAdvance(text) + 1.2 * size, 1.7 * size)
            if bottom:
                box.moveTop(h - box.height() - 6)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(box, 4, 4)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QColor("white"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        p.end()
        rows = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())
        out.append(rows[:, : 3 * w].reshape(h, w, 3).copy())
    return out


class MovingClip(QWidget):
    """Reads nothing until the button is pressed: every exposure of the night has to be opened."""

    def __init__(self, ctx: AppContext, c: Candidate, exposures: dict[int, Exposure], kept: dict[int, Clip]) -> None:
        super().__init__()
        self.ctx, self.candidate, self._exposures, self._kept = ctx, c, list(exposures.values()), kept
        self._frames: list[np.ndarray] = []
        self._pixmaps: list[QPixmap] = []
        self._at = 0
        self._task = Latest(self)
        self.start = button("Show it moving", self.load, tip="Plays the exposures one after the other with the stars held still. You can save it as a GIF.")
        self.note = label(role="faint", wrap=True)
        self.picture = QLabel()
        self.picture.setFixedSize(SHOWN, SHOWN)
        self.picture.setAccessibleName("The object moving across the stars")
        self.circle = QCheckBox("Circle around it")
        self.circle.setChecked(bool(kit.recall("moving.circle", True)))
        self.circle.toggled.connect(self._circle_changed)
        self.save = button("Save as GIF", self._save)
        self.saved = exports.SavedNote()
        self.player = QWidget()
        self.player.setLayout(column(self.picture, row(self.circle, self.save, None, spacing=theme.S4)))
        self.player.hide()
        self.setLayout(column(row(self.start, None), self.player, self.note, self.saved, spacing=theme.S2))
        self.note.hide()
        self._timer = QTimer(self, interval=EACH_MS)
        self._timer.timeout.connect(self._next)
        if c.id in kept:
            self._show(kept[c.id])

    def _say(self, text: str) -> None:
        self.note.setText(text)
        self.note.setVisible(bool(text))

    def load(self) -> None:
        self.start.setEnabled(False)
        self._say("Reading the exposures. A long night takes a minute or so.")
        exposures, sightings, limit = self._exposures, self.candidate.sightings, self.ctx.settings.cache_limit_gb

        def work(wanted: Any) -> Clip | None:
            from ..imaging import moving_clip
            from ..imaging.products import saved_alignment

            aligned = saved_alignment(paths.cache_dir(), limit, exposures, {s.exposure_id for s in sightings})
            if len(aligned) > 1:  # the frames in between as well, from the same alignment
                times = sorted(s.jd_utc_mid for s in sightings if s.jd_utc_mid is not None)
                between = {e.id for e in exposures if e.id is not None and e.jd_utc_mid is not None and times[0] <= e.jd_utc_mid <= times[-1]}
                aligned = saved_alignment(paths.cache_dir(), limit, exposures, between | set(aligned))
            return moving_clip.make(exposures, sightings, aligned, wanted)

        self._task.run(work, self._show, self._failed)

    def _failed(self, exc: Exception) -> None:
        self.start.setEnabled(True)
        self._say(str(exc))

    def _show(self, clip: Clip | None) -> None:
        if clip is None:
            return
        self._kept.clear()  # one at a time: they are large
        self._kept[self.candidate.id or -1] = clip
        self.start.hide()
        text = f"{len(clip.pictures)} pictures, the same brightness scale for all. Hot pixels are filled in from their neighbours, everything else is as measured."
        if clip.added > 1:
            text += f" Each is the average of {clip.added} exposures, because one alone hardly shows it. Neighbouring pictures share exposures."
        if clip.left_out:
            text += f" {fmt.count(clip.left_out, 'exposure')} could not be used."
        self._say(text)
        self.player.show()
        self._draw()
        self._timer.start()

    def _draw(self) -> None:
        clip = self._kept[self.candidate.id or -1]
        self._frames = drawn(clip, headline(self.candidate), self.circle.isChecked())
        ratio = self.devicePixelRatioF()
        side = round(SHOWN * ratio)
        self._pixmaps = []
        for f in self._frames:
            h, w = f.shape[:2]
            pixmap = QPixmap.fromImage(QImage(f.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())
            pixmap = pixmap.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            pixmap.setDevicePixelRatio(ratio)
            self._pixmaps.append(pixmap)
        self._at %= len(self._pixmaps)
        self.picture.setPixmap(self._pixmaps[self._at])

    def _next(self) -> None:
        if self.isVisible() and self._pixmaps:
            self._at = (self._at + 1) % len(self._pixmaps)
            self.picture.setPixmap(self._pixmaps[self._at])

    def _circle_changed(self, on: bool) -> None:
        kit.remember("moving.circle", on)
        self._draw()

    def _save(self) -> None:
        frames: Sequence[np.ndarray] = self._frames
        name = f"{names.asteroid_name(self.candidate) or 'Moving object'} moving"
        path = exports.ask_path(self, "Save as GIF", name, ".gif", "Moving picture", "moving.folder", exports.pictures_dir())
        if path is None:
            return
        self.saved.working(f"Saving {path.name}")

        def work() -> Path:
            from ..reporting.gif import write_gif

            return write_gif(frames, path, EACH_MS)

        run(self, work, self.saved.saved, self.saved.failed)
