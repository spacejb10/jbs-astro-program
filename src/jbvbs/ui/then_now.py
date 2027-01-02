"""Then and now: the user's picture and a photographic plate of the same place from the 1950s, to slide or blink between."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QDate, QLocale, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QCheckBox, QDateEdit, QDialog, QSizePolicy, QSlider, QWidget

from ..catalogues import deepsky as ds
from ..catalogues import survey
from ..catalogues.client import CatalogueError, OfflineMiss
from ..core.errors import Cancelled, JbvbsError
from . import exports, kit, theme
from .background import Latest, run
from .choices import Choice, Segments
from .deep_sky_state import DeepSky
from .palettes import PLANETS
from .widgets import button, column, confirm, label, row, tool

SLIDE, BLINK = "slide", "blink"
GREY, COLOUR = "grey", "colour"
CREDIT = "Old picture: Digitized Sky Survey, STScI. Palomar Observatory Sky Survey, National Geographic Society and Caltech."
SHORT_CREDIT = "Old picture: Digitized Sky Survey, STScI"
GIF, PNG = "gif", "png"
SIDES = {GIF: (900, 1600), PNG: (1200, 3000)}  # px, the longer side of what is saved, at least and at most
SENT = (
    "The old picture comes from the archive of the Digitized Sky Survey. For this, the place in the sky at the centre of your image is sent, "
    "rounded to 0.01 degrees, and how wide the field is. Your image is never sent."
)
MARKING = "thennow.moved"
DATES = "thennow.dates"  # typed by the user, by the content of the picture
FILE_DATE = "No date of observation is stored in it. This is the date of the file, perhaps the day you processed it: change it if it is wrong."
NO_DATE = "No date was found in the file. Choose it here."
MARK = QColor(PLANETS["MOVED"])
MOST_MARKS = 60
NO_BLUE = "There is no plate in blue light from the same time for this place, so the old picture stays black and white."


def pixmap(a: np.ndarray) -> QPixmap:
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    kind = QImage.Format.Format_Grayscale8 if a.ndim == 2 else QImage.Format.Format_RGB888
    return QPixmap.fromImage(QImage(a.data, w, h, a.strides[0], kind))  # fromImage copies


def step_text(arcsec: float) -> str:
    return f"{arcsec:.0f}″" if arcsec >= 10 else f"{arcsec:.1f}″"  # the middle of a star on a plate is not known better


def draw_moved(p: QPainter, steps: list[tuple[QPointF, QPointF, str]], size: float) -> None:
    """A dotted ring where each star was, a full one where it is now. One ring around both if they are close together."""
    font = p.font()
    font.setPixelSize(max(9, round(1.4 * size)))
    p.setFont(font)
    for old, now, text in steps[:MOST_MARKS]:
        d = now - old
        long = float(np.hypot(d.x(), d.y()))
        for colour, width in ((QColor(0, 0, 0, 150), 0.38 * size), (MARK, 0.17 * size)):  # dark below, to be seen on bright nebulae
            pen = QPen(colour, width)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(pen)
            if long < 2.4 * size:
                p.drawEllipse((old + now) / 2, size + long / 2, size + long / 2)
                continue
            u = d / long
            p.drawEllipse(now, size, size)
            tip, side = now - u * size, QPointF(-u.y(), u.x())
            p.drawLine(old + u * size, tip)
            for s in (1, -1):
                p.drawLine(tip, tip - u * 0.7 * size + side * (0.45 * size * s))
            pen.setStyle(Qt.PenStyle.DotLine)
            p.setPen(pen)
            p.drawEllipse(old, size, size)
        at = QPointF(max(old.x(), now.x()) + 1.5 * size, now.y() + 0.5 * size) if long >= 2.4 * size else (old + now) / 2 + QPointF(1.4 * size + long / 2, 0.5 * size)
        for shift, colour in ((1, QColor("black")), (0, MARK)):
            p.setPen(colour)
            p.drawText(at + QPointF(shift, shift), text)


class CompareView(QWidget):
    """Two pictures of the same size in one place. Drag the line, drag the picture, zoom with the wheel."""

    flipped = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.now, self.then = QPixmap(), QPixmap()
        self.names = ("", "")
        self.sliding = True
        self.showing_then = False  # while blinking
        self.line = 0.5  # share of the width; the old picture is at its left
        self.zoom = 1.0  # 1: the whole picture
        self.middle = QPointF(0.5, 0.5)
        self.moved: list[tuple[QPointF, QPointF, str]] = []  # where stars were and are, in pixels of the pictures, and how far that is
        self._drag: tuple[str, QPointF, QPointF] | None = None
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("The old and the new picture. Left and right move the line, plus and minus zoom, Space changes the picture while blinking")

    def sizeHint(self) -> QSize:
        return QSize(1000, 620)

    def set_pictures(self, now: QPixmap, then: QPixmap, names: tuple[str, str]) -> None:
        self.now, self.then, self.names = now, then, names
        self.update()

    def look_at(self, x: float, y: float, share: float) -> None:
        """``x`` and ``y`` in the middle, as shares of the picture, with ``share`` of its width in view."""
        self.middle = QPointF(x, y)
        self.zoom = max(1.0, min(12.0, 1 / max(share, 0.01)))
        self._keep_inside()
        self.update()

    def _scale(self) -> float:
        if self.now.isNull():
            return 1.0
        return min(self.width() / self.now.width(), self.height() / self.now.height()) * self.zoom

    def place(self) -> QRectF:
        """Where the whole picture lies in the widget."""
        k = self._scale()
        w, h = self.now.width() * k, self.now.height() * k
        return QRectF(self.width() / 2 - self.middle.x() * w, self.height() / 2 - self.middle.y() * h, w, h)

    def in_view(self) -> QRectF:
        """The part of the pictures that can be seen, in their pixels."""
        r, k = self.place(), self._scale()
        seen = r.intersected(QRectF(self.rect()))
        return QRectF((seen.x() - r.x()) / k, (seen.y() - r.y()) / k, seen.width() / k, seen.height() / k)

    def _keep_inside(self) -> None:
        r = self.place()
        x, y = self.middle.x(), self.middle.y()
        half_w, half_h = self.width() / 2 / max(r.width(), 1), self.height() / 2 / max(r.height(), 1)
        self.middle = QPointF(0.5 if half_w >= 0.5 else min(1 - half_w, max(half_w, x)), 0.5 if half_h >= 0.5 else min(1 - half_h, max(half_h, y)))

    def zoom_by(self, factor: float, at: QPointF | None = None) -> None:
        at = at or QPointF(self.width() / 2, self.height() / 2)
        r = self.place()
        x, y = (at.x() - r.x()) / max(r.width(), 1), (at.y() - r.y()) / max(r.height(), 1)
        self.zoom = max(1.0, min(12.0, self.zoom * factor))
        r = self.place()
        self.middle = QPointF(x + (self.width() / 2 - at.x()) / max(r.width(), 1), y + (self.height() / 2 - at.y()) / max(r.height(), 1))
        self._keep_inside()
        self.update()

    def fit(self) -> None:
        self.zoom, self.middle = 1.0, QPointF(0.5, 0.5)
        self.update()

    def flip(self) -> None:
        self.showing_then = not self.showing_then
        self.flipped.emit(self.showing_then)
        self.update()

    # ---- hands ---------------------------------------------------------------------------------
    def _on_line(self, at: QPointF) -> bool:
        return self.sliding and abs(at.x() - self.line * self.width()) < 14

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = ("line" if self._on_line(event.position()) else "picture", event.position(), QPointF(self.middle))

    def mouseMoveEvent(self, event: Any) -> None:
        at = event.position()
        if self._drag is None:
            self.setCursor(Qt.CursorShape.SplitHCursor if self._on_line(at) else Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
            return
        what, start, middle = self._drag
        if what == "line":
            self.line = min(1.0, max(0.0, at.x() / max(1, self.width())))
        else:
            r, d = self.place(), at - start
            self.middle = QPointF(middle.x() - d.x() / max(r.width(), 1), middle.y() - d.y() / max(r.height(), 1))
            self._keep_inside()
        self.update()

    def mouseReleaseEvent(self, _event: Any) -> None:
        self._drag = None

    def wheelEvent(self, event: Any) -> None:
        self.zoom_by(1.2 if event.angleDelta().y() > 0 else 1 / 1.2, event.position())
        event.accept()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._keep_inside()

    def keyPressEvent(self, event: Any) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.sliding:
            self.line = min(1.0, max(0.0, self.line + (0.02 if key == Qt.Key.Key_Right else -0.02)))
            self.update()
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_by(1.2)
        elif key == Qt.Key.Key_Minus:
            self.zoom_by(1 / 1.2)
        elif key == Qt.Key.Key_Space and not self.sliding:
            self.flip()
        else:
            super().keyPressEvent(event)

    # ---- drawing -------------------------------------------------------------------------------
    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("black"))
        if self.now.isNull():
            p.end()
            return
        p.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing)
        r, whole = self.place(), QRectF(self.now.rect())
        cut = self.line * self.width() if self.sliding else self.width() if self.showing_then else 0.0
        for picture, left, right in ((self.then, 0.0, cut), (self.now, cut, float(self.width()))):
            if right > left:
                p.setClipRect(QRectF(left, 0, right - left, self.height()))
                p.drawPixmap(r, picture, whole)
        p.setClipping(False)
        if self.moved:
            k = self._scale()
            p.save()
            draw_moved(p, [(r.topLeft() + a * k, r.topLeft() + b * k, text) for a, b, text in self.moved], 9 + min(self.zoom, 12.0))
            p.restore()
        if self.sliding:
            p.setPen(QPen(QColor(0, 0, 0, 140), 4))
            p.drawLine(QPointF(cut, 0), QPointF(cut, self.height()))
            p.setPen(QPen(QColor("white"), 2))
            p.drawLine(QPointF(cut, 0), QPointF(cut, self.height()))
            p.setBrush(QColor("white"))
            p.drawEllipse(QPointF(cut, self.height() / 2), 7, 7)
        if self.sliding or self.showing_then:
            self._tag(p, self.names[0], left=True)
        if self.sliding or not self.showing_then:
            self._tag(p, self.names[1], left=False)
        p.end()

    def _tag(self, p: QPainter, text: str, left: bool) -> None:
        w = p.fontMetrics().horizontalAdvance(text) + 20
        box = QRectF(10 if left else self.width() - w - 10, 10, w, 26)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRoundedRect(box, 5, 5)
        p.setPen(QColor("white"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


def day_text(d: date | None) -> str:
    return f"{d.day} {d:%b %Y}" if d else "date not known"


def labelled(then: np.ndarray, now: np.ndarray, names: tuple[str, str], credit: str, moved: list[tuple[QPointF, QPointF, str]] | None = None) -> list[np.ndarray]:
    """The old and the new picture as they are saved, with a name in the corner and the source below. For any thread.

    ``moved``: stars to mark, in pixels of the two.
    """
    h, w = now.shape[:2]
    out = []
    for picture, name in zip((then, now), names, strict=True):
        rgb = np.ascontiguousarray(picture if picture.ndim == 3 else np.dstack([picture] * 3))
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        p = QPainter(image)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        if moved:
            p.setFont(theme.ui_font(12))
            draw_moved(p, moved, max(7.0, max(w, h) / 100))
        for text, size, low in ((name, max(16, h // 22), False), (credit, max(10, h // 55), True)):
            font = theme.ui_font(size)
            font.setPixelSize(size)
            p.setFont(font)
            while size > 7 and p.fontMetrics().horizontalAdvance(text) + 1.6 * size > w - 12:  # a narrow picture
                size -= 1
                font.setPixelSize(size)
                p.setFont(font)
            box = QRectF(6, 0, p.fontMetrics().horizontalAdvance(text) + 1.2 * size, 1.7 * size)
            box.moveTop(h - box.height() - 6 if low else 6)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(box, 4, 4)
            p.setPen(QColor("white"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        p.end()
        rows = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())
        out.append(rows[:, : 3 * w].reshape(h, w, 3).copy())
    return out


def when(text: str | None) -> date | None:
    try:
        return date.fromisoformat((text or "")[:10])
    except ValueError:
        return None


def date_taken(picture: Any) -> tuple[date | None, bool]:
    """When the picture was taken, and whether that is only the date of the file.

    The date of observation in the file comes first, then the one a camera writes into its photos. Without either, the
    oldest date the file itself carries: it may well be the day the picture was processed.
    """
    e = picture.exposure
    if d := when(e.date_obs):
        return d, False
    if d := _camera_date(picture.path):
        return d, False
    made = [d] if (d := when(str(e.header.get("DATE") or ""))) else []
    try:
        s = picture.path.stat()
        made += [datetime.fromtimestamp(t).date() for t in (s.st_mtime, getattr(s, "st_birthtime", s.st_mtime)) if t > 0]
    except OSError:
        pass
    return min((d for d in made if d.year > 1980), default=None), True  # 1980: what a clock without a battery says


def _camera_date(path: Path) -> date | None:
    from PIL import Image

    if path.suffix.lower() not in (".jpg", ".jpeg", ".tif", ".tiff", ".png"):
        return None
    try:
        with Image.open(path) as im:
            text = im.getexif().get_ifd(0x8769).get(0x9003)  # DateTimeOriginal
    except Exception:  # whatever is wrong with these entries, the picture itself could be opened
        return None
    return when(str(text or "").replace(":", "-", 2))


class ThenNowDialog(QDialog):
    def __init__(self, parent: QWidget | None, state: DeepSky, turn_on: Callable[[], None]):
        super().__init__(parent)
        assert state.now is not None and state.now.picture.wcs is not None
        self.state, self.opened, self._turn_on = state, state.now, turn_on
        self.setWindowTitle("Then and now")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1040, 760)
        self._pair: Any = None
        self._asked_blue = False  # whether a blue plate was looked for, found or not
        self._problem: str | None = None  # why there is no colour
        self._latest, self._finding = Latest(self), Latest(self)
        self._movers: list[survey.Mover] | None = None  # stars of the field that move; None: not known
        self._no_movers = ""  # why
        self._found: list[Any] = []  # those seen to have moved
        self._shown = -1  # the one looked at
        self.view = CompareView()
        self.mode = Choice("How to compare", ((SLIDE, "Slide"), (BLINK, "Blink")), "thennow.mode")
        self.mode.changed.connect(self._mode_changed)
        self.colour = Choice("Colour of the old picture", ((GREY, "Black and white"), (COLOUR, "Colour")), "thennow.colour")
        self.colour.changed.connect(self._colour_changed)
        self.speed = QSlider(Qt.Orientation.Horizontal)
        self.speed.setRange(2, 20)  # changes in ten seconds
        self.speed.setValue(10)
        self.speed.setAccessibleName("Speed of the blinking")
        self.speed.setMaximumWidth(120)
        self.speed.valueChanged.connect(lambda v: self._timer.setInterval(10_000 // v))
        self.speed_row = QWidget()
        self.speed_row.setLayout(row(label("Speed", "dim"), self.speed, spacing=theme.S2))
        self.light = QSlider(Qt.Orientation.Horizontal)
        self.light.setRange(0, 100)
        self.light.setValue(35)
        self.light.setAccessibleName("Brightness of the old picture")
        self.light.setMaximumWidth(150)
        self.light.valueChanged.connect(self._redraw)
        self.tools = QWidget()
        self.tools.setLayout(row(
            Segments(self.mode), self.speed_row, label("Old picture", "dim"), Segments(self.colour), label("Brightness", "dim"), self.light, None, tool("zoom-out", "Zoom out", lambda: self.view.zoom_by(0.8)),
            tool("fit", "Show everything", self.view.fit), tool("zoom-in", "Zoom in", lambda: self.view.zoom_by(1.25)), spacing=theme.S2))  # fmt: skip
        self.taken = QDateEdit()
        self.taken.setLocale(QLocale(QLocale.Language.English, QLocale.Country.UnitedKingdom))
        self.taken.setDisplayFormat("d MMM yyyy")
        self.taken.setCalendarPopup(True)
        self.taken.setDateRange(QDate(1840, 1, 1), QDate.currentDate())
        self.taken.setAccessibleName("Date your picture was taken")
        self.taken.setToolTip("Type the date, or choose it from the calendar. It is written on what you save. Your file is not changed")
        self.taken_note = label(role="dim", wrap=True)
        self._first_date()
        self.taken.dateChanged.connect(self._date_changed)
        self.dates = QWidget()
        self.dates.setLayout(row(label("Your picture was taken on", "dim"), self.taken, self.taken_note, spacing=theme.S2))
        self.dates.layout().setStretch(2, 1)
        self.marking = QCheckBox("Mark stars that moved")
        self.marking.setToolTip("A dotted ring where the star was, a full ring where it is now")
        self.marking.setChecked(kit.recall(MARKING) is not False)
        self.marking.toggled.connect(self._marking_changed)
        self.next_star = button("Show the next one", self._next_star, "quiet", tip="Zooms in on each star that moved, the largest step first")
        self.moved_note = label(role="dim", wrap=True)
        self.stars = QWidget()
        self.stars.setLayout(row(self.marking, self.next_star, self.moved_note, spacing=theme.S2))
        self.stars.layout().setStretch(2, 1)
        self.message = kit.Banner()
        self.waiting = label(role="dim", wrap=True)
        self.waiting.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.about = label(role="dim", wrap=True)
        self.credit = label(CREDIT, "faint", wrap=True)
        self.save = kit.menu_button("Save", ["The part you see now, with both dates", ("Moving picture that blinks (GIF)...", lambda: self._save(GIF)),
                                             ("Two pictures in full colour (PNG)...", lambda: self._save(PNG))], icon="export",
                                    tip="Save the two as a GIF that blinks at the speed set under Blink, or as single pictures")  # fmt: skip
        self.saved = exports.SavedNote()
        foot = row(self.credit, None, self.save, button("Close", self.accept), spacing=theme.S3)
        foot.setStretch(0, 1)
        lay = column(self.message, self.tools, self.dates, self.stars, self.waiting, self.view, self.about, self.saved, foot,
                     spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S4, theme.S3))  # fmt: skip
        lay.setStretch(5, 1)
        lay.setStretch(4, 1)  # while there is no picture, so that the message above it stays small
        self.setLayout(lay)
        self._timer = QTimer(self, interval=1000)
        self._timer.timeout.connect(self.view.flip)
        self.message.hide()
        self._ready(False)
        self.load()

    def showEvent(self, event: Any) -> None:
        theme.tint_title_bar(self)
        super().showEvent(event)

    def done(self, result: int) -> None:
        self._timer.stop()
        self._latest.run(lambda _wanted: None, lambda _none: None)  # a transfer that still runs is given up
        self._finding.cancel()
        super().done(result)

    def _ready(self, on: bool) -> None:
        for w in (self.view, self.tools, self.dates, self.stars, self.about, self.credit, self.save):
            w.setVisible(on)
        self.waiting.setVisible(not on)
        if on:
            self._mode_changed()

    # ---- fetching ------------------------------------------------------------------------------
    def load(self) -> None:
        from ..imaging import thennow, visible

        self.message.hide()
        self.waiting.setText("Fetching a picture of this place from the old sky survey. The first time this can take a minute.")
        o, state, colour = self.opened, self.state, self.colour.key == COLOUR

        def work(wanted: Callable[[], bool]) -> tuple[Any, survey.Plate, str | None]:
            from ..ingest.pictures import green

            def check() -> None:
                if not wanted():
                    raise Cancelled

            p = o.picture
            part, side = thennow.window(p.shape, p.scale, survey.WIDEST)
            ra, dec = p.to_sky((part.x0 + part.x1) / 2, (part.y0 + part.y1) / 2)
            plate = survey.oldest(state.client(check), ra, dec, side)
            blue, problem = None, None
            if colour:
                try:
                    blue = survey.blue_of(state.client(check), plate, ra, dec, side)
                    problem = None if blue else NO_BLUE
                except CatalogueError as exc:
                    problem = f"The old picture stays black and white, because its blue plate could not be fetched. {exc}"
            check()
            if o.lights is None:
                o.lights = visible.detect(green(p), 2 if p.bayer else 1)
            return thennow.lay_over(p, o.lights, part, plate.data, plate.wcs, (blue.data, blue.wcs) if blue else None), plate, problem

        self._asked_blue = colour
        self._latest.run(work, lambda got: self._have(*got), self._failed)

    def _colour_changed(self) -> None:
        if self.colour.key == COLOUR and not self._asked_blue:
            self._ready(False)
            self.load()
            return
        self._explain()
        self._redraw()

    def _explain(self) -> None:
        """Why the picture is not in colour although that was chosen."""
        self.message.hide()
        if self._problem and self.colour.key == COLOUR:
            again = () if self._problem == NO_BLUE else (("Try again", self.load),)
            self.message.show_message("info" if self._problem == NO_BLUE else "warn", self._problem, *again)

    def _failed(self, exc: Exception) -> None:
        from ..imaging.thennow import NothingShared

        self.waiting.setText("")
        if isinstance(exc, OfflineMiss) and not self.state.online:
            self.message.show_message("info", SENT + " Online lookups are switched off.", ("Turn on lookups", self._allow), closable=False)
        elif isinstance(exc, NothingShared):
            self.message.show_message("info", survey.NO_PLATE, closable=False)
        else:
            text = str(exc) if isinstance(exc, JbvbsError) else "Something unexpected went wrong. The log file has the details."
            self.message.show_message("warn", text, ("Try again", self.load), closable=False)

    def _allow(self) -> None:
        self._turn_on()
        if self.state.online:
            self.load()

    # ---- showing -------------------------------------------------------------------------------
    def _have(self, pair: Any, plate: survey.Plate, problem: str | None) -> None:
        first = self._pair is None
        self._pair, self._plate, self._problem = pair, plate, problem
        self._explain()
        self._name_them()
        self._now = pixmap(pair.now)
        self._redraw()
        self._ready(True)
        if first:
            self._start_at()
        self._find_moved()

    def _first_date(self) -> None:
        """The date typed earlier for this picture, else what the file says."""
        kept = kit.recall(DATES)
        typed = when(kept.get(self.opened.picture.exposure.content_id)) if isinstance(kept, dict) else None
        self._mine, guess = (typed, False) if typed else date_taken(self.opened.picture)
        self.taken_note.setText(NO_DATE if self._mine is None else FILE_DATE if guess else "")
        if d := self._mine:
            self.taken.setDate(QDate(d.year, d.month, d.day))

    def _date_changed(self, d: QDate) -> None:
        self._mine = date(d.year(), d.month(), d.day())
        self.taken_note.setText("")
        kept = kit.recall(DATES)
        kit.remember(DATES, (kept if isinstance(kept, dict) else {}) | {self.opened.picture.exposure.content_id: self._mine.isoformat()})
        if self._pair is not None:
            self._name_them()
            self._redraw()
            self._find_moved()

    # ---- stars that moved ----------------------------------------------------------------------
    def _find_moved(self) -> None:
        self._found, self._shown = [], -1
        self._show_moved()
        pair, plate, p, lights, mine = self._pair, self._plate, self.opened.picture, self.opened.lights, self._mine
        if mine is None:
            self.moved_note.setText("Choose the date of your picture to find the stars that moved.")
            return
        if not pair.stars:
            self.moved_note.setText("The two could not be lined up by their stars, so a star that moved cannot be told from one that did not.")
            return
        self.moved_note.setText("Looking for stars that moved")
        state, known = self.state, self._movers

        def work(wanted: Callable[[], bool]) -> tuple[list[survey.Mover], list[Any]]:
            from ..imaging import moved

            def check() -> None:
                if not wanted():
                    raise Cancelled

            movers, part = known, pair.part
            if movers is None:
                ra, dec = p.to_sky((part.x0 + part.x1) / 2, (part.y0 + part.y1) / 2)
                side = min(survey.WIDEST, max(part.x1 - part.x0, part.y1 - part.y0) * p.scale / 60)
                movers = survey.movers(state.client(check), p.field(), ra, dec, side)
            _, wcs, fix = pair.plates[0]
            found = moved.find(p, lights, pair.seen, wcs, fix, pair.miss, movers, plate.taken, mine)
            return movers, [m for m in found if part.x0 <= m.now[0] < part.x1 and part.y0 <= m.now[1] < part.y1]

        self._finding.run(work, self._have_moved, self._no_moved)

    def _have_moved(self, got: tuple[list[survey.Mover], list[Any]]) -> None:
        self._movers, self._found = got
        n = len(self._found)
        if n:
            text = f"{n} {'star' if n == 1 else 'stars'} moved, {'' if n == 1 else 'the fastest '}by {step_text(self._found[0].arcsec)}. Found in both pictures, and it fits what Gaia measured."
        else:
            from ..imaging.moved import shortest

            text = f"No star was seen to move. Steps under {shortest(self._pair.miss):.0f}″ are lost in the blur of the old picture."
        self.moved_note.setText(text)
        self._show_moved()

    def _no_moved(self, exc: Exception) -> None:
        if isinstance(exc, OfflineMiss):
            text = "To find the stars that moved, a list of stars is needed once. Online lookups are off."
        else:
            text = "Stars that moved could not be looked for. " + (str(exc) if isinstance(exc, JbvbsError) else "The log file has the details.")
        self.moved_note.setText(text)

    def _marking_changed(self, on: bool) -> None:
        kit.remember(MARKING, on)
        self._show_moved()

    def moved_marks(self) -> list[tuple[QPointF, QPointF, str]]:
        """In pixels of the pair on the screen."""
        if not self._found or not self.marking.isChecked():
            return []
        part, k = self._pair.part, self._pair.arcsec / self.opened.picture.scale

        def at(xy: tuple[float, float]) -> QPointF:
            return QPointF((xy[0] - part.x0 + 0.5) / k, (xy[1] - part.y0 + 0.5) / k)

        return [(at(m.old), at(m.now), step_text(m.arcsec)) for m in self._found]

    def _show_moved(self) -> None:
        self.next_star.setVisible(bool(self._found))
        self.view.moved = self.moved_marks()
        self.view.update()

    def _next_star(self) -> None:
        if not self._found:
            return
        self._shown = (self._shown + 1) % len(self._found)
        self.marking.setChecked(True)
        m, (old, now, _) = self._found[self._shown], self.view.moved[self._shown]
        w, h = self.view.now.width(), self.view.now.height()
        middle = (old + now) / 2
        self.view.look_at(middle.x() / w, middle.y() / h, max(4 * m.arcsec, 150) / self._pair.arcsec / w)
        self.moved_note.setText(f"Star {self._shown + 1} of {len(self._found)}, magnitude {m.star.mag:.1f}: moved {step_text(m.arcsec)} since {self._plate.taken.year}, "
                                f"measured in the two pictures. Gaia's speed gives {step_text(m.expected)}.")  # fmt: skip

    def _name_them(self) -> None:
        self._names = (f"{self._plate.taken.year}", f"Yours, {self._mine.year}" if self._mine else "Yours")

    def _describe(self) -> None:
        pair, plate = self._pair, self._plate
        mine = self._mine
        text = f"The old picture is a photographic plate from {plate.taken.day} {plate.taken:%B %Y}"
        text += f", {mine.year - plate.taken.year} years before yours. " if mine and mine.year > plate.taken.year else ". "
        text += ("The two are laid over each other by their stars, " f"{pair.stars} of them, which agree to about {pair.miss:.1f}″. " if pair.stars else
                 "Too few stars are in both to line them up exactly, so they may be a few arcseconds apart. ")  # fmt: skip
        if not pair.whole:
            text += "The old pictures are at most 1° wide, so only the middle of yours is shown. "
        if self.colour.key == COLOUR and pair.blue is not None:
            text += "Its colours come from two plates, one in red and one in blue light. Green was not photographed and is the mean of the two. "
            taken = "It was taken"
        else:
            taken = f"It was taken in {'blue' if plate.version.endswith('_blue') else 'red'} light"
        self.about.setText(f"{text}{taken} with another telescope: things that look brighter or fainter need not have changed. Look for what moved or grew.")

    def _start_at(self) -> None:
        """Close to the chosen object, or to the largest nebula if it is small in the picture."""
        found = self.opened.found.things
        t = self.state.chosen or max((x for x in found if x.kind == ds.NEBULA and x.size), key=lambda x: x.size or 0, default=None)
        if t is None or not t.size or t.x != t.x:
            return
        from ..imaging import thennow

        p = self.opened.picture
        part, _ = thennow.window(p.shape, p.scale, survey.WIDEST)
        w, h = part.x1 - part.x0, part.y1 - part.y0
        share = t.size * 60 / p.scale / w * 2.2
        x, y = (t.x - part.x0) / w, (t.y - part.y0) / h
        if share < 0.7 and 0 < x < 1 and 0 < y < 1:
            self.view.look_at(x, y, max(share, 0.12))

    def _redraw(self) -> None:
        if self._pair is not None:
            from ..imaging.thennow import plate_picture

            old = plate_picture(self._pair, self.light.value() / 100, self.colour.key == COLOUR)
            self.view.set_pictures(self._now, pixmap(old), self._names)
            self._describe()

    def gif_names(self) -> tuple[str, str]:
        return f"Then, {day_text(self._plate.taken)}", f"Now, {day_text(self._mine)}"

    def _save(self, kind: str) -> None:
        # Taken before asking for a name, so that the file holds what was in view when the choice was made.
        seen, names, each = self.view.in_view(), self.gif_names(), self._timer.interval()
        pair, picture, light, colour = self._pair, self.opened.picture, self.light.value() / 100, self.colour.key == COLOUR
        marks = self.moved_marks()
        name = f"{Path(picture.exposure.name).stem} then and now"
        path = exports.ask_path(self, "Save as GIF" if kind == GIF else "Save as two pictures", name, f".{kind}", "Moving picture" if kind == GIF else "Pictures",
                                "thennow.folder", exports.pictures_dir())  # fmt: skip
        if path is None:
            return
        both = [path.with_name(f"{path.stem} - {which}.png") for which in ("then", "now")]
        if kind == PNG and any(b.exists() for b in both) and not confirm(self, "Replace the pictures?", f"{both[0].name} or {both[1].name} exists already.", "Replace", danger=True):
            return
        self.saved.working(f"Saving {path.name}")
        self.save.setEnabled(False)

        def work() -> Path:
            from ..imaging import thennow
            from ..reporting.gif import write_gif, write_pictures

            sharp = thennow.detail(picture, pair, (seen.left(), seen.top(), seen.right(), seen.bottom()), SIDES[kind])
            kx, ky = sharp.now.shape[1] / seen.width(), sharp.now.shape[0] / seen.height()
            drawn = [(QPointF((a.x() - seen.x()) * kx, (a.y() - seen.y()) * ky), QPointF((b.x() - seen.x()) * kx, (b.y() - seen.y()) * ky), t) for a, b, t in marks]
            frames = labelled(thennow.plate_picture(sharp, light, colour), sharp.now, names, SHORT_CREDIT, drawn)
            if kind == GIF:
                return write_gif(frames, path, each)
            write_pictures(frames, both)
            return both[1]

        def done(show: Callable[[Any], None], result: Any) -> None:
            self.save.setEnabled(True)
            show(result)

        run(self, work, lambda out: done(self.saved.saved, out), lambda exc: done(self.saved.failed, exc))

    def _mode_changed(self) -> None:
        self.view.sliding = self.mode.key == SLIDE
        self.speed_row.setVisible(not self.view.sliding)
        if self.view.sliding:
            self._timer.stop()
        else:
            self._timer.start()
        self.view.update()
