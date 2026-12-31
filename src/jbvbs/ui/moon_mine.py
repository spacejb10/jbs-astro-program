"""Lunar page, "My photo": names on the user's own picture of the Moon, and heights from the shadows in it."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QCheckBox, QFileDialog, QSizePolicy, QWidget

from ..core.errors import JbvbsError
from ..lunar import photo, places, relief
from . import kit, theme
from .background import Latest
from .context import AppContext
from .moon_view import MoonView
from .palettes import PLANETS
from .planetary import PictureScroll, Site, site_of
from .rows import RowColumn, RowsModel
from .sky_events import UTC_TIME, when_text
from .sun_mine import FILES, colours, date_in_name
from .widgets import button, column, label, make_table, row

FOLDER = "lunar.mine.folder"
SHARP = 4096  # pixels of the longer side kept for the screen
NEEDS_MOON = "Open a photo of the Moon. The whole Moon or a part of it will do, as long as some of its round edge is in the picture."
BEFORE = 15  # days before and after the file's date in which a moment is looked for that fits better


@dataclass(slots=True)
class Stamp:
    """When the file says that the photo was taken, JD in UTC. It may be in any time zone."""

    low: float
    high: float
    words: str
    guess: bool  # only the date of the file


@dataclass(slots=True)
class Mine:
    path: Path
    image: QImage
    width: int
    height: int
    fit: photo.Fit
    shadows: list[photo.Shadow]
    stamp: Stamp | None
    claimed: photo.Moment | None  # the best moment within what the file says
    better: photo.Moment | None  # one that fits, if the claimed one does not


def julian(d: date) -> float:
    return d.toordinal() + 1721424.5


def stamp_of(name: str, observed: str | None, other: date | None, guess: bool) -> Stamp | None:
    """The time in the header first, then the one in the name, such as 2024-05-09-1012_3-Moon.png, then any other date."""
    m = re.match(r"(\d{4}-\d\d-\d\d)[T ](\d\d):(\d\d)", observed or "")
    if m is None and (d := date_in_name(name)) is not None:
        after = re.search(rf"{d:%Y}[-_.]?{d:%m}[-_.]?{d:%d}[-_ T.]([01]\d|2[0-3])[-_.:h]?([0-5]\d)(?!\d)", name)
        day, clock = d, (int(after[1]), int(after[2])) if after else None
        guess = False
    elif m is not None:
        day, clock, guess = date.fromisoformat(m[1]), (int(m[2]), int(m[3])), False
    elif other is not None:
        day, clock = other, None
    else:
        return None
    words = f"{day.day} {day:%B %Y}"
    jd, zone = julian(day), 0.6
    if clock is None:
        return Stamp(jd - zone, jd + 1 + zone, words, guess)
    jd += clock[0] / 24 + clock[1] / 1440
    return Stamp(jd - zone, jd + zone, f"{words}, {clock[0]:02d}:{clock[1]:02d}", guess)


def for_screen(a: np.ndarray) -> QImage:
    k = max(1, -(-max(a.shape[:2]) // SHARP))
    cut = a[::k, ::k].astype(np.float32)
    if cut.ndim == 2:
        cut = np.repeat(cut[..., None], 3, axis=2)
    cut = np.nan_to_num(cut[..., :3])
    if a.dtype == np.uint8:
        top = 255.0  # finished by its maker
    else:
        few = cut[::4, ::4].max(axis=2)
        lit = few[few > 0.1 * few.max()]  # without the black sky, however much there is of it
        top = float(np.percentile(lit, 99.5)) if len(lit) else 1.0
    out = np.ascontiguousarray(np.clip(cut / top * 255, 0, 255).astype(np.uint8))
    return QImage(out.data, out.shape[1], out.shape[0], 3 * out.shape[1], QImage.Format.Format_RGB888).copy()


def read_picture(path: str, site: Site | None) -> Mine:
    """Takes some twenty seconds, so call it from a worker."""
    from ..ingest.pictures import open_picture
    from .then_now import date_taken

    p = open_picture(path)
    a = colours(p.raw, p.bayer)
    grey = photo.grey(a)
    ground = relief.load(1)
    fit = photo.find(grey, ground)
    stamp = stamp_of(p.path.name, p.exposure.date_obs, *date_taken(p))
    claimed = better = None
    if stamp is not None:
        claimed = photo.moment(fit, stamp.low, stamp.high, site)
        if not claimed.fits and fit.sun_sure:
            m = photo.moment(fit, stamp.low - BEFORE, stamp.high + BEFORE, site)
            better = m if m.fits else None
    shadows: list[photo.Shadow] = []
    if fit.sun_sure:
        right = claimed if claimed is not None and claimed.fits else better
        if right is not None:  # the picture tells how far the Sun had turned, the moment tells how far north it stood
            fit = photo.with_sun(grey, replace(fit, light=replace(fit.light, sun_lat=photo.sun_latitude(right.jd))), ground)
        shadows = [s for s in photo.shadows(grey, fit, ground) if s.error < 0.4 * s.metres]
    return Mine(p.path, for_screen(a), a.shape[1], a.shape[0], fit, shadows, stamp, claimed, better)


def round_metres(m: float) -> str:
    return f"{round(m, -2):,.0f} m"


class MyMoonPicture(MoonView):
    """The user's picture as it was taken. Zoom, drag, names and clicks are those of the big Moon."""

    def __init__(self) -> None:
        super().__init__("Your picture of the Moon with names")
        self.mine: Mine | None = None
        self.picture: QPixmap | None = None
        self.wait = NEEDS_MOON
        self.shadow: photo.Shadow | None = None

    def show_picture(self, mine: Mine | None, wait: str = NEEDS_MOON) -> None:
        self.mine, self.wait, self.shadow, self.chosen = mine, wait, None, None
        self.picture = QPixmap.fromImage(mine.image) if mine else None
        if mine is not None:
            self.light, self.up = mine.fit.light, mine.fit.turn
            self.sx, self.sy = (-1 if mine.fit.mirrored else 1), 1
            self.closest = 3 * mine.fit.radius
        self.buttons.setVisible(mine is not None)
        self.whole()
        if mine is not None and (wanted := 0.46 * min(self.width(), self.height())) > self.fit_radius():
            self.zoom, self.x, self.y = min(wanted, self.closest) / self.fit_radius(), 0.0, 0.0  # a small Moon in much black sky
            self._moved()

    # ---- where things are ------------------------------------------------------------------------
    def fit_radius(self) -> float:
        """At which the whole photo is in the window."""
        if self.mine is None:
            return super().fit_radius()
        return max(5.0, self.mine.fit.radius * min(self.width() / self.mine.width, self.height() / self.mine.height))

    def whole(self) -> None:
        self.zoom = 1.0
        self._moved()

    def _moved(self) -> None:
        if self.mine is not None:
            f, k = self.mine.fit, self.radius() / self.mine.fit.radius
            # the middle of the window, in the photo: no further out than needed to see its edges
            px, py = f.view().to_screen(self.x, self.y, 0, 0)
            at = []
            for v, size, room in ((px + f.x + 0.5, self.mine.width, self.width()), (py + f.y + 0.5, self.mine.height, self.height())):
                half = room / 2 / k
                at.append(size / 2 if 2 * half >= size else min(max(v, half), size - half))
            self.x, self.y = f.view().to_disc(at[0] - f.x - 0.5, at[1] - f.y - 0.5, 0, 0)
        self.update()

    def screen(self, place: places.Place) -> tuple[QPointF, float]:
        at, z = super().screen(place)
        m = self.mine
        if m is not None:
            x, y, _ = m.fit.to_picture(place.lat, place.lon)
            if not (0 <= x < m.width and 0 <= y < m.height):
                z = -1.0
        return at, z

    def from_photo(self, x: float, y: float) -> QPointF:
        assert self.mine is not None
        f = self.mine.fit
        return QPointF(*self.view().to_screen(*f.view().to_disc(x - f.x, y - f.y, 0, 0), self.width(), self.height()))

    def standing(self) -> str:
        return ""

    # ---- drawing ---------------------------------------------------------------------------------
    def draw(self, p: QPainter) -> None:
        self.shown, self.marks = [], []
        if self.mine is None or self.picture is None:
            p.setPen(QColor(PLANETS["FAINT"]))
            p.drawText(QRectF(self.rect()).adjusted(24, 24, -24, -24), int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap), self.wait)
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        a, b = self.from_photo(-0.5, -0.5), self.from_photo(self.mine.width - 0.5, self.mine.height - 0.5)
        p.drawPixmap(QRectF(a, b), self.picture, QRectF(self.picture.rect()))
        self._draw_names(p)
        if self.shadow is not None:
            start, end = self.from_photo(*self.shadow.start), self.from_photo(*self.shadow.end)
            for name, wide in (("SKY", 4.4), ("OLD", 2.0)):
                p.setPen(QPen(QColor(PLANETS[name]), wide))
                p.drawLine(start, end)

    def show_shadow(self, s: photo.Shadow | None) -> None:
        self.shadow = s
        if s is not None:
            self.choose(s.place, close=True)
        self.update()


class MyMoon(QWidget):
    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self.mine: Mine | None = None
        self._opening = Latest(self)
        self.open_button = button("Open a photo", self.choose_file, "primary", tip="Your file is only read, never changed")
        self.save_button = button("Save this view", self.save, tip="Saves what you see, with the names, as a new picture")
        self.names = QCheckBox("Names")
        self.names.setChecked(True)
        self.names.toggled.connect(self._names)
        self.said = label(role="dim", wrap=True)
        head = QWidget()
        head.setLayout(row(self.open_button, self.said, self.names, self.save_button, margins=(theme.S4, theme.S2, theme.S4, theme.S2), spacing=theme.S4))
        head.layout().setStretch(1, 1)
        self.message = kit.Banner()
        self.picture = MyMoonPicture()
        self.picture.picked.connect(self._picked)
        self.about_place = label(role="strong", wrap=True)
        self.heights = label("Heights from the shadows", "strong")
        self.model = RowsModel((
            RowColumn("Crater", lambda s: s.place.name, lambda s: s.place.plain, width=150),
            RowColumn("Rim above the floor, from your photo", lambda s: f"{round_metres(s.metres)}, give or take {round_metres(s.error)}", lambda s: s.metres, width=290,
                      tip=lambda s: f"From a shadow {s.pixels:.0f} pixels long"),
            RowColumn("In NASA's height map", lambda s: round_metres(s.map_metres), lambda s: s.map_metres, width=170, tip=lambda _s: "Between the same two places"),
            RowColumn("Height of the Sun there", lambda s: f"{s.sun:.0f}°", lambda s: s.sun, right=True, width=170),
        ))  # fmt: skip
        self.table = make_table(self.model)
        self.table.setSelectionMode(self.table.SelectionMode.SingleSelection)
        self.table.setAccessibleName("Heights from the shadows in your photo")
        self.table.setMinimumHeight(190)
        for i, c in enumerate(self.model.columns):
            self.table.setColumnWidth(i, c.width)
        for signal in (self.table.clicked, self.table.activated):
            signal.connect(self._chosen_row)
        self.no_heights = label(role="dim", wrap=True)
        self.about = label(
            "Names and sizes are those of the IAU. Your photo is matched with NASA's map of the Moon to know where each place is. "
            "The heights are measured in your photo: a longer shadow under a higher Sun means a higher rim. Where the Sun stood is worked out from the shadows in the whole "
            "photo. Your photo never leaves this computer.", "faint", wrap=True)  # fmt: skip
        self.below = QWidget()
        self.below.setLayout(column(self.about_place, self.heights, self.no_heights, self.table, self.about, margins=(theme.S4, theme.S3, theme.S4, theme.S4), spacing=theme.S2))
        inner = QWidget()
        inner.setLayout(column(self.picture, self.below, None, spacing=0))
        self.scroll = PictureScroll(inner, self.picture, share=0.72)
        self.scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setLayout(column(self.message, head, self.scroll, spacing=0))
        self.layout().setStretch(2, 1)
        self._show()

    # ---- opening ---------------------------------------------------------------------------------
    def choose_file(self) -> None:
        kept = kit.recall(FOLDER)
        path, _ = QFileDialog.getOpenFileName(self, "Open a photo of the Moon", kept if isinstance(kept, str) and Path(kept).is_dir() else str(Path.home()), FILES)
        if path:
            kit.remember(FOLDER, str(Path(path).parent))
            self.open(path)

    def open(self, path: str) -> None:
        self.mine = None
        self._show("Finding out which part of the Moon this is. It takes about half a minute.")
        self.open_button.setEnabled(False)
        find = site_of(self.ctx)
        self._opening.run(lambda _wanted: read_picture(path, find()), self._opened, self._failed)

    def _failed(self, exc: Exception) -> None:
        self.open_button.setEnabled(True)
        said = str(exc) if isinstance(exc, (photo.NoMoon, JbvbsError)) else "This file could not be opened as a picture."
        self._show(f"{said}\n\n{NEEDS_MOON}")

    def _opened(self, mine: Mine) -> None:
        self.open_button.setEnabled(True)
        self.mine = mine
        self._show()

    # ---- showing ---------------------------------------------------------------------------------
    def _show(self, wait: str = NEEDS_MOON) -> None:
        m = self.mine
        self.picture.show_picture(m, wait)
        self.message.hide()
        self.below.setVisible(m is not None)
        for w in (self.names, self.save_button):
            w.setVisible(m is not None)
        self.about_place.setText("Click a place in your photo to see what it is.")
        self.said.setText("")
        self.model.set_rows(m.shadows if m else [])
        if m is None:
            return
        self.said.setText(m.path.name)
        self.table.setVisible(bool(m.shadows))
        self.no_heights.setVisible(not m.shadows)
        self.no_heights.setText(
            "No shadow in this photo is long and dark enough to measure. Close to the line between day and night they are longest." if m.fit.sun_sure
            else "There are no clear shadows in this photo: the Sun stood high over this part of the Moon. Photograph the line between day and night to measure heights.")  # fmt: skip
        if (words := self.date_words()) is not None:
            self.message.show_message("info", words)

    def date_words(self) -> str | None:
        """What to say when the Moon did not look like this at the time in the file."""
        m = self.mine
        if m is None or m.stamp is None or m.claimed is None or m.claimed.fits:
            return None
        said = f"{'The date of this file' if m.stamp.guess else 'The time in this file'}, {m.stamp.words}, does not fit: the Moon was tilted and lit differently then."
        if m.better is None:
            return f"{said} The names are not affected."
        near = f"about {when_text(m.better.jd, UTC_TIME)} UTC, give or take a few hours"
        return f"{said} The nearest time that fits is {near}. {'It may only be the day the file was saved.' if m.stamp.guess else 'The clock of the camera or computer may have been wrong.'} The names are not affected."

    def _names(self, on: bool) -> None:
        self.picture.show_names = self.picture.show_landings = on
        self.picture.update()

    def _picked(self, place: places.Place | None) -> None:
        from .lunar import size_words, tall_words

        self.picture.shadow = None
        self.picture.choose(place)
        if place is None:
            self.about_place.setText("Click a place in your photo to see what it is.")
            return
        parts = [place.name, place.word[0].lower() + place.word[1:]]
        if place.size:
            parts.append(size_words(place))
        if tall := tall_words(place):
            parts.append(f"{tall} in NASA's height map")
        text = ", ".join(parts) + "."
        s = next((s for s in self.mine.shadows if s.place == place), None) if self.mine else None
        if s is not None:
            self.picture.shadow = s
            text += f" The shadow in your photo makes its rim {round_metres(s.metres)} high, give or take {round_metres(s.error)}."
        self.about_place.setText(text)

    def _chosen_row(self, index: Any) -> None:
        s = self.model.rows[index.row()]
        self._picked(s.place)
        self.picture.show_shadow(s)
        self.scroll.verticalScrollBar().setValue(0)

    def labelled(self) -> QImage:
        """What is on the screen, twice as fine and without the buttons."""
        v = self.picture
        image = QImage(v.width() * 2, v.height() * 2, QImage.Format.Format_RGB32)
        image.setDevicePixelRatio(2)
        image.fill(QColor(PLANETS["SKY"]))
        p = QPainter(image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        v.draw(p)
        p.end()
        return image

    def save(self) -> None:
        if self.mine is None:
            return
        kept = kit.recall(FOLDER)
        folder = Path(kept) if isinstance(kept, str) and Path(kept).is_dir() else Path.home()
        path, _ = QFileDialog.getSaveFileName(self, "Save this view", str(folder / f"{self.mine.path.stem} with names.png"), "PNG picture (*.png);;JPEG picture (*.jpg)")
        if not path:
            return
        if Path(path).resolve() == self.mine.path.resolve():
            self.message.show_message("warn", "Choose another name. Your own photo is never overwritten.")
        elif self.labelled().save(path):
            self.message.show_message("good", f"Saved as {Path(path).name}.")
        else:
            self.message.show_message("error", "The picture could not be saved there.")


__all__ = ["MyMoon", "MyMoonPicture", "Stamp", "read_picture", "stamp_of"]
