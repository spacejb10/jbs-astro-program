"""Solar page, "My photo": sunspots in the user's own picture of the Sun, with the names of the groups, and its date if that is not known."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from PySide6.QtCore import QDate, QLocale, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QDateEdit, QFileDialog, QSizePolicy, QWidget

from ..catalogues.client import Client
from ..core.errors import JbvbsError
from ..solar import archive, spots, weather
from . import kit, theme
from .background import Latest
from .choices import Choice, Segments
from .context import AppContext
from .place import turn_on_lookups
from .planet_view import PLANETS, Label, SkyView, draw_labels, place_labels
from .planetary import PictureScroll
from .rows import RowColumn, RowsModel
from .widgets import button, column, label, make_table, row

FILES = "Pictures (*.fit *.fits *.fts *.xisf *.tif *.tiff *.png *.jpg *.jpeg *.cr2 *.cr3 *.nef *.nrw *.arw *.dng *.pef *.orf *.rw2 *.raf);;All files (*)"
FOLDER, DATES = "solar.mine.folder", "solar.mine.dates"
ROOM = 1.07  # radii shown around the middle
SHARP = 1400  # pixels of the picture kept for the screen
SPANS = [(5, "Last 5 years"), (15, "Last 15 years"), (30, "Last 30 years"), (0, "Since 1874")]
NEEDS_SUN = "Open a photo that shows the whole Sun, taken with a proper solar filter in ordinary (white) light."


class Unwanted(Exception):
    """Another picture was opened or the search was stopped."""


@dataclass(slots=True)
class Mine:
    """A picture and what was measured in it."""

    path: Path
    key: str
    pixmap: QPixmap | None
    image: QImage
    spots: list[spots.Spot]
    taken: date | None
    guess: bool  # the date is only that of the file


@dataclass(slots=True)
class Named:
    fit: spots.Fit | None
    known: list[spots.Known]


@dataclass(slots=True)
class SpotRow:
    number: int
    spot: spots.Spot
    known: spots.Known | None

    @property
    def name(self) -> str:
        return self.known.name if self.known else f"Spot {self.number}"


def date_in_name(name: str) -> date | None:
    """Capture programs write the date into the name, such as 2024-05-09-1012_3-Sun.png."""
    for m in re.finditer(r"(?<!\d)((?:18|19|20)\d\d)([-_.]?)(\d\d)\2(\d\d)(?!\d\d\d)", name):
        try:
            d = date(int(m[1]), int(m[3]), int(m[4]))
        except ValueError:
            continue
        if d <= date.today():
            return d
    return None


def colours(raw: np.ndarray, bayer: str | None) -> np.ndarray:
    """Rows, columns and, if it has them, colours last."""
    if raw.ndim == 3:
        return np.moveaxis(raw, 0, 2)
    if bayer:  # the four pixels of each cell added up: spots are grey
        h, w = (n // 2 * 2 for n in raw.shape)
        a = raw[:h, :w].astype(np.float32)
        return a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]
    return raw


def for_screen(a: np.ndarray, d: spots.Disc) -> QImage:
    """The square around the Sun, not larger than needed."""
    half = d.radius * ROOM
    n = int(min(SHARP, max(300, 2 * half)))
    step = 2 * half / n
    at = (np.arange(n) + 0.5) * step - half
    rows, cols = np.rint(d.y + at).astype(int), np.rint(d.x + at).astype(int)
    ok_r, ok_c = (rows >= 0) & (rows < a.shape[0]), (cols >= 0) & (cols < a.shape[1])
    k = max(1, int(step))
    cut = a[np.clip(rows, 0, a.shape[0] - 1)][:, np.clip(cols, 0, a.shape[1] - 1)].astype(np.float32)
    for i in range(1, k):  # an average instead of single pixels, against grain
        cut += a[np.clip(rows + i, 0, a.shape[0] - 1)][:, np.clip(cols + i, 0, a.shape[1] - 1)]
    cut /= k
    if cut.ndim == 2:
        cut = np.repeat(cut[..., None], 3, axis=2)
    cut = cut[..., :3]
    cut[~ok_r] = 0
    cut[:, ~ok_c] = 0
    top = float(np.nanpercentile(cut[::4, ::4].max(axis=2), 99.7)) or 1.0
    out = np.ascontiguousarray(np.clip(np.nan_to_num(cut) / top * 255, 0, 255).astype(np.uint8))
    return QImage(out.data, n, n, 3 * n, QImage.Format.Format_RGB888).copy()


def read_picture(path: str) -> Mine:
    from ..ingest.pictures import open_picture
    from .then_now import date_taken

    p = open_picture(path)
    a = colours(p.raw, p.bayer)
    d = spots.disc(a)
    found = spots.find(a, d)
    taken, guess = date_taken(p)
    if guess and (named := date_in_name(p.path.name)):
        taken, guess = named, False
    return Mine(p.path, p.exposure.content_id, None, for_screen(a, d), found, taken, guess)


class MySunPicture(SkyView):
    """The user's picture as it was taken, with a ring around every group of spots."""

    def __init__(self) -> None:
        super().__init__("Your picture of the Sun with its sunspots", (260, 200))
        self.picture: QPixmap | None = None
        self.rows: list[SpotRow] = []
        self.north: tuple[float, float] | None = None  # towards the Sun's north, in the picture
        self.note = NEEDS_SUN

    def show_picture(self, picture: QPixmap | None, rows: list[SpotRow], north: tuple[float, float] | None, note: str) -> None:
        self.picture, self.rows, self.north, self.note = picture, rows, north, note
        self._sides.clear()
        self.update()

    def side(self) -> float:
        return max(40.0, min(self.width(), self.height()) - 4)

    def radius(self) -> float:
        return self.side() / 2 / ROOM

    def draw(self, p: QPainter) -> None:
        self.names = []
        if self.picture is None:
            p.setPen(QColor(PLANETS["FAINT"]))
            p.drawText(QRectF(self.rect()).adjusted(24, 24, -24, -24), int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap), self.note)
            return
        c, s, ratio = self.middle(), self.side(), self.devicePixelRatioF()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        ready = self.picture.scaled(round(s * ratio), round(s * ratio), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.drawPixmap(QRectF(c.x() - s / 2, c.y() - s / 2, s, s), ready, QRectF(ready.rect()))
        blocked, labels, ink = [], [], QColor(PLANETS["INK"])
        for r in self.rows:
            at = self.at(r.spot.x, r.spot.y)
            p.setPen(QPen(ink, 1.2 if r.known else 1.0, Qt.PenStyle.SolidLine if r.known else Qt.PenStyle.DotLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(at, 11, 11)
            blocked.append(QRectF(at.x() - 12, at.y() - 12, 24, 24))
            labels.append(Label(r.name, at, 15, ink))
        if self.north is not None:
            end = QPointF(self.at(self.north[0] * 1.035, self.north[1] * 1.035))
            labels.insert(0, Label("N", end, 2, ink))
        self.names = place_labels(labels, blocked, QRectF(self.rect()).adjusted(6, 4, -6, -4), QFontMetricsF(p.font()), self._sides)
        draw_labels(p, self.names)


class MySun(QWidget):
    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self.mine: Mine | None = None
        self.named: Named | None = None
        self._opening, self._naming, self._searching = Latest(self), Latest(self), Latest(self)
        self.open_button = button("Open a photo", self.choose_file, "primary", tip="Your file is only read, never changed")
        self.taken = QDateEdit()
        self.taken.setLocale(QLocale(QLocale.Language.English, QLocale.Country.UnitedKingdom))
        self.taken.setDisplayFormat("d MMM yyyy")
        self.taken.setCalendarPopup(True)
        self.taken.setDateRange(QDate(archive.FIRST_YEAR, 5, 1), QDate.currentDate())
        self.taken.setDate(QDate.currentDate())
        self.taken.setAccessibleName("Date your photo was taken")
        self.taken.setToolTip("Type the date, or choose it from the calendar. Your file is not changed")
        self.taken.setKeyboardTracking(False)  # only when a date is complete
        self.taken.dateChanged.connect(self._typed)
        self.taken_note = label(role="dim", wrap=True)
        self.span = Choice("Years to search", SPANS, "solar.mine.span", 15)
        self.search_button = button("Work out the date", self.search, tip="Compares the spots with the lists of every day of these years")
        self.stop_button = button("Stop", self.stop, "quiet")
        when = row(label("Taken on", "dim"), self.taken, self.taken_note, spacing=theme.S2)
        when.setStretch(2, 1)
        self.dating = QWidget()
        self.dating.setLayout(column(
            when,
            row(label("Date not known?", "dim"), Segments(self.span), self.search_button, self.stop_button, None, spacing=theme.S2), spacing=theme.S2))  # fmt: skip
        self.message = kit.Banner()
        self.picture = MySunPicture()
        self.result = label(role="strong", wrap=True)
        self.days = QWidget()
        self.days.setLayout(row(spacing=theme.S2))
        self.model = RowsModel((
            RowColumn("Group", lambda r: r.name, lambda r: r.number, width=120, tip=lambda r: "Its number in the lists" if r.known else "No group of the list fits this place"),
            RowColumn("Size in your photo", lambda r: weather.earths_words(round(r.spot.area)), lambda r: r.spot.area, width=170,
                      tip=lambda r: f"Measured in your picture: about {r.spot.area:.0f} millionths of the Sun's visible half. Blur and thin cloud make it too small."),
            RowColumn("Size in the list", lambda r: weather.earths_words(round(r.known.area)) if r.known else "", lambda r: r.known.area if r.known else -1, width=170,
                      tip=lambda r: f"{r.known.area:.0f} millionths" if r.known else ""),
            RowColumn("Separate spots seen", lambda r: str(r.spot.parts), lambda r: r.spot.parts, right=True, width=140),
            RowColumn("Type", lambda r: r.known.kind if r.known else "", width=70, tip=lambda _r: "McIntosh class, from the list"),
        ))  # fmt: skip
        self.table = make_table(self.model)
        self.table.setAccessibleName("Sunspots in your photo")
        self.table.setMinimumHeight(190)
        for i, c in enumerate(self.model.columns):
            self.table.setColumnWidth(i, c.width)
        self.about = label(
            "Places and sizes are measured in your photo. Names come from daily lists: Greenwich until 1976, then the US Air Force and NOAA, collected by David Hathaway. "
            "Only the year or day is asked for; your photo never leaves this computer.", "faint", wrap=True)  # fmt: skip
        inner = QWidget()
        self.facts = column(self.result, self.days, self.table, self.about, margins=(theme.S4, theme.S3, theme.S4, theme.S4), spacing=theme.S2)
        below = QWidget()
        below.setLayout(self.facts)
        inner.setLayout(column(self.picture, below, None, spacing=0))
        self.scroll = PictureScroll(inner, self.picture, share=0.75)
        self.scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        head = QWidget()
        head.setLayout(row(self.open_button, self.dating, margins=(theme.S4, theme.S2, theme.S4, theme.S2), spacing=theme.S4))
        head.layout().setStretch(1, 1)
        self.setLayout(column(self.message, head, self.scroll, spacing=0))
        self.layout().setStretch(2, 1)
        self._show()

    # ---- opening ---------------------------------------------------------------------------------
    def choose_file(self) -> None:
        kept = kit.recall(FOLDER)
        path, _ = QFileDialog.getOpenFileName(self, "Open a photo of the Sun", kept if isinstance(kept, str) and Path(kept).is_dir() else str(Path.home()), FILES)
        if path:
            kit.remember(FOLDER, str(Path(path).parent))
            self.open(path)

    def open(self, path: str) -> None:
        self.stop()
        self._naming.cancel()
        self.mine = self.named = None
        self._show("Looking for the Sun and its spots")
        self.open_button.setEnabled(False)
        self._opening.run(lambda _wanted: read_picture(path), self._opened, self._failed)

    def _failed(self, exc: Exception) -> None:
        self.open_button.setEnabled(True)
        said = str(exc) if isinstance(exc, (spots.NoSun, JbvbsError)) else "This file could not be opened as a picture."
        self._show(f"{said}\n\n{NEEDS_SUN}")

    def _opened(self, mine: Mine) -> None:
        self.open_button.setEnabled(True)
        mine.pixmap = QPixmap.fromImage(mine.image)
        self.mine = mine
        kept = kit.recall(DATES)
        typed = kept.get(mine.key) if isinstance(kept, dict) else None
        if typed:
            mine.taken, mine.guess = date.fromisoformat(typed), False
        self._set_date(mine.taken)
        self.taken_note.setText("Your date" if typed else "Not found in the file: type it, or let it be worked out" if mine.taken is None
                                else "Only the date of the file, so it may be wrong" if mine.guess else "Found in the file")  # fmt: skip
        self._name()

    # ---- the date --------------------------------------------------------------------------------
    def _set_date(self, d: date | None) -> None:
        self.taken.blockSignals(True)
        self.taken.setDate(QDate(d.year, d.month, d.day) if d else QDate.currentDate())
        self.taken.blockSignals(False)

    def _typed(self) -> None:
        if self.mine is not None:
            q = self.taken.date()
            self.choose_date(date(q.year(), q.month(), q.day()))

    def choose_date(self, d: date) -> None:
        if self.mine is None:
            return
        self.mine.taken, self.mine.guess = d, False
        kept = kit.recall(DATES)
        kit.remember(DATES, (kept if isinstance(kept, dict) else {}) | {self.mine.key: d.isoformat()})
        self._set_date(d)
        self.taken_note.setText("Your date")
        self._name()

    def client(self) -> Client:
        return Client(self.ctx.store, self.ctx.settings)

    def _name(self) -> None:
        self.named = None
        mine = self.mine
        if mine is None or mine.taken is None or not mine.spots:
            self._show()
            return
        self._show()
        self.result.setText("Looking up the sunspot groups of that day")
        client, d, found = self.client(), mine.taken, mine.spots

        def work(_wanted: Callable[[], bool]) -> Named:
            best = spots.identify(found, archive.around(client, d, date.today()), archive.day_number(d))
            return Named(best[0], best[1]) if best else Named(None, [])

        self._naming.run(work, self._have_names, self._no_names)

    def _have_names(self, named: Named) -> None:
        self.named = named
        self._show()

    def _no_names(self, exc: Exception) -> None:
        self._show()
        if not self.ctx.settings.online_enabled:
            self.message.show_message("info", "To name the spots, the list of that year has to be fetched once. Online lookups are off.", ("Turn on lookups", lambda: turn_on_lookups(self, self.ctx)))
        else:
            self.message.show_message("warn", f"The list of sunspot groups could not be fetched. {exc}", ("Try again", self._name))

    # ---- looking for the date --------------------------------------------------------------------
    def search(self) -> None:
        mine = self.mine
        if mine is None:
            return
        if len(mine.spots) < spots.NEEDED:
            self.message.show_message("info", f"At least {spots.NEEDED} groups of spots are needed to work out a date, and {len(mine.spots) or 'none'} can be seen here. Please type the date.")
            return
        today, client, found = date.today(), self.client(), mine.spots
        first = archive.FIRST_YEAR if self.span.key == 0 else today.year - int(self.span.key) + 1
        self._busy(True)
        self.message.hide()

        def work(wanted: Callable[[], bool]) -> tuple[list[spots.Day], int]:
            days: list[tuple[float, list[spots.Known]]] = []
            missing = 0
            for y in range(first, today.year + 1):
                if not wanted():
                    raise Unwanted
                try:
                    lists = archive.year(client, y, today)
                except JbvbsError:
                    missing += 1
                    continue
                days += [(jd + h, k) for jd, k in lists.items() for h in (0.0, 0.25, 0.5, 0.75)]

            def tell(_share: float) -> None:
                if not wanted():
                    raise Unwanted

            return spots.dates(found, days, tell), missing

        self._searching.run(work, self._have_days, self._no_days)

    def stop(self) -> None:
        self._searching.cancel()
        self._busy(False)

    def _busy(self, on: bool) -> None:
        self.search_button.setEnabled(not on and self.mine is not None)
        self.search_button.setText("Comparing every day" if on else "Work out the date")
        self.stop_button.setVisible(on)

    def _no_days(self, exc: Exception) -> None:
        self._busy(False)
        self.message.show_message("warn", f"The date could not be worked out. {exc}")

    def _have_days(self, found: tuple[list[spots.Day], int]) -> None:
        self._busy(False)
        days, missing = found
        self._clear_days()
        left = f" The lists of {missing} years could not be fetched." if missing else ""
        if self.mine is None or not days:
            self.message.show_message("info", "No day fits these spots. Please type the date." + left)
            return
        clear = spots.sure(days, self.mine.spots)
        self.message.show_message("good" if clear else "info", (
            "One day fits much better than all others. It is worked out from the spots, not read from your photo." if clear
            else "Several days fit about as well, best first. Choose one if it can be right, or type the date.") + left)  # fmt: skip
        for d in days[: 1 if clear else 4]:
            that = date(1858, 11, 17) + timedelta(days=int(d.jd - 2400000.5))
            b = button(f"{that.day} {that:%B %Y} ({d.score:.0%} fit)", lambda _=False, that=that: self.choose_date(that), "primary" if clear else "", tip="Use this date")
            self.days.layout().addWidget(b)
        self.days.layout().addStretch(1)
        self.days.show()

    def _clear_days(self) -> None:
        lay = self.days.layout()
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        self.days.hide()

    # ---- showing ---------------------------------------------------------------------------------
    def spot_rows(self) -> list[SpotRow]:
        if self.mine is None:
            return []
        n = self.named
        known = {i: n.known[j] for i, j in n.fit.pairs} if n and n.fit and n.fit.sure else {}
        return [SpotRow(i + 1, s, known.get(i)) for i, s in enumerate(self.mine.spots)]

    def _show(self, note: str = NEEDS_SUN) -> None:
        mine, n = self.mine, self.named
        rows = self.spot_rows()
        north = None
        if n and n.fit and n.fit.sure and n.fit.unique:
            a = np.radians(n.fit.turn)
            north = (-float(np.sin(a)), float(np.cos(a)))
        self.picture.show_picture(mine.pixmap if mine else None, rows, north, note)
        self.model.set_rows(rows)
        self._clear_days()
        self.message.hide()
        self.dating.setVisible(mine is not None)
        self._busy(False)
        self.table.setVisible(bool(rows))
        self.about.setVisible(mine is not None)
        self.result.setText("" if mine is None else self._sentence(rows))

    def _sentence(self, rows: list[SpotRow]) -> str:
        if not rows:
            return "No sunspots were found. The Sun may have had none that day, or they are too small or too blurred in this photo."
        count = f"{len(rows)} {'group' if len(rows) == 1 else 'groups'} of sunspots found."
        n = self.named
        if n is None:
            return count + (" Type the date to name them." if self.mine and self.mine.taken is None else "")
        named = sum(r.known is not None for r in rows)
        if named:
            return f"{count} {named} of them named from the list of that day."
        if n.fit is None:
            return f"{count} There is no list of sunspots for that day."
        if n.fit.score >= spots.SURE_FIT:
            return f"{count} They fit the list of that day, but in more than one way, so they are not named. This happens with only one or two groups."
        return f"{count} They do not fit the list of that day, so they are not named. Is the date right?"


__all__ = ["MySun", "MySunPicture", "date_in_name", "read_picture"]
