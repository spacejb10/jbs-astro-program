"""A month of nights: how many hours each has that are properly dark and free of the Moon. For the Lunar and the Deep Sky page."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from PySide6.QtCore import QLocale, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..lunar import dark
from ..lunar.dark import DarkNight
from . import theme
from .background import Latest
from .context import AppContext
from .planetary import PlaceForm, clock, day, site_of
from .sky_events import LOCAL, UTC_TIME
from .widgets import Dialog, button, column, label, row, tool

Site = tuple[float, float]
WHY = "How long a night is dark depends on where you are."
RULE = ("Counted: the Sun at least 18° below the horizon, and the Moon below it. Clouds and city lights are not known here. "
        "Each night has the date of its evening.")  # fmt: skip


def noon_of(on: date, lon: float) -> float:
    """The Julian date of midday at the place, by its own Sun."""
    return on.toordinal() + 1721425.0 - lon / 360


def month_after(first: date, months: int) -> date:
    n = first.year * 12 + first.month - 1 + months
    return date(n // 12, n % 12 + 1, 1)


def hours_text(h: float) -> str:
    return "None" if h < 0.05 else f"{h:.1f} h"


class MonthGrid(QWidget):
    """The calendar sheet, painted. Arrow keys and clicks choose a night."""

    chosen = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.first = date.today().replace(day=1)
        self.nights: list[DarkNight] = []
        self.today: date | None = None
        self.at = 0  # the chosen night, from 0
        self.setAccessibleName("Dark hours of each night of the month")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(300, 236)
        self.setMouseTracking(True)

    def sizeHint(self) -> QSize:
        return QSize(700, 380)

    def show_month(self, first: date, nights: list[DarkNight], today: date | None, at: int) -> None:
        self.first, self.nights, self.today, self.at = first, nights, today, at
        self.update()

    def cell(self, i: int) -> QRectF:
        lead = (self.first.weekday() + 1 - QLocale().firstDayOfWeek().value) % 7
        weeks = -(-(lead + max(len(self.nights), 28)) // 7)
        top = 24.0
        w, h = self.width() / 7, (self.height() - top) / weeks
        k = lead + i
        return QRectF((k % 7) * w, top + (k // 7) * h, w, h).adjusted(2, 2, -2, -2)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        small, usual = theme.ui_font(11, tabular=True), theme.ui_font(13, tabular=True)
        usual.setBold(True)
        start = QLocale().firstDayOfWeek().value - 1
        p.setFont(small)
        p.setPen(QColor(theme.TEXT_FAINT))
        for k in range(7):
            word = QLocale(QLocale.Language.English).dayName((start + k) % 7 + 1, QLocale.FormatType.ShortFormat)
            p.drawText(QRectF(k * self.width() / 7, 0, self.width() / 7, 22), Qt.AlignmentFlag.AlignCenter, word)
        most = max([n.hours for n in self.nights] + [1.0])
        for i, n in enumerate(self.nights):
            r = self.cell(i)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SURFACE))
            p.drawRoundedRect(r, theme.corner(5), theme.corner(5))
            # a bar at the foot, as long as the night is good
            bar = QRectF(r.left() + 6, r.bottom() - 8, r.width() - 12, 4)
            p.setBrush(QColor(theme.LINE_STRONG if theme.STRONG else theme.LINE))
            p.drawRoundedRect(bar, 2, 2)
            if n.hours >= 0.05:
                p.setBrush(QColor(theme.ACCENT))
                p.drawRoundedRect(QRectF(bar.left(), bar.top(), max(4.0, bar.width() * n.hours / most), 4), 2, 2)
            on = self.first + timedelta(days=i)
            p.setBrush(Qt.BrushStyle.NoBrush)
            if i == self.at:
                p.setPen(QPen(QColor(theme.FOCUS if self.hasFocus() else theme.ACCENT), 2))
                p.drawRoundedRect(r, theme.corner(5), theme.corner(5))
            p.setFont(small)
            m = QFontMetricsF(small)
            p.setPen(QColor(theme.LINK if on == self.today else theme.TEXT_DIM))
            head = r.adjusted(7, 3, -7, 0)
            p.drawText(head, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, str(on.day))
            tall = r.height() > 44
            if tall:
                if on == self.today and r.width() > 70:
                    p.drawText(head.adjusted(m.horizontalAdvance("00 "), 0, 0, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, "tonight")
                elif r.width() > 86:
                    p.setPen(QColor(theme.TEXT_FAINT))
                    p.drawText(head, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight, f"Moon {n.lit * 100:.0f} %")
            p.setFont(usual)
            p.setPen(QColor(theme.TEXT if n.hours >= 0.05 else theme.TEXT_FAINT))
            body = QRectF(r.left() + 6, r.top() + (16 if tall else 1), r.width() - 12, r.height() - (24 if tall else 9))
            p.drawText(body, Qt.AlignmentFlag.AlignCenter if tall else Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, hours_text(n.hours))

    def _pick(self, i: int) -> None:
        if self.nights:
            self.at = min(max(i, 0), len(self.nights) - 1)
            self.update()
            self.chosen.emit()

    def mousePressEvent(self, event: Any) -> None:
        for i in range(len(self.nights)):
            if self.cell(i).contains(event.position()):
                self._pick(i)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_Up: -7, Qt.Key.Key_Down: 7}.get(Qt.Key(event.key()))
        if step is None:
            super().keyPressEvent(event)
        else:
            self._pick(self.at + step)

    def focusInEvent(self, event: Any) -> None:
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event: Any) -> None:
        super().focusOutEvent(event)
        self.update()


class DarkCalendar(QWidget):
    """The sheet with its month, and the chosen night in words."""

    def __init__(self) -> None:
        super().__init__()
        self.site: Site | None = None
        self.system = LOCAL
        self._work = Latest(self)
        self.sheet = MonthGrid()
        self.sheet.chosen.connect(self._say)
        self.name = label(role="heading")
        self.name.setMinimumWidth(150)
        self.best, self.words = label(role="dim", wrap=True), label(role="strong", wrap=True)
        self.now = button("This month", lambda: self.show_month(self.this_month()), "quiet")
        self.setLayout(column(
            row(tool("previous", "Month before", lambda: self.show_month(month_after(self.sheet.first, -1))), self.name,
                tool("next", "Month after", lambda: self.show_month(month_after(self.sheet.first, 1))), None, self.now, spacing=theme.S1),
            self.words, self.sheet, self.best, label(RULE, "faint", wrap=True), spacing=theme.S2))  # fmt: skip
        self.layout().setStretch(2, 1)

    def this_month(self) -> date:
        return self.tonight().replace(day=1)

    def tonight(self) -> date:
        """The date of the evening of the night going on, or else of the next one, at the place."""
        from ..planetary import tonight
        from .sky_lists import now_jd

        if self.site is None:
            return date.today()
        return date.fromordinal(round(float(tonight.night_of(now_jd(), self.site).jd[0]) + self.site[1] / 360 - 1721425.0))

    def set_site(self, site: Site | None) -> None:
        if site != self.site or not self.sheet.nights:
            self.site = site
            if site is not None:
                self.show_month(self.this_month())

    def set_system(self, system: str) -> None:
        self.system = system
        self._say()

    def show_month(self, first: date) -> None:
        site = self.site
        if site is None or not date(1900, 1, 1) <= first <= date(2099, 12, 1):
            return
        days = (month_after(first, 1) - first).days

        def work(wanted: Callable[[], bool]) -> list[DarkNight]:
            return dark.nights(noon_of(first, site[1]) + 0.01, days, site, wanted)

        self._work.run(work, lambda nights: self._have(first, nights), lambda exc: self.words.setText(f"This could not be worked out. {exc}"))

    def _have(self, first: date, nights: list[DarkNight]) -> None:
        today = self.tonight()
        inside = today.year == first.year and today.month == first.month
        self.sheet.show_month(first, nights, today, today.day - 1 if inside else 0)
        self.name.setText(f"{first:%B %Y}")
        good = sorted((i for i in range(today.day - 1 if inside else 0, len(nights)) if nights[i].hours >= 0.05), key=lambda i: -nights[i].hours)[:3]
        if good:
            self.best.setText(f"Darkest {'nights still to come' if inside else 'nights'} this month: " + ", ".join(f"{(first + timedelta(days=i)).day} ({nights[i].hours:.1f} h)" for i in sorted(good)) + ".")
        elif not any(n.dark > 0.05 for n in nights):
            self.best.setText("The Sun never gets 18° below your horizon this month, so no night is properly dark.")
        else:
            self.best.setText("No more dark hours without the Moon this month." if inside else "No dark hours without the Moon this month.")
        self._say()

    def _say(self) -> None:
        g = self.sheet
        if not g.nights:
            return
        n, on = g.nights[g.at], g.first + timedelta(days=g.at)
        zone = "UTC" if self.system == UTC_TIME else "local time"

        def span(a: float, b: float) -> str:
            return f"{clock(a, self.system)} to {clock(b, self.system)}"

        if n.free:
            other = "" if day(n.free[0][0], self.system) == day(n.noon + 0.25, self.system) else f" ({day(n.free[0][0], self.system)})"
            text = f"{hours_text(n.hours)} dark without the Moon, {' and '.join(span(*s) for s in n.free)}{other} {zone}." if n.hours >= 0.05 else "No dark time without the Moon."
        elif n.dark < 0.05:
            text = "The Sun does not get 18° below your horizon, so it never gets properly dark."
        else:
            text = f"{n.dark:.1f} h dark, but the Moon is up the whole time."
        self.words.setText(f"Night of {on:%a} {on.day} {on:%b}: {text} The Moon is {n.lit * 100:.0f} % lit.")


class DarkDialog(Dialog):
    """The calendar for a page that has no room of its own for it."""

    def __init__(self, parent: QWidget, ctx: AppContext, system: str = LOCAL):
        super().__init__(parent, "Dark hours without the Moon", "", "Close", cancel=None)
        self.ctx = ctx
        self.calendar = DarkCalendar()
        self.calendar.set_system(system)
        self.place = PlaceForm(ctx, WHY)
        self.place.hide()
        self.calendar.hide()
        self.fields.addWidget(self.calendar)
        self.fields.addWidget(self.place)
        self.setMinimumWidth(min(720, max(420, parent.window().width() - 80)))
        ctx.settings_changed.connect(self._ask)
        self._latest = Latest(self)
        self._ask()

    def _ask(self) -> None:
        find = site_of(self.ctx)
        self._latest.run(lambda _wanted: find(), self._have)

    def _have(self, site: Site | None) -> None:
        self.calendar.setVisible(site is not None)
        self.place.setVisible(site is None)
        self.calendar.set_site(site)
        self.adjustSize()
