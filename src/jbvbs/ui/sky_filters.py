"""The finer filters of the Sky events page: dates, hours, share of the light, magnitude, and started or not.

Dates and hours steer the search for events (``Times``), the rest only chooses among those found.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
from PySide6.QtCore import QDate, Qt, QTime, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDateEdit, QLineEdit, QTimeEdit, QWidget

from ..catalogues import events as ev
from . import kit, theme
from .flow import FlowRow
from .params import guard_wheel
from .widgets import column, label, row, set_prop

LOCAL = "local"
LATER, NOW, UNKNOWN, OVER = "later", "now", "unknown", "over"
LONGEST = 366  # days between two dates: every star is followed cycle by cycle, which takes time
DAY_MINUTES = 1440


def jd_of(t: datetime) -> float:
    return t.timestamp() / 86400 + 2440587.5


def midnight(day: date, system: str) -> float:
    """JD (UTC) at which this day begins on the clock of the page."""
    t = datetime(day.year, day.month, day.day)
    return jd_of(t.astimezone() if system == LOCAL else t.replace(tzinfo=UTC))


class Clock:
    """Minutes since midnight for many moments at once. Local clocks change twice a year, so the offset is looked up by the hour."""

    def __init__(self, system: str, start: float, days: float):
        self._first = np.floor(start * 24) / 24 - 1
        self._offsets = np.zeros(1)
        if system == LOCAL:
            zero = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=float(self._first) - 2440587.5, seconds=1)
            n = int(days * 24) + 24 * 40  # events begun before or ending after the days asked for
            steps = ((zero + timedelta(hours=i)).astimezone().utcoffset() for i in range(n))
            self._offsets = np.array([s.total_seconds() / 60 if s else 0.0 for s in steps])

    def minutes(self, jd: np.ndarray) -> np.ndarray:
        i = np.clip(((jd - self._first) * 24).astype(int), 0, self._offsets.size - 1)
        return np.floor((jd + 0.5) % 1 * DAY_MINUTES + 0.5 + self._offsets[i]) % DAY_MINUTES


@dataclass(frozen=True, slots=True)
class Times:
    """When an event has to be. Its predicted moment counts, the one shown in the table."""

    system: str = LOCAL
    first: date | None = None
    last: date | None = None  # this day is included
    hours: tuple[int, int] | None = None  # minutes since midnight; the first larger than the second goes across midnight
    not_started: bool = False

    def span(self, now: float, days: float) -> tuple[float, float]:
        """(start, days) for the search. A range that begins today begins now."""
        if self.first is None or self.last is None:
            return now, days
        a, b = midnight(self.first, self.system), midnight(self.last + timedelta(days=1), self.system)
        start = now if a <= now < b else a
        return start, b - start

    @property
    def length(self) -> float:
        """Days between the two hours."""
        return 0.0 if self.hours is None else ((self.hours[1] - self.hours[0]) % DAY_MINUTES) / DAY_MINUTES

    def accept(self, lists: ev.Lists, now: float, start: float, days: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray] | None:
        """For ``events.predict``. None when every event will do."""
        if self.first is None and self.hours is None and not self.not_started:
            return None
        clock = Clock(self.system, start, days) if self.hours is not None else None
        least, most = -np.inf, np.inf
        if self.first is not None and self.last is not None:
            least, most = midnight(self.first, self.system), midnight(self.last + timedelta(days=1), self.system)
        mira = np.array([e.kind == ev.MIRA for e in lists.entries], bool)

        def accept(jd: np.ndarray, which: np.ndarray) -> np.ndarray:
            good = (jd >= least) & (jd < most)
            if self.not_started:
                half = lists.duration[which] / 2
                good &= np.isnan(half) | (jd - half > now)
            if clock is not None and self.hours is not None:
                a, b = self.hours
                m = clock.minutes(jd)
                inside = (m >= a) & (m <= b) if a <= b else (m >= a) | (m <= b)
                cycle = (jd - lists.t0[which]) / lists.period[which]
                error = np.hypot(np.nan_to_num(lists.t0_err[which]), cycle * np.nan_to_num(lists.period_err[which]))
                good &= inside | mira[which] | (error >= 0.5)  # known only to the day: kept, and marked in the table
            return good

        return accept


def state(e: ev.Known, jd: float, error: float | None, now: float) -> str:
    """Whether the event has begun. UNKNOWN where no catalogue says how long it lasts, or the time is too uncertain to tell."""
    half, error = (e.duration or 0) / 2, error or 0.0
    if e.kind not in (ev.TRANSIT, ev.ECLIPSE) or not half or ev.only_a_date(e.kind, error):
        return UNKNOWN
    if error >= half and abs(now - jd) <= half + error:
        return UNKNOWN
    return LATER if now < jd - half else NOW if now <= jd + half else OVER


def number(text: str) -> float | None:
    try:
        v = float(text.strip().replace(",", ".").rstrip("% "))
    except ValueError:
        return None
    return v if np.isfinite(v) else None


class FineFilters(QWidget):
    """Folded away behind one button. Everything typed here is remembered."""

    times_changed = Signal()  # events have to be searched for again
    changed = Signal()  # choosing among those found is enough

    def __init__(self, system: Callable[[], str]):
        super().__init__()
        self._system, self._quiet = system, False
        kept = kit.recall("sky.fine", {})
        kept = kept if isinstance(kept, dict) else {}
        today = QDate.currentDate()
        self.use_dates, self.first, self.last = QCheckBox("Dates"), QDateEdit(), QDateEdit()
        for box, name, default in ((self.first, "first", today), (self.last, "last", today.addDays(7))):
            box.setCalendarPopup(True)
            box.setDisplayFormat("d MMM yyyy")
            box.setDateRange(today.addYears(-20), today.addYears(20))
            old = QDate.fromString(str(kept.get(name, "")), Qt.DateFormat.ISODate)
            box.setDate(old if old.isValid() else default)
        self.use_dates.setChecked(bool(kept.get("dates")) and self.last.date() >= today)  # dates long gone would only show nothing
        self.use_dates.setToolTip(f"Instead of the next days chosen at the top. At most {LONGEST} days.")
        self.use_hours, self.begin, self.end = QCheckBox("Time of day"), QTimeEdit(), QTimeEdit()
        for box, name, hour in ((self.begin, "begin", 22), (self.end, "end", 3)):
            box.setDisplayFormat("HH:mm")
            old = QTime.fromString(str(kept.get(name, "")), "HH:mm")
            box.setTime(old if old.isValid() else QTime(hour, 0))
        self.use_hours.setChecked(bool(kept.get("hours")))
        self.use_hours.setToolTip("The predicted moment has to be between these times, on the clock chosen in the menu (local or UTC). They may go across midnight.")
        self.low, self.high = self._field("lowest", kept), self._field("highest", kept)
        self.bright, self.faint = self._field("brightest", kept), self._field("faintest", kept)
        self.started = QComboBox()
        for key, text in (("", "Started or not"), (LATER, "Not started yet"), (NOW, "Happening now")):
            self.started.addItem(text, key)
        self.started.setCurrentIndex(max(0, self.started.findData(kept.get("started", ""))))
        self.started.setToolTip("Only where a catalogue says how long it lasts. The others are left out and counted below.")
        for w, name in (
            (self.first, "First day"), (self.last, "Last day"), (self.begin, "Earliest time of day"), (self.end, "Latest time of day"),
            (self.low, "Lowest share of the light that goes missing, in percent"), (self.high, "Highest share of the light that goes missing, in percent"),
            (self.bright, "Brightest magnitude"), (self.faint, "Faintest magnitude"), (self.started, "Started or not"),
        ):  # fmt: skip
            w.setAccessibleName(name)
        for w in (self.first, self.last, self.begin, self.end, self.started):
            guard_wheel(w, self)
        self.clock_name = label(role="faint")
        groups = (
            (self.use_dates, self.first, label("to", "dim"), self.last),
            (self.use_hours, self.begin, label("to", "dim"), self.end, self.clock_name),
            (label("Dip"), self.low, label("to", "dim"), self.high, label("% of the light", "dim")),
            (label("Magnitude"), self.bright, label("to", "dim"), self.faint),
            (self.started,),
        )
        boxes = []
        for g in groups:
            boxes.append(QWidget())
            boxes[-1].setLayout(row(*g, spacing=6))
        self.setLayout(column(FlowRow(*boxes, spacing=theme.S4)))
        self._typing = QTimer(self, singleShot=True, interval=350)
        self._typing.timeout.connect(self._typed)
        self._moving = QTimer(self, singleShot=True, interval=350)  # the arrows of a date or time step through many values
        self._moving.timeout.connect(self._moved)
        for w in (self.low, self.high, self.bright, self.faint):
            w.textChanged.connect(lambda _t: self._typing.start())
        self.use_dates.toggled.connect(lambda _on: self._moved())
        self.use_hours.toggled.connect(lambda _on: self._moved())
        self.first.dateChanged.connect(lambda _d: self._moving.start())
        self.last.dateChanged.connect(lambda _d: self._moving.start())
        self.begin.timeChanged.connect(lambda _t: self._moving.start())
        self.end.timeChanged.connect(lambda _t: self._moving.start())
        self.started.currentIndexChanged.connect(lambda _i: self._moved())  # an event under way hides the next one of that star
        self._show()

    def _field(self, hint: str, kept: dict[str, Any]) -> QLineEdit:
        f = QLineEdit(str(kept.get(hint, "")))
        f.setPlaceholderText(hint)
        f.setFixedWidth(86)
        return f

    # ---- what is chosen ------------------------------------------------------------------------
    @property
    def times(self) -> Times:
        first = last = hours = None
        if self.use_dates.isChecked():
            first, last = self.first.date().toPython(), self.last.date().toPython()
        if self.use_hours.isChecked():
            a, b = ((t := w.time()).hour() * 60 + t.minute() for w in (self.begin, self.end))
            hours = (a, b) if a != b else None  # from 22:00 to 22:00 is the whole day
        return Times(self._system(), first, last, hours, self.started.currentData() == LATER)  # type: ignore[arg-type]

    @property
    def active(self) -> int:
        """How many of the five are in use."""
        return sum((self.use_dates.isChecked(), self.use_hours.isChecked(), any(number(w.text()) is not None for w in (self.low, self.high)),
                    any(number(w.text()) is not None for w in (self.bright, self.faint)), bool(self.started.currentData())))  # fmt: skip

    def limits(self) -> dict[str, Any]:
        """For ``sky_events.Filter``."""
        low, high = number(self.low.text()), number(self.high.text())
        return {"low": None if low is None else low / 100, "high": None if high is None else high / 100,
                "bright": number(self.bright.text()), "faint": number(self.faint.text()), "started": self.started.currentData()}  # fmt: skip

    def clear(self) -> bool:
        """Back to no filter at all, without a word to the page. True when something was set."""
        had = self.active > 0 or any(w.text() for w in (self.low, self.high, self.bright, self.faint))
        self._quiet = True
        self.use_dates.setChecked(False)
        self.use_hours.setChecked(False)
        self.started.setCurrentIndex(0)
        for w in (self.low, self.high, self.bright, self.faint):
            w.clear()
        self._quiet = False
        self._typing.stop()
        self._moving.stop()
        self._keep()
        return had

    # ---- changes -------------------------------------------------------------------------------
    def system_changed(self) -> None:
        self._show()
        if self.use_dates.isChecked() or self.use_hours.isChecked():
            self.times_changed.emit()

    def _typed(self) -> None:
        self._keep()
        self.changed.emit()

    def _moved(self) -> None:
        if self._quiet:
            return
        self._moving.stop()
        a, b = self.first.date(), self.last.date()
        right = min(max(a, b), a.addDays(LONGEST - 1))
        if right != b:
            self.last.blockSignals(True)
            self.last.setDate(right)
            self.last.blockSignals(False)
        self._keep()
        self.times_changed.emit()

    def _show(self) -> None:
        for on, *parts in ((self.use_dates, self.first, self.last), (self.use_hours, self.begin, self.end)):
            for w in parts:
                w.setEnabled(on.isChecked())
        for w in (self.low, self.high, self.bright, self.faint):
            wrong = bool(w.text().strip()) and number(w.text()) is None
            set_prop(w, "invalid", wrong)
            w.setToolTip("This is not a number, so it is not used" if wrong else "")
        self.clock_name.setText("local time" if self._system() == LOCAL else "UTC")

    def _keep(self) -> None:
        self._show()
        iso = Qt.DateFormat.ISODate
        kit.remember("sky.fine", {
            "dates": self.use_dates.isChecked(), "first": self.first.date().toString(iso), "last": self.last.date().toString(iso),
            "hours": self.use_hours.isChecked(), "begin": self.begin.time().toString("HH:mm"), "end": self.end.time().toString("HH:mm"),
            "started": self.started.currentData(),
            **{w.placeholderText(): w.text().strip() for w in (self.low, self.high, self.bright, self.faint)},
        })  # fmt: skip
