"""Radio, public data: solar bursts from e-CALLISTO, the hydrogen of the Milky Way, and pulsars. Fetched only when asked for."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QWidget

from ..catalogues.client import CatalogueError, Client
from ..core.errors import JbvbsError
from ..radio import callisto, hydrogen, online, pulsars, sky
from ..solar.online import ago
from . import kit, theme
from .background import run
from .hydrogen_map import NAMED, HydrogenMap, coloured, read_sheet
from .place import turn_on_lookups
from .planetary import padded
from .radio_on import simple_table
from .rows import RowColumn
from .sky_events import UTC_TIME, when_text
from .waterfall import EPOCH, Waterfall, ZoomPlot
from .widgets import KeyValues, Scroll, button, column, label, row, tool

if TYPE_CHECKING:
    from .radio import RadioPage

LIGHT_YEARS = 3261.56  # in a kiloparsec
EXAMPLE = ("GLASGOW_20240514_164500_01.fit.gz", "20240514", 16 + 46 / 60)  # the burst of one of the strongest flares in years


class Stopped(JbvbsError):
    """The user chose something else in the meantime."""


class PublicView(Scroll):
    """A view that asks for something, says so while it waits, and says from when it is and whose it is."""

    def __init__(self, page: RadioPage, *items: Any):
        self.page = page
        self.message = kit.Banner()
        self._turn = 0
        self.busy = False
        inner = QWidget()
        inner.setLayout(column(self.message, *items, None, spacing=0))
        super().__init__(inner)

    def ask(self, what: str, work: Callable[[Client], Any], done: Callable[[Any], None], again: Callable[[], Any] | None = None) -> None:
        """Run ``work`` away from the interface. Asking for something else gives up what was still under way."""
        self._turn += 1
        turn, ctx = self._turn, self.page.ctx
        self.busy = True
        self.message.show_message("info", what, closable=False)

        def check() -> None:
            if turn != self._turn:
                raise Stopped("No longer wanted.")

        client = Client(ctx.store, ctx.settings, check)

        def arrived(value: Any) -> None:
            if turn == self._turn:
                self.busy = False
                self.message.hide()
                done(value)

        def failed(exc: Exception) -> None:
            if turn == self._turn:
                self.busy = False
                self.say(exc, again)

        run(self, lambda: work(client), arrived, failed)

    def give_up(self) -> None:
        self._turn += 1
        self.busy = False

    def say(self, exc: Exception | str, again: Callable[[], Any] | None = None) -> None:
        """A view that needs the internet passes its problem here too, as text. With lookups off, that is the reason."""
        if not self.page.ctx.settings.online_enabled and (isinstance(exc, str) or isinstance(exc, CatalogueError)):
            self.message.show_message("info", "Online lookups are switched off, so only what was saved earlier can be shown here.", ("Turn on lookups", lambda: turn_on_lookups(self, self.page.ctx)))
        else:
            self.message.show_message("warn", str(exc), *((("Try again", again),) if again else ()))

    def opened(self) -> None:
        """The view came on screen."""

    def closed(self) -> None:
        """The view left the screen."""

    def fill(self) -> None:
        """What depends on the choice of times."""

    def foot(self) -> str:
        return ""

    @property
    def zone(self) -> str:
        return self.page.system.key

    @staticmethod
    def dated(source: str, fetched: float) -> str:
        return f"{source}. Fetched {ago(max(0.0, online.now() - fetched))}."


# ---- solar bursts ----------------------------------------------------------------------------------------------
def jd_of(day: date, hours: float = 0.0) -> float:
    return day.toordinal() + 1721424.5 + hours / 24


def read_day(text: str) -> date | None:
    text = " ".join(text.replace(",", " ").split())
    for form in ("%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%Y%m%d", "%d.%m.%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, form).date()
        except ValueError:
            continue
    return None


class SolarBursts(PublicView):
    def __init__(self, page: RadioPage):
        self.day: date | None = None
        self.names: list[str] = []
        self.wanted: tuple[float, list[str]] | None = None  # (moment, stations that saw it) of the burst that was clicked
        self.recording: callisto.Recording | None = None
        self.path: Path | None = None
        self._months: dict[tuple[int, int], online.Saved] = {}
        self._day_saved: online.Saved | None = None

        intro = label("When the Sun erupts, it sends out radio waves. Small stations around the world record them day and night. Choose a burst from the list to see it.", wrap=True)
        self.field = QLineEdit()
        self.field.setAccessibleName("Day")
        self.field.setPlaceholderText("2024-05-14")
        self.field.setFixedWidth(130)
        self.field.returnPressed.connect(self._typed)
        self.example = button("Show a strong burst", self.show_example, "primary", tip="14 May 2024: the burst of one of the strongest flares in years")
        self.days = row(self.example, label("Day", "dim"), tool("previous", "The day before", lambda: self._step(-1)), self.field, tool("next", "The day after", lambda: self._step(1)),
                        button("Show day", self._typed), None)  # fmt: skip
        self.month_title = label("Listed bursts", "heading")
        self.table, self.model = simple_table("Bursts of the month", (
            RowColumn("When (UTC)", lambda b: f"{when_text(self._begin(b), UTC_TIME)} to {self._hhmm(b[2])}", self._begin, width=230),
            RowColumn("Kind", lambda b: b[3], width=80, tip=lambda b: callisto.kind_words(b[3])),
            RowColumn("What it is", lambda b: callisto.kind_words(b[3]), width=380),
            RowColumn("Seen by", lambda b: f"{len(b[4])} station{'s' if len(b[4]) != 1 else ''}", lambda b: len(b[4]), right=True, width=100, tip=lambda b: ", ".join(b[4])),
        ), 190)  # fmt: skip
        self.table.setMaximumHeight(230)
        self.table.clicked.connect(lambda i: self.show_burst(self.model.rows[i.row()]))
        self.table.activated.connect(lambda i: self.show_burst(self.model.rows[i.row()]))
        self.list_note = label("", "dim", wrap=True)

        self.station, self.time = QComboBox(), QComboBox()
        for w, name, wide in ((self.station, "Station", 230), (self.time, "Recording from (UTC)", 110)):
            w.setAccessibleName(name)
            w.setMinimumWidth(wide)
            w.setMaxVisibleItems(18)
        self.station.activated.connect(lambda _i: self._fill_times())
        self.time.activated.connect(lambda _i: None)
        self.show_button = button("Show recording", self.show_recording, tip="Fetches one recording of 15 minutes, about 0.3 MB")
        self.pick = QWidget()
        self.pick.setLayout(row(label("Station", "dim"), self.station, label("From (UTC)", "dim"), self.time, self.show_button, None))
        self.title = label("", "heading", wrap=True)
        self.picture = Waterfall("Solar radio recording: frequency against time")
        self.picture.plot.setFixedHeight(330)
        self.picture_note = label("Brighter is stronger than usual at that frequency. A dashed line is where a listed burst begins, to the minute. A burst of the Sun shows at many stations at the same time. Lines that stay at one frequency, and spots at one station only, "
                                  "are usually radio stations, other transmitters or electrical noise. Drag to move, Ctrl and the mouse wheel to zoom.", "dim", wrap=True)  # fmt: skip
        self.facts = KeyValues(130)
        self.result = padded(self.title, self.picture, self.picture_note, self.facts)
        self.result.hide()
        self.credit = label("Source: e-CALLISTO network, Institute for Data Science FHNW Brugg/Windisch, Switzerland. Free for everybody. Before you use a recording in a publication, or for anything beyond "
                            "looking at it here, the network asks you to contact the people who run the station.", "dim", wrap=True)  # fmt: skip
        top = QWidget()
        top.setLayout(self.days)
        super().__init__(page, padded(intro, top), padded(self.month_title, self.list_note), self.table, padded(label("Recordings of the day", "heading"), self.pick), self.result, padded(self.credit))

    # ---- words -----------------------------------------------------------------------------------
    @staticmethod
    def _begin(b: list[Any]) -> float:
        return jd_of(datetime.strptime(b[0], "%Y%m%d").date(), b[1])

    @staticmethod
    def _hhmm(hours: float) -> str:
        m = round(hours * 60)
        return f"{m // 60:02d}:{m % 60:02d}"

    def foot(self) -> str:
        s = self._day_saved
        return self.dated("e-CALLISTO, list of recordings", s.fetched) if s else "Solar radio recordings of the e-CALLISTO network."

    # ---- choosing --------------------------------------------------------------------------------
    def opened(self) -> None:
        if self.day is None:
            today = datetime.fromordinal(int(self.page.now() - 1721424.5)).date()
            self.show_day(today - timedelta(days=1))

    def show_example(self) -> None:
        self.wanted = (jd_of(date(2024, 5, 14), EXAMPLE[2]), ["GLASGOW"])
        self.show_day(date(2024, 5, 14))

    def _typed(self) -> None:
        day = read_day(self.field.text())
        if day is None or day.year < 2002 or jd_of(day) > self.page.now():
            self.message.show_message("warn", "Enter a day from 2002 until today, for example 2024-05-14.")
            return
        self.wanted = None
        self.show_day(day)

    def _step(self, by: int) -> None:
        if self.day is not None and jd_of(self.day + timedelta(days=by)) <= self.page.now():
            self.wanted = None
            self.show_day(self.day + timedelta(days=by))

    def show_moment(self, jd: float) -> None:
        """From another view: the recordings of this moment."""
        day = datetime.fromordinal(int(jd - 1721424.5)).date()
        self.wanted = (jd, [])
        self.show_day(day)

    def show_burst(self, b: list[Any]) -> None:
        self.wanted = (self._begin(b), b[4])
        self.show_day(datetime.strptime(b[0], "%Y%m%d").date())

    def show_day(self, day: date) -> None:
        self.day = day
        self.field.setText(f"{day:%Y-%m-%d}")
        month = (day.year, day.month)

        def work(client: Client) -> tuple[online.Saved | None, online.Saved | None, str]:
            lists: list[online.Saved | None] = []
            problem = ""
            for ask in (lambda: self._months.get(month) or online.bursts(client, *month), lambda: online.recordings(client, day)):
                try:
                    lists.append(ask())
                except Stopped:
                    raise
                except JbvbsError as exc:
                    lists.append(None)
                    problem = str(exc)
            return lists[0], lists[1], problem

        self.ask("Fetching the lists of this day.", work, lambda found: self._have_day(day, *found), lambda: self.show_day(day))

    def _have_day(self, day: date, bursts: online.Saved | None, names: online.Saved | None, problem: str) -> None:
        self.month_title.setText(f"Listed bursts in {day:%B %Y}")
        if bursts:
            self._months[(day.year, day.month)] = bursts
        rows = bursts.data[::-1] if bursts else []  # the newest first
        self.model.set_rows(rows)
        self.table.setVisible(bool(rows))
        self.list_note.setText(
            "Since 2025 this list is made by a computer program, before that by eye. It can miss bursts and list some that are none." if rows
            else "This month has no list of bursts. Its recordings can still be opened below." if bursts else "The list of bursts could not be fetched.")  # fmt: skip
        self._day_saved = names
        self.names = names.data if names else []
        self._fill_stations()
        if problem:
            self.say(problem, lambda: self.show_day(day))
        self.page.say_foot()
        if self.wanted is not None and self.names and not problem:
            self.show_recording()

    def _fill_stations(self) -> None:
        saw = self.wanted[1] if self.wanted else []
        have = sorted({callisto.NAME.match(n)["station"] for n in self.names}, key=str.lower)  # type: ignore[index]
        if self.wanted:
            have = [s for s in have if self._times(s, self.wanted[0])] or have
        first = [s for s in saw if s in have]
        self.station.clear()
        for s in [*first, *(s for s in have if s not in first)]:
            self.station.addItem(callisto.station_words(s) + (" (saw it)" if s in first else ""), s)
        for w in (self.station, self.time, self.show_button):
            w.setEnabled(bool(have))
        self._fill_times()

    def _times(self, station: str, jd: float | None = None) -> list[str]:
        """The recordings of a station, or only those that hold a moment."""
        mine = [n for n in self.names if callisto.NAME.match(n)["station"] == station]  # type: ignore[index]
        return mine if jd is None else [n for n in mine if 0 <= jd - callisto.start_of(n) < 15.2 / 1440]

    def _fill_times(self) -> None:
        self.time.clear()
        station = self.station.currentData()
        if station is None:
            return
        for n in self._times(station):
            m = callisto.NAME.match(n)
            assert m is not None
            many = sum(callisto.NAME.match(x)["time"] == m["time"] for x in self._times(station)) > 1  # type: ignore[index]
            self.time.addItem(f"{m['time'][:2]}:{m['time'][2:4]}" + (f" ({m['focus']})" if many else ""), n)
        if self.wanted and (hit := self._times(station, self.wanted[0])):
            self.time.setCurrentIndex(self.time.findData(hit[0]))

    def show_recording(self) -> None:
        name = self.time.currentData()
        if name is None:
            return

        def work(client: Client) -> tuple[Path, callisto.Recording]:
            path = online.recording(client, name)
            return path, callisto.read(path)

        self.ask("Fetching the recording, about 0.3 MB.", work, self._have_recording, self.show_recording)

    def _have_recording(self, found: tuple[Path, callisto.Recording]) -> None:
        self.path, self.recording = found
        self.result.show()
        self.fill()
        QTimer.singleShot(50, lambda: self.verticalScrollBar().setValue(self.result.y()))

    def fill(self) -> None:
        r = self.recording
        if r is None:
            return
        utc = self.zone == UTC_TIME
        values, low, high = r.even()
        x = ((r.start - EPOCH) * 86400, (r.end - EPOCH) * 86400)
        self.picture.show_image(values, x, (low, high), "UTC" if utc else "Local time", "Frequency (MHz)", "steps above usual", utc)
        self.title.setText(f"{callisto.station_words(r.station)}, {when_text(r.start, self.zone)} {'UTC' if utc else 'local time'}")
        marks = []
        listed = [b for b in self.model.rows if self._begin(b) < r.end and jd_of(datetime.strptime(b[0], "%Y%m%d").date(), b[2]) + 1 / 1440 > r.start]
        for b in listed:
            line = pg.InfiniteLine((self._begin(b) - EPOCH) * 86400, 90, pen=theme.data_pen(theme.PLOT_SERIES[1], 2, True))
            marks.append(line)
        self.picture.mark(marks)
        self.facts.set_rows([
            ("Covers", f"{r.mhz[0]:.0f} to {r.mhz[-1]:.0f} MHz, {(r.end - r.start) * 1440:.0f} minutes, every {r.step:g} s"),
            ("Listed here", "; ".join(f"{self._hhmm(b[1])} to {self._hhmm(b[2])} UTC, type {b[3]}: {callisto.kind_words(b[3]).lower()}" for b in listed) or "No burst is listed in these minutes"),
            ("Strength", "In the receiver's own steps, not calibrated"),
        ])  # fmt: skip


# ---- hydrogen --------------------------------------------------------------------------------------------------
def moving(v: float) -> str:
    if abs(v) < 3:
        return "hardly moves towards or away from us"
    return f"moves {'away from' if v > 0 else 'towards'} us at {abs(v):.0f} km/s"


def tens(v: float) -> str:
    """8.5 × 10²¹"""
    mantissa, power = f"{v:.1e}".split("e")
    return f"{mantissa} × 10{str(int(power)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


class Hydrogen(PublicView):
    def __init__(self, page: RadioPage):
        self.spectrum: hydrogen.Spectrum | None = None
        self.fetched = 0.0
        intro = label("Cold hydrogen fills the Milky Way and glows at 1420.4 MHz, a wavelength of 21 cm. Click anywhere on the map to see how much there is and how fast it moves.", wrap=True)
        self.map = HydrogenMap()
        self.map.chosen.connect(self.show_spot)
        self.go = kit.menu_button("Go to a place", [(n, lambda a=lon, b=lat: self.show_named(a, b)) for n, lon, lat in NAMED])
        self.wide = QCheckBox("Also look for fast gas")
        self.wide.setToolTip("Up to 470 km/s instead of 210 km/s, for other galaxies and fast clouds. Takes about ten seconds.")
        self.wide.toggled.connect(lambda _on: self.map.at and self.show_spot(*self.map.at))
        self.title = label("", "heading", wrap=True)
        self.answer = label("", "strong", wrap=True)
        self.graph = ZoomPlot(False)
        self.graph.setAccessibleName("Hydrogen signal against speed")
        self.graph.setFixedHeight(280)
        self.facts = KeyValues(150)
        self.result = padded(self.title, self.answer, self.graph, self.facts)
        self.result.hide()
        credit = label("Source: HI4PI survey, made with the radio telescopes at Effelsberg and Parkes (HI4PI Collaboration 2016, A&A 594, A116). Map and cube from CDS, Strasbourg, licence ODbL.", "dim", wrap=True)
        super().__init__(page, padded(intro, row(self.go, self.wide, None)), self.map, self.result, padded(credit))

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.map.setFixedHeight(int(min(max(self.viewport().height() * 0.62, 190), self.viewport().width() / 2, 560)))

    def foot(self) -> str:
        return self.dated("HI4PI survey, all-sky map", self.fetched) if self.fetched else "HI4PI hydrogen survey."

    def opened(self) -> None:
        if self.map.picture is None and not self.busy:
            self.fetch_map()

    def fetch_map(self) -> None:
        def work(client: Client) -> tuple[np.ndarray, float]:
            path, at = hydrogen.sky_file(client)
            sheet = read_sheet(path)
            if sheet is None or sheet.shape[1] % 27 or sheet.shape[0] < sheet.shape[1] // 27 * 29:
                Path(path).unlink(missing_ok=True)
                raise JbvbsError("The map could not be read.")
            return coloured(sheet), at

        self.ask("Fetching the map of the sky, 0.8 MB, once.", work, self._have_map, self.fetch_map)

    def _have_map(self, found: tuple[np.ndarray, float]) -> None:
        self.map.set_picture(found[0])
        self.fetched = found[1]
        self.page.say_foot()

    def show_named(self, lon: float, lat: float) -> None:
        self.wide.blockSignals(True)
        self.wide.setChecked(self.wide.isChecked() or lat < -20 and lon > 100 and lon != 209.0)  # other galaxies move faster than our own gas
        self.wide.blockSignals(False)
        self.show_spot(lon, lat)

    def show_spot(self, lon: float, lat: float) -> None:
        self.map.set_at(lon, lat)
        ra, dec = hydrogen.equatorial(lon, lat)
        wide = self.wide.isChecked()
        self.ask("Fetching the hydrogen of this spot, a few seconds.", lambda c: hydrogen.spectrum(c, ra, dec, wide), self._have, lambda: self.show_spot(lon, lat))

    def _have(self, s: hydrogen.Spectrum) -> None:
        self.spectrum = s
        self.result.show()
        self.fill()
        QTimer.singleShot(50, lambda: self.verticalScrollBar().setValue(self.result.y()))
        if self.map.picture is None:
            self.fetch_map()

    def fill(self) -> None:
        s = self.spectrum
        if s is None:
            return
        lon, lat = hydrogen.galactic(s.ra, s.dec)
        near = min(NAMED, key=lambda n: abs((n[1] - lon + 180) % 360 - 180) + abs(n[2] - lat))
        name = near[0] if abs((near[1] - lon + 180) % 360 - 180) + abs(near[2] - lat) < 0.5 else ""
        self.title.setText((f"{name}: " if name else "") + f"galactic longitude {lon:.1f}°, latitude {lat:+.1f}°")
        peaks = s.peaks()
        if peaks:
            more = f" {len(peaks)} separate clouds or spiral arms stand out." if len(peaks) > 1 else ""
            self.answer.setText(f"The strongest hydrogen here {moving(peaks[0][0])}.{more}")
        else:
            self.answer.setText("Very little hydrogen here: the signal hardly rises above the noise of the survey.")
        g = self.graph
        g.clear()
        theme.style_plot(g, "Speed (km/s): towards us on the left, away on the right", "Signal (K)")
        g.addItem(pg.InfiniteLine(0, 90, pen=pg.mkPen(theme.PLOT_AXIS, width=1)))
        g.plot(s.speed, s.kelvin, pen=theme.data_pen(theme.PLOT_SERIES[0]), connect="finite", antialias=True)
        top = max(float(np.nanmax(s.kelvin)), 1.0)
        for v, k in peaks:
            t = pg.TextItem(f"{v:+.0f}", color=theme.PLOT_TEXT, anchor=(0.5, 1))
            t.setPos(v, k)
            g.addItem(t)
        box = g.getViewBox()
        box.setLimits(xMin=float(s.speed[0]), xMax=float(s.speed[-1]))
        box.setRange(xRange=(float(s.speed[0]), float(s.speed[-1])), yRange=(-0.05 * top, 1.18 * top), padding=0)
        site, up = self.page.site, []
        if site is not None:
            h = float(sky.height_at(s.ra, s.dec, np.array([self.page.now()]), site)[0])
            up = [("Now", f"{h:.0f}° above your horizon" if h > 0 else "Below your horizon")]
        self.facts.set_rows([
            ("Amount", f"{tens(s.total)} hydrogen atoms above each square centimetre, or more where the signal is strongest"),
            ("Seen on Earth at", f"{hydrogen.REST * (1 - peaks[0][0] / hydrogen.LIGHT):.3f} MHz, before the Earth's own motion is counted" if peaks else "1420.406 MHz"),
            ("Right ascension", f"{s.ra:.2f}°, declination {s.dec:+.2f}°"), *up,
            ("Speed", "Relative to the average motion of the stars near the Sun"),
            ("Finest detail", "About a quarter of a degree, half the width of the Moon"), ("Fetched", ago(max(0.0, online.now() - s.fetched))),
        ])  # fmt: skip


# ---- pulsars ---------------------------------------------------------------------------------------------------
def rate_words(p: pulsars.Pulsar) -> str:
    if not p.period:
        return "Not known"
    return f"{1 / p.period:.0f} a second" if p.period < 0.05 else f"{1 / p.period:.1f} a second" if p.period < 0.5 else f"One every {p.period:.2f} s"


def far_words(p: pulsars.Pulsar) -> str:
    if not p.distance:
        return ""
    ly = p.distance * LIGHT_YEARS
    digits = 2 - len(str(int(ly)))
    return f"{round(ly, digits):,.0f} light years"


class Pulsars(PublicView):
    def __init__(self, page: RadioPage):
        self.all: list[pulsars.Pulsar] = []
        self.version, self.fetched = "", 0.0
        self.shapes: dict[str, list[Any]] = {}
        self.pulsar: pulsars.Pulsar | None = None
        self.shape: dict[str, Any] | None = None
        intro = label("A pulsar is the small, heavy rest of an exploded star. It spins, and its beam sweeps past us like that of a lighthouse. Search one, see its pulse and hear how fast it turns.", wrap=True)
        self.get = button("Get the catalogue (1.3 MB, once)", self.fetch, "primary")
        self.start = padded(row(self.get, None))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by name, for example Crab, Vela, B0329+54")
        self.search.setAccessibleName("Search pulsars")
        self.search.setClearButtonEnabled(True)
        self._wait = QTimer(singleShot=True, interval=200)
        self._wait.timeout.connect(self._find)
        self.search.textChanged.connect(lambda _t: self._wait.start())
        self.count = label("", "dim")
        self.table, self.model = simple_table("Pulsars", (
            RowColumn("Name", lambda p: p.name, lambda p: p.name.lower(), width=270, tip=lambda p: p.names),
            RowColumn("Turns", rate_words, lambda p: p.rate, right=True, width=140),
            RowColumn("Distance", far_words, lambda p: p.distance, right=True, width=150, tip=lambda _p: "Often good to a third only"),
            RowColumn("Brightness", lambda p: f"{p.s400:g} mJy" if p.s400 else "", lambda p: p.s400, right=True, width=110, tip=lambda _p: "Average strength at 400 MHz, in thousandths of a jansky"),
            RowColumn("Pulse shape", lambda p: "Yes" if p.j in self.shapes else "", width=100, tip=lambda _p: "Whether the EPN database has a measured one"),
            RowColumn("Catalogue name", lambda p: p.j, width=140),
        ), 220)  # fmt: skip
        self.table.setMaximumHeight(260)
        self.table.clicked.connect(lambda i: self.choose(self.model.rows[i.row()]))
        self.table.activated.connect(lambda i: self.choose(self.model.rows[i.row()]))
        self.title = label("", "heading", wrap=True)
        self.play_button = button("Play its rhythm", self.play, "primary")
        self.stop_button = button("Stop", self.stop)
        self.sound_note = label(pulsars.LABEL, "strong")
        self.graph = ZoomPlot(False)
        self.graph.setAccessibleName("Shape of the pulse over one turn")
        self.graph.setFixedHeight(220)
        self.shape_note = label("", "dim", wrap=True)
        self.facts = KeyValues(130)
        self.result = padded(self.title, row(self.play_button, self.stop_button, self.sound_note, None), self.graph, self.shape_note, self.facts)
        self.result.hide()
        self.found = QWidget()
        self.found.setLayout(column(padded(self.search, self.count), self.table, self.result, spacing=0))
        self.found.hide()
        credit = label("Sources: ATNF Pulsar Catalogue (Manchester et al. 2005, AJ 129, 1993; https://www.atnf.csiro.au/research/pulsar/psrcat) and, for pulse shapes, the EPN Database of Pulsar Profiles, "
                       "Jodrell Bank, with the authors named beside each shape.", "dim", wrap=True)  # fmt: skip
        super().__init__(page, padded(intro), self.start, self.found, padded(credit))

    def foot(self) -> str:
        return self.dated(f"ATNF Pulsar Catalogue, version {self.version}", self.fetched) if self.version else "ATNF Pulsar Catalogue."

    def opened(self) -> None:
        if not self.all and not self.busy and online.load("pulsars") is not None:
            self.fetch()

    def closed(self) -> None:
        self.stop()

    def fetch(self, pressed: bool = False) -> None:
        def work(client: Client) -> tuple[str, list[pulsars.Pulsar], float, dict[str, Any], str]:
            s = online.catalogue(client, pressed)
            try:
                shapes, problem = online.shapes(client, pressed).data, s.problem
            except Stopped:
                raise
            except JbvbsError as exc:
                shapes, problem = {}, f"The list of pulse shapes could not be fetched. {exc}"
            return s.data["version"], pulsars.pulsars(s.data), s.fetched, shapes, problem

        self.ask("Getting the catalogue ready.", work, self._have, lambda: self.fetch(pressed))

    def _have(self, found: tuple[str, list[pulsars.Pulsar], float, dict[str, Any], str]) -> None:
        self.version, self.all, self.fetched, self.shapes, problem = found
        self.start.hide()
        self.found.show()
        self._find()
        if problem:
            self.say(problem, lambda: self.fetch(True))
        self.page.say_foot()

    def _find(self) -> None:
        rows = pulsars.search(self.all, self.search.text())
        self.model.set_rows(rows)
        self.count.setText(f"{len(rows):,} of {len(self.all):,} pulsars" + ("" if self.search.text().strip() else ". The well-known ones come first, then the brightest."))

    def choose(self, p: pulsars.Pulsar) -> None:
        self.stop()
        self.pulsar, self.shape = p, None
        self.result.show()
        self.fill()
        best = pulsars.best_shape(self.shapes.get(p.j, ()))
        if best is not None:
            self.ask("Fetching the shape of its pulse.", lambda c: online.shape(c, best[0]), self._have_shape, lambda: self.choose(p))
        else:
            self.give_up()
            self.message.hide()
        QTimer.singleShot(50, lambda: self.verticalScrollBar().setValue(self.found.y() + self.table.y()))

    def _have_shape(self, s: online.Saved) -> None:
        self.shape = s.data
        self.stop()
        self.fill()

    def fill(self) -> None:
        p, s = self.pulsar, self.shape
        if p is None:
            return
        self.title.setText(p.name)
        self.play_button.setEnabled(bool(p.period))
        self.graph.setVisible(s is not None)
        if s is not None:
            y = np.array(s["y"])
            theme.style_plot(self.graph, "Part of one turn", "Strength", grid=False)
            self.graph.clear()
            self.graph.plot(np.arange(len(y)) / len(y), y, pen=theme.data_pen(theme.PLOT_SERIES[0]), antialias=True)
            self.graph.getAxis("left").setTicks([])
            self.graph.getViewBox().setRange(xRange=(0, 1), yRange=(min(float(y.min()), 0) - 0.05, 1.08), padding=0)
            r = s["ref"]
            paper = " ".join(x for x in (r["authors"], r["year"], r["journal"], r["volume"], r["page"]) if x)
            terms = {"c_l_ccby": "Licence CC BY.", "EPN-legacy": "From the original EPN collection."}.get(s["license"], "")
            self.shape_note.setText(f"Measured at {s['mhz']:.0f} MHz. {paper}. {terms}".replace("..", "."))
        else:
            self.shape_note.setText("" if self.busy else "The EPN database has no measured shape for this one, so none is shown." if self.shapes else "")
        tone = p.period is not None and 1 / p.period >= pulsars.TONE
        kind = "its pulse shape" if s else "a simple click, not its real shape"
        self.sound_note.setText(pulsars.LABEL)
        self.sound_note.setToolTip(f"Made from its period and {kind}")
        rows = [("Turns", rate_words(p) + (". So fast that the pulses become a tone." if tone else ".")), ("The sound", f"Made on this computer from its real period and {kind}.")]
        if p.period:
            rows.append(("Period", f"{p.period:.9g} s" + (f", {p.slowing * 86400 * 365.25 * 1e9:.3g} ns longer each year" if p.slowing and p.slowing > 0 else "")))
        rows += [(a, b) for a, b in (
            ("Distance", far_words(p) + ", often good to a third only" if p.distance else ""), ("In", place_words(p.place)),
            ("Brightness", ", ".join(f"{v:g} mJy at {f} MHz" for v, f in ((p.s400, 400), (p.s1400, 1400)) if v)),
            ("Dispersion", f"{p.dm:g}: low notes arrive later, delayed by the gas on the way" if p.dm else ""),
            ("Where", f"Right ascension {p.ra:.2f}°, declination {p.dec:+.2f}°" if p.ra is not None and p.dec is not None else ""),
        ) if b]  # fmt: skip
        self.facts.set_rows(rows)

    # ---- sound -----------------------------------------------------------------------------------
    def play(self) -> None:
        p = self.pulsar
        if p is None or not p.period:
            return
        path = online.folder() / "pulse.wav"
        try:
            self.stop()
            online.write(path, pulsars.wav(pulsars.sound(p.period, self.shape["y"] if self.shape else None, p.width / 1000 if p.width else None)))
            play_file(path)
        except (OSError, RuntimeError) as exc:
            self.message.show_message("warn", f"The sound could not be played. {exc}")

    @staticmethod
    def stop() -> None:
        play_file(None)

    def hideEvent(self, event: Any) -> None:
        self.stop()
        super().hideEvent(event)


def place_words(text: str) -> str:
    """The remnant or cluster out of a list such as "SNR:Crab[ab12],GC:Terzan5"."""
    import re

    kinds = {"SNR": "Remnant", "GC": "Globular cluster", "PWN": "Nebula", "EXGAL": "Another galaxy:"}
    found = re.findall(r"(SNR|GC|PWN|EXGAL):([^,\[(]+)", text)
    return ", ".join(f"{kinds[k]} {n.replace('_', ' ').strip()}" for k, n in found[:2])


def play_file(path: Path | None) -> None:
    """Over and over until the next call. Only Windows has a player built in."""
    import sys

    if sys.platform != "win32":
        if path is not None:
            raise RuntimeError("Sound works on Windows only.")
        return
    import winsound

    if path is None:
        winsound.PlaySound(None, 0)
    else:
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP | winsound.SND_NODEFAULT)
