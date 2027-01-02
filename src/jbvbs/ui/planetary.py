"""Planetary page: which planets are worth a look, what Jupiter's moons and Red Spot do, and what comes next. For planning."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QLineEdit, QSizePolicy, QSlider, QStackedWidget, QWidget

from ..catalogues.client import Client
from ..catalogues.services import Service
from ..core.errors import JbvbsError
from ..planetary import jupiter as jup
from ..planetary import maps, redspot, tonight, upcoming, views
from ..planetary import theory as th
from . import globe, icons, kit, palettes, theme
from . import planet_view as pv
from .background import Latest, run
from .choices import Choice, ChoiceMenu, Segments
from .context import AppContext
from .fit_row import FitRow
from .page import Page
from .place import UNKNOWN, TownField
from .registry import PageEntry
from .rows import RowColumn, RowsModel
from .sky_events import LOCAL, UTC_TIME, moment, when_text
from .sky_lists import now_jd
from .widgets import (
    Columns,
    Dialog,
    KeyValues,
    Scroll,
    button,
    column,
    hline,
    inform,
    label,
    make_table,
    plain_tip,
    row,
    tool,
)

PLANETS, MOON, MERCURY, VENUS, MARS, JUPITER = "planets", "moon", "mercury", "venus", "mars", "jupiter"
SATURN, URANUS, NEPTUNE, COMING = "saturn", "uranus", "neptune", "coming"
BODIES = (MOON, MERCURY, VENUS, MARS, JUPITER, SATURN, URANUS, NEPTUNE)
CHIPS = [(PLANETS, "What's up"), *((k, k.capitalize()) for k in BODIES), (COMING, "Coming up")]
# latitude and longitude east of places on Mars, from the IAU's gazetteer
MARS_PLACES = {
    "Syrtis Major": (8.4, 69.5), "Hellas": (-42.4, 70.5), "Olympus Mons": (18.65, 226.2), "Valles Marineris": (-13.9, 300.8),
    "Meridiani": (-0.03, 356.87), "Acidalia": (49.76, 339.26), "Elysium Mons": (25.02, 147.21), "Argyre": (-49.7, 316.0),
    "Utopia": (46.7, 117.5),
}  # fmt: skip
CAPTIONS = {
    VENUS: pv.CAPTION + " The clouds go around Venus in about four days, so their pattern is not today's.",
    URANUS: "Its real colour, shape and tilt. No map: its details are too faint to see.",
    NEPTUNE: "Its real colour, shape and tilt. No map: its details are too faint to see.",
}
# radii of the moons that a small telescope shows
SATURN_KM = {"Tethys": 531.0, "Dione": 561.4, "Rhea": 763.5, "Titan": 2574.7}
SUN_WARNING = "Never sweep for it with binoculars or a telescope while the Sun is up: one glimpse of the Sun can blind you."
SPANS = [(1, "Tonight"), (7, "7 days"), (30, "30 days")]
VERDICTS = {tonight.YES: "Yes", tonight.MAYBE: "Maybe", tonight.NO: "No"}
SPEEDS = {JUPITER: 600.0, MARS: 1800.0}  # seconds that go by in one while playing
SLOW_ONES = 7200.0  # for the others, which hardly change within hours
OLD_AFTER = 1200  # seconds: then the page works everything out again
SPOT_SERVICE = Service("redspot", "Red Spot position", (redspot.LIST_URL,))
Site = tuple[float, float]


def name_of(planet: str) -> str:
    return "the Moon" if planet == "moon" else planet.capitalize()


def clock(jd: float, system: str) -> str:
    return f"{moment(jd + 30 / 86400, system):%H:%M}"


def day(jd: float, system: str) -> str:
    t = moment(jd + 30 / 86400, system)
    return f"{t:%a} {t.day} {t:%b}"


def sky(altitude: float, sun: float) -> str:
    if altitude < 0:
        return "Below the horizon"
    return f"{altitude:.0f}° high, {'dark' if sun <= -12 else 'twilight' if sun <= -6 else 'dusk or dawn' if sun < -0.8 else 'daylight'}"


# ---- rows ----------------------------------------------------------------------------------------
@dataclass(slots=True)
class EventRow:
    e: jup.Event
    altitude: float | None = None
    sun: float | None = None

    @property
    def visible(self) -> bool:
        return self.altitude is not None and self.sun is not None and self.altitude >= 10 and self.sun <= -6

    @property
    def what(self) -> str:
        e = self.e
        if e.moon < 0:
            return "The Red Spot faces us"
        moon = th.JUPITER_MOONS[e.moon]
        return {jup.TRANSIT: f"{moon} crosses in front of Jupiter", jup.SHADOW: f"{moon}'s shadow crosses Jupiter",
                jup.ECLIPSE: f"{moon} is dark, in Jupiter's shadow", jup.OCCULTATION: f"{moon} is behind Jupiter"}[e.kind]  # fmt: skip


def event_rows(events: Sequence[jup.Event], site: Site | None) -> list[EventRow]:
    """With the best moment of each at the site: of a moon that vanishes only the two ends can be watched."""
    if site is None or not events:
        return [EventRow(e) for e in events]
    when = []
    for e in events:
        if e.kind in (jup.ECLIPSE, jup.OCCULTATION):
            ends = [t for t, hidden in ((e.begin, e.hidden_begin), (e.end, e.hidden_end)) if not hidden] or [e.begin]
            when.append(np.resize(ends, 5))
        else:
            when.append(np.linspace(e.begin, e.end, 5))
    t = np.concatenate(when)
    order = np.argsort(t)
    up, sun = np.empty(len(t)), np.empty(len(t))
    up[order], sun[order] = tonight.height("jupiter", t[order], site), tonight.height("sun", t[order], site)
    out = []
    for i, e in enumerate(events):
        a, s = up[5 * i : 5 * i + 5], sun[5 * i : 5 * i + 5]
        k = int(np.where(s <= -6, a, a - 200).argmax())
        out.append(EventRow(e, float(a[k]), float(s[k])))
    return out


@dataclass(slots=True)
class ComingRow:
    c: upcoming.Coming
    good: tuple[float, float] | None = None

    @property
    def what(self) -> str:
        c = self.c
        who = " and ".join(name_of(n) for n in c.names)
        who = who[0].upper() + who[1:]
        return {
            upcoming.OPPOSITION: f"{who} at opposition", upcoming.CONJUNCTION: f"{who} behind the Sun", upcoming.SUPERIOR: f"{who} behind the Sun",
            upcoming.INFERIOR: f"{who} between us and the Sun", upcoming.PAIR: f"{who} close together", upcoming.MOON_PAIR: f"{who} close together",
            upcoming.ELONGATION: f"{who} furthest from the Sun",
        }[c.kind]  # fmt: skip

    @property
    def about(self) -> str:
        c = self.c
        if c.degrees is not None and c.kind != upcoming.ELONGATION:
            return f"{c.degrees:.1f}° apart" if c.degrees >= 1 else f"{c.degrees * 60:.0f}′ apart"
        if c.kind == upcoming.ELONGATION:
            return f"{c.degrees:.0f}° from the Sun, in the {'evening' if c.evening else 'morning'}"
        return "Closest, brightest and up all night" if c.kind == upcoming.OPPOSITION else "Lost in the Sun's glare around then"


@dataclass(slots=True)
class Result:
    site: Site | None
    days: int
    start: float
    end: float
    planets: list[tonight.Tonight]
    night: tonight.Night | None
    events: list[EventRow]
    coming: list[ComingRow]
    source: th.Theory  # of Jupiter over this time: the drawing asks the same one as the list of events


def site_of(ctx: AppContext) -> Callable[[], Site | None]:
    """Asks the database, so call the result away from the interface."""
    store, ds, settings = ctx.store, ctx.dataset_id, ctx.settings

    def find() -> Site | None:
        from ..photometry.timing import observer_site

        found = observer_site(store.exposures(ds) if ds is not None else [], settings)
        return (found.lat_deg, found.lon_deg) if found else None

    return find


def work_out(site: Site | None, days: int, now: float, spot: redspot.Spot, wanted: Callable[[], bool] = lambda: True) -> Result:
    start, end, planets, night = now, now + days, [], None
    if site:
        night = tonight.night_of(now, site)
        if days == 1:
            night, planets = tonight.tonight(tonight.worth_planning(now, site), site)
            end = float(night.jd[-1])
            for p in planets:
                if p.visible and p.up and p.up[-1][1] < now:
                    p.verdict, p.reason = tonight.NO, "Already over for tonight."
        else:
            planets = tonight.best_nights(now, site, days)
    if not wanted():
        return Result(site, days, start, end, planets, night, [], [], th.THEORY)
    source = jup.source_for(start, end)
    events = event_rows(jup.events(start, end, spot, wanted, source), site)
    coming = [ComingRow(c, upcoming.good_time(c, site) if site and c.kind not in (upcoming.CONJUNCTION, upcoming.INFERIOR, upcoming.SUPERIOR) else None)
              for c in upcoming.coming(start, end - start, site)] if wanted() else []  # fmt: skip
    return Result(site, days, start, end, planets, night, events, coming, source)


# ---- small parts -----------------------------------------------------------------------------------
class PlaceForm(QWidget):
    """Asks for latitude and longitude, and stores them where the settings page does."""

    def __init__(self, ctx: AppContext, why: str = "When a planet is up depends on where you are."):
        super().__init__()
        self.ctx = ctx
        self.town, self.lat, self.lon = TownField(), QLineEdit(), QLineEdit()
        self.town.found.connect(self._found)
        self.town.returnPressed.connect(self.save)
        for w, name, hint in ((self.lat, "Latitude", "Latitude, south is minus"), (self.lon, "Longitude", "Longitude, west is minus")):
            w.setAccessibleName(name)
            w.setPlaceholderText(hint)
            w.setMinimumWidth(190)
            w.returnPressed.connect(self.save)
        self.problem = label(role="error", wrap=True)
        self.problem.hide()
        self.setLayout(column(
            label("Where do you observe from?", "title", wrap=True),
            label(why + " Type a town near you and choose it. Within some 50 km is close enough. It stays on this computer.", "dim", wrap=True),
            row(self.town, None),
            label("Not in the list? Enter your place in degrees, for example 51.5 and -0.1 for London. Any map application shows these two numbers.", "dim", wrap=True),
            row(self.lat, self.lon, None), self.problem, row(button("Save my place", self.save, "primary"), None), None,
            spacing=theme.S3, margins=(theme.S5, theme.S5, theme.S5, theme.S5)))  # fmt: skip

    def _found(self, lat: float, lon: float) -> None:
        self.lat.setText(f"{lat:g}")
        self.lon.setText(f"{lon:g}")
        self.problem.hide()

    def save(self) -> None:
        from .settings_page import parse_site

        if self.town.text().strip():
            at = self.town.place()
            if at is None:
                self.problem.setText(UNKNOWN)
                self.problem.show()
                return
            self._found(*at)
        (lat, lon, _), problem = parse_site(self.lat.text().replace(",", "."), self.lon.text().replace(",", "."), "")
        if problem is None and lat is None:
            problem = "Type a town, or enter both numbers."
        if problem is None:
            cfg = self.ctx.settings
            before = cfg.site_lat_deg, cfg.site_lon_deg
            cfg.site_lat_deg, cfg.site_lon_deg = lat, lon
            try:
                cfg.save()
            except OSError as exc:
                cfg.site_lat_deg, cfg.site_lon_deg = before
                problem = f"Your place could not be stored. {exc.strerror}"
        self.problem.setText(problem or "")
        self.problem.setVisible(bool(problem))
        if problem is None:
            self.ctx.settings_changed.emit()


class TimeBar(QWidget):
    """The moment that the drawings show: now, moving along, or one chosen with the slider."""

    moved = Signal()
    wants_next = Signal()

    def __init__(self, flip: Choice, step: int = 10, step_name: str = "Ten minutes") -> None:
        super().__init__()
        self.start, self.end, self.jd, self.live, self.system = now_jd(), now_jd() + 1, now_jd(), True, LOCAL
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Time shown in the drawing")
        self.slider.setSingleStep(60)
        self.slider.setPageStep(3600)
        self.slider.valueChanged.connect(self._slid)
        self.text = label(role="strong")
        self.text.setFont(theme.ui_font(13, tabular=True))
        self.play = button("Play", self.toggle, icon="play", tip="Let time run fast")
        self.speed = SPEEDS[JUPITER]
        self.play.setMinimumWidth(92)
        self.now = button("Now", self.go_live, "quiet", tip="Show this moment and keep up with it")
        self.now.setCheckable(True)
        self.next = button("Next event", self.wants_next.emit, "quiet", tip="Go to the next time a moon appears, vanishes or crosses, or the Red Spot comes round")
        self.back = tool("previous", f"{step_name} earlier", lambda: self.show_moment(self.jd - step / 1440))
        self.on = tool("next", f"{step_name} later", lambda: self.show_moment(self.jd + step / 1440))
        self.flip = button("Flip", None, "quiet", icon="flip", tip="Turn the picture to match the view through your telescope")
        self.flip.setMenu(ChoiceMenu(flip, self.flip))
        self.setLayout(column(row(self.text, None, self.back, self.play, self.on, self.now, self.next, self.flip, spacing=theme.S1), self.slider, spacing=2,
                              margins=(theme.S4, theme.S1, theme.S4, theme.S2)))  # fmt: skip
        self._clock = QTimer(self, interval=20_000)
        self._clock.timeout.connect(self._tick)
        self._clock.start()
        self._film = QTimer(self, interval=33)
        self._film.setTimerType(Qt.TimerType.PreciseTimer)
        self._film.timeout.connect(self._run)
        self._last = 0.0

    @property
    def playing(self) -> bool:
        return self._film.isActive()

    def set_span(self, start: float, end: float) -> None:
        self.start, self.end = start, end
        if not self.live:
            self.jd = min(max(self.jd, start), end)
        self._show()

    def set_system(self, system: str) -> None:
        self.system = system
        self._show()

    def go_live(self) -> None:
        self.stop()
        self.live, self.jd = True, now_jd()
        self._show()
        self.moved.emit()

    def show_moment(self, jd: float) -> None:
        self.live, self.jd = False, min(max(jd, self.start), self.end)
        self._show()
        self.moved.emit()

    def toggle(self) -> None:
        if self.playing:
            self.stop()
            return
        if self.jd >= self.end - 1 / 86400:
            self.jd = self.start
        self._last = time.monotonic()
        self._film.start()
        self._say_play("Pause", "pause")

    def stop(self) -> None:
        if self.playing:
            self._film.stop()
            self._say_play("Play", "play")

    def _say_play(self, text: str, icon: str) -> None:
        self.play.setText(text)
        self.play.setIcon(icons.icon(icon, theme.TEXT_DIM))

    def _run(self) -> None:
        now = time.monotonic()
        passed, self._last = min(now - self._last, 0.25), now
        self.show_moment(self.jd + passed * self.speed / 86400)
        if self.jd >= self.end:
            self.stop()

    def hideEvent(self, event: Any) -> None:
        self.stop()
        super().hideEvent(event)

    def _tick(self) -> None:
        if self.live and self.isVisible():
            self.go_live()

    def _slid(self, seconds: int) -> None:
        self.stop()
        self.show_moment(self.start + seconds / 86400)

    def _show(self) -> None:
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(1, round((self.end - self.start) * 86400)))
        self.slider.setValue(round((self.jd - self.start) * 86400))
        self.slider.blockSignals(False)
        self.now.setChecked(self.live)
        other = UTC_TIME if self.system == LOCAL else LOCAL
        names = {LOCAL: "local", UTC_TIME: "UTC"}
        year = f"{moment(self.jd, self.system):%Y}"
        year = "" if year == f"{moment(now_jd(), self.system):%Y}" else f" {year}"
        self.text.setText(f"{day(self.jd, self.system)}{year}, {clock(self.jd, self.system)} {names[self.system]}  ({clock(self.jd, other)} {names[other]})")


class PictureScroll(Scroll):
    """A page that begins with a picture. The picture takes what the window has to give, and the rest starts below it."""

    def __init__(self, inner: QWidget, picture: QWidget, share: float = 0.62, below: int = 0):
        super().__init__(inner)
        self.picture, self.share, self.below = picture, share, below

    def set_below(self, below: int) -> None:
        self.below = below
        self._fit()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        room = self.viewport().height()
        self.picture.setFixedHeight(int(min(max(room * self.share, 160, min(room - self.below, 330)), 620)))


def padded(*items: Any, spacing: int = theme.S3) -> QWidget:
    w = QWidget()
    w.setLayout(column(*items, spacing=spacing, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))
    return w


class SpotDialog(Dialog):
    def __init__(self, parent: QWidget, ctx: AppContext, spot: redspot.Spot):
        super().__init__(parent, "Position of the Great Red Spot",
                         "The Red Spot drifts through Jupiter's clouds, so its position has to be measured again and again. Enter a newer one, "
                         "for example from JUPOS or Sky & Telescope: its longitude in System II and the day it was measured.", "Save")  # fmt: skip
        self.ctx, self.spot = ctx, spot
        self.lon, self.on = QLineEdit(f"{spot.longitude:g}"), QLineEdit(spot.on)
        self.lon.setAccessibleName("Longitude in System II, degrees")
        self.on.setAccessibleName("Measured on, year-month-day")
        self.look = button("Look for a newer one online", self.look_online)
        self.note = label(role="dim", wrap=True)
        self.fields.addLayout(row(label("Longitude (System II)", "dim"), self.lon, label("Measured on", "dim"), self.on))
        self.fields.addLayout(row(self.look, None))
        self.fields.addWidget(self.note)
        if not ctx.settings.online_enabled:
            self.look.setEnabled(False)
            self.note.setText("Online lookups are switched off in Settings, so only a position you type in can be used.")
        self.validate = self._check

    def _check(self) -> str | None:
        try:
            typed = redspot.checked(self.lon.text(), self.on.text())
            if (typed.longitude, typed.on) != (self.spot.longitude, self.spot.on):
                self.spot = typed
            if self.spot.on < redspot.DEFAULT.on:
                return f"The application already knows a newer position, from {redspot.DEFAULT.on}."
            redspot.save(self.spot)
        except (JbvbsError, OSError) as exc:
            return str(exc)
        return None

    def look_online(self) -> None:
        store, settings = self.ctx.store, self.ctx.settings
        self.look.setEnabled(False)
        self.note.setText("Looking")

        def work() -> redspot.Spot:
            today = datetime.now(UTC).date()
            return Client(store, settings).download(SPOT_SERVICE, {}, lambda text: redspot.read_list(text, today))

        run(self, work, self._found, self._not_found)

    def _found(self, s: redspot.Spot) -> None:
        self.look.setEnabled(True)
        if s.on <= self.spot.on:
            self.note.setText(f"The newest one online is from {s.on}, not newer than the one in use.")
            return
        self.spot = s
        self.lon.setText(f"{s.longitude:g}")
        self.on.setText(s.on)
        self.note.setText(f"Found: {s.longitude:g}° on {s.on}, from {s.source}. Press Save to use it.")

    def _not_found(self, exc: Exception) -> None:
        self.look.setEnabled(True)
        self.note.setText(f"That did not work: {exc}")


# ---- the page --------------------------------------------------------------------------------------
class PlanetaryPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.result: Result | None = None
        self.spot = redspot.load()
        self._made = 0.0
        self._bests: list[upcoming.Coming] = []
        self._more = Latest(self)
        self.span = Choice("Show", SPANS, "planets.span", 1)
        self.system = Choice("Times", [(LOCAL, "Local time"), (UTC_TIME, "UTC")], "planets.system")
        self.view = Choice("Drawings", pv.VIEWS, "planets.view")
        self._build_top()

        self.message = kit.Banner()
        self.chips = kit.ChipRow("Planet")
        self.chips.set_chips([(k, t, None) for k, t in CHIPS], kit.recall("planets.page", PLANETS))
        self.chips.chosen.connect(self._show_view)
        self.visible = QCheckBox("Only what I can see from my place")
        self.visible.setChecked(bool(kit.recall("planets.visible", False)))
        self.visible.toggled.connect(self._visible_toggled)
        self.top.layout().insertWidget(1, self.visible)
        self.top.refit(again=True)
        head = QWidget()
        head.setLayout(column(self.chips, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))

        self.time = TimeBar(self.view)
        self.time.set_system(self.system.key)
        self.time.moved.connect(self._draw)
        self.time.wants_next.connect(self._next_event)
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        body = self._build_body()
        self.pages = {**dict.fromkeys(BODIES, body), PLANETS: self._build_planets(), JUPITER: self._build_jupiter(), COMING: self._build_coming()}
        for w in dict.fromkeys(self.pages.values()):
            self.stack.addWidget(w)
        self.status = label(role="faint")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        foot = QWidget()
        foot.setLayout(row(self.status, margins=(theme.S4, 6, theme.S4, 6)))
        for w in (self.message, head, hline(), self.time, self.stack, hline(), foot):
            self.body.addWidget(w)
        self.body.setStretch(4, 1)
        self.veil = kit.Veil(self.stack)

        self.span.changed.connect(self._work)
        self.system.changed.connect(self._system_changed)
        self.view.changed.connect(self._turn)
        ctx.settings_changed.connect(self._settings_changed)
        self._clock = QTimer(self, interval=60_000)
        self._clock.timeout.connect(self._look_again)
        self._clock.start()
        self._show_view(self.chips.key)

    # ---- construction ----------------------------------------------------------------------------
    def _build_top(self) -> None:
        self.span_buttons = Segments(self.span)
        self.more = kit.more_button()
        menu = self.more.menu()
        menu.addMenu(ChoiceMenu(self.system, self.more))
        kit.fill_menu(menu, [None, ("Red Spot position", self.edit_spot), ("My place", self.edit_place), ("About these times", self._about), ("Map credits", self._credits)])
        self.top = FitRow(self.span_buttons, None, self.more, steps=(lambda: None,))
        self.tool_row.addWidget(self.top, 1)

    def _table(self, name: str, columns: Sequence[RowColumn]) -> tuple[Any, RowsModel]:
        model = RowsModel(columns)
        t = make_table(model)
        t.setSelectionMode(t.SelectionMode.SingleSelection)
        t.setAccessibleName(name)
        t.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        for i, c in enumerate(columns):
            t.setColumnWidth(i, c.width)
        return t, model

    def _build_planets(self) -> QWidget:
        def up(p: tonight.Tonight) -> str:
            return " and ".join(f"{clock(a, self.system.key)} to {clock(b, self.system.key)}" for a, b in p.up) or "Not while the Sun is down"

        def best(p: tonight.Tonight) -> str:
            return "Not in the dark" if p.best is None else clock(p.best, self.system.key)

        rank = {tonight.YES: 0, tonight.MAYBE: 1, tonight.NO: 2}
        self.planet_table, self.planet_model = self._table("Planets tonight", (
            RowColumn("Planet", lambda p: name_of(p.name), lambda p: th.PLANETS.index(p.name), width=84),
            RowColumn("Worth a look?", lambda p: VERDICTS[p.verdict], lambda p: rank[p.verdict], width=104, tip=lambda p: p.reason),
            RowColumn("Why", lambda p: p.reason, width=330, tip=lambda p: p.reason),
            RowColumn("Night", lambda p: "Tonight" if self._is_tonight(p) else day(float(p.night.jd[0]), LOCAL), lambda p: float(p.night.jd[0]), width=92),
            RowColumn("Up", up, lambda p: p.up[0][0] if p.up else None, width=184, tip=lambda _p: "While the Sun is down"),
            RowColumn("Best at", best, lambda p: p.best, width=112, tip=lambda _p: "When it is highest while the sky is dark enough for it"),
            RowColumn("Height", lambda p: "" if p.best is None else f"{p.best_altitude:.0f}°", lambda p: p.best_altitude, right=True, width=70,
                      tip=lambda _p: "Above the horizon at that time. Straight overhead is 90°."),
            RowColumn("Size", lambda p: f"{p.look.size[0]:.1f}″", lambda p: float(p.look.size[0]), right=True, width=70,
                      tip=lambda _p: "Apparent diameter in arcseconds. Jupiter reaches about 50, the Moon is about 1,800."),
        ))  # fmt: skip
        self.planet_table.activated.connect(lambda i: self._open_planet(self.planet_model.rows[i.row()].name))
        self.planet_table.doubleClicked.connect(lambda i: self._open_planet(self.planet_model.rows[i.row()].name))
        self.planets_none = label("No planet is up in the dark.", "dim", wrap=True)
        shown = QWidget()
        shown.setLayout(column(self.planets_none, self.planet_table, spacing=0))
        self.place = PlaceForm(self.ctx)
        self.planet_stack = QStackedWidget()
        self.planet_stack.addWidget(shown)
        self.planet_stack.addWidget(Scroll(self.place))
        return self.planet_stack

    def _build_jupiter(self) -> QWidget:
        self.jupiter = pv.GlobeView("Jupiter and what its moons do in front of it and behind it")
        self.strip = pv.MoonStrip("Jupiter", 27.6)
        self.strip.setFixedHeight(110)
        self.spot_info = tool("info", "", self.edit_spot)
        self.spot_info.setParent(self.jupiter)
        self.spot_info.move(8, 6)
        self.spot_info.setAccessibleName("About the Red Spot's position")
        self.spot_text = label(role="warn", wrap=True)
        self.spot_button = button("Update", self.edit_spot, "quiet", tip="Enter a newer position of the Red Spot, or look for one")
        self.kinds = kit.ChipRow("Kind of event")
        self.kinds.key = kit.recall("planets.kind", "")
        self.kinds.chosen.connect(lambda k: (kit.remember("planets.kind", k), self._fill_events()))
        self.event_columns = (
            RowColumn("Begins", lambda r: self._edge(r, True), lambda r: r.e.begin, width=176, tip=lambda r: self._edge_tip(r, True)),
            RowColumn("Ends", lambda r: self._edge(r, False), lambda r: r.e.end, width=176, tip=lambda r: self._edge_tip(r, False)),
            RowColumn("What happens", lambda r: r.what, width=270),
            RowColumn("At your place", lambda r: "" if r.altitude is None else sky(r.altitude, r.sun), lambda r: r.altitude, width=170,
                      tip=lambda _r: "Jupiter's height and the state of the sky at the best moment of the event"),
        )  # fmt: skip
        self.event_table, self.event_model = self._table("Events at Jupiter", self.event_columns)
        self.event_table.clicked.connect(lambda i: self._show_event(self.event_model.rows[i.row()]))
        self.event_table.activated.connect(lambda i: self._show_event(self.event_model.rows[i.row()]))
        self.spot_row = QWidget()
        self.spot_row.setLayout(row(self.spot_text, self.spot_button, margins=(theme.S4, theme.S1, theme.S3, theme.S1)))
        self.spot_row.layout().setStretch(0, 1)
        chips = QWidget()
        chips.setLayout(row(self.kinds, margins=(theme.S4, theme.S1, theme.S4, theme.S2)))
        inner = QWidget()
        dark = pv.Night()
        dark.setLayout(column(self.jupiter, self.strip, spacing=0))
        inner.setLayout(column(dark, self.spot_row, chips, self.event_table, spacing=0))
        self.event_table.setMinimumHeight(240)
        return PictureScroll(inner, self.jupiter, below=110)

    def _build_body(self) -> QWidget:
        """One page for the Moon and every planet but Jupiter: the globe, and what there is to say about it below."""
        self.globe = pv.GlobeView()
        self.saturn_strip = pv.MoonStrip("Saturn", 22)
        self.saturn_strip.setFixedHeight(110)
        self.first_head, self.second_head = label("Now", "heading"), label("", "heading")
        self.first, self.second = KeyValues(150), KeyValues(150)
        self.body_note = label("", "warn", wrap=True)
        self.note_box = padded(self.body_note)
        dark = pv.Night()
        dark.setLayout(column(self.globe, self.saturn_strip, spacing=0))
        inner = QWidget()
        inner.setLayout(column(dark, self.note_box, Columns(padded(self.first_head, self.first), padded(self.second_head, self.second)), None, spacing=0))
        self.body_page = PictureScroll(inner, self.globe, share=0.68)
        return self.body_page

    def _build_coming(self) -> QWidget:
        def seen(r: ComingRow) -> str:
            if self.result is None or self.result.site is None:
                return ""
            return f"{when_text(r.good[0], self.system.key)}, {r.good[1]:.0f}° high" if r.good else "Not to be seen"

        self.coming_table, self.coming_model = self._table("What comes next", (
            RowColumn("When", lambda r: when_text(r.c.jd, self.system.key), lambda r: r.c.jd, width=176),
            RowColumn("What happens", lambda r: r.what, width=250),
            RowColumn("Details", lambda r: r.about, width=250),
            RowColumn("Best seen from your place", seen, lambda r: r.good[1] if r.good else None, width=250),
        ))  # fmt: skip
        self.coming_none = label("Nothing in this time. Choose a longer one above.", "dim", wrap=True)
        self.coming_table.setMinimumHeight(190)
        self.next_best = KeyValues(110)
        inner = QWidget()
        inner.setLayout(column(padded(self.coming_none), self.coming_table, padded(label("Next time each planet is at its best", "heading"), self.next_best), spacing=0))
        inner.layout().setStretch(1, 1)
        self.coming_none_box = inner.layout().itemAt(0).widget()
        return Scroll(inner)

    # ---- working it out --------------------------------------------------------------------------
    def refresh(self) -> None:
        self.show_content()
        if self.result is None or time.monotonic() - self._made > OLD_AFTER:
            self._work()

    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self._work()  # its files may name another site

    def _settings_changed(self) -> None:
        self._made = 0.0
        if self.isVisible():
            self._work()

    def _look_again(self) -> None:
        if self.isVisible() and time.monotonic() - self._made > OLD_AFTER:
            self._work()

    def _work(self) -> None:
        self._made = time.monotonic()
        find, days, now, spot = site_of(self.ctx), self.span.key, now_jd(), self.spot
        self.veil.show_text("Working out the times")
        self.latest.run(lambda wanted: work_out(find(), days, now, spot, wanted), self._worked_out, self._failed)

    def _failed(self, exc: Exception) -> None:
        self.veil.lift()
        self.message.show_message("error", f"The times could not be worked out. {exc}", ("Try again", self._work))

    def _worked_out(self, r: Result) -> None:
        self.veil.lift()
        self.message.hide()
        self.result = r
        self.time.set_span(r.start, r.end)
        known = r.site is not None
        self.visible.setEnabled(known)
        self.visible.setToolTip("" if known else "Your place is not known yet. Enter it under What's up.")
        self.planet_stack.setCurrentIndex(0 if known else 1)
        self.planet_table.setColumnHidden(3, r.days == 1)
        self.event_table.setColumnHidden(3, not known)
        self.coming_table.setColumnHidden(3, not known)
        self._turn()
        self._fill()

    def activate(self, view: str | None = None, **_: Any) -> None:
        """``view`` is a key of CHIPS."""
        self.chips.go_to(view)

    def _show_view(self, key: str) -> None:
        kit.remember("planets.page", key)
        self.stack.setCurrentWidget(self.pages[key])
        self.time.setVisible(key in BODIES)
        self.time.stop()
        self.time.speed = SPEEDS.get(key, SLOW_ONES)
        self.time.next.setVisible(key == JUPITER)
        if key in BODIES and key != JUPITER:
            self.saturn_strip.setVisible(key == SATURN)
            self.body_page.set_below(110 if key == SATURN else 0)
            self.globe.setAccessibleName(f"{name_of(key)} as it is at the chosen time")
            self.globe.reach = globe.RING_REACH if key == SATURN else 1.0
            self.globe.caption = CAPTIONS.get(key, pv.CAPTION)
        if key == COMING and not self._bests:
            now = now_jd()
            self._more.run(lambda _wanted: upcoming.next_best(now), self._have_bests, self._failed)
        self._draw()
        self._say()

    def _have_bests(self, found: list[upcoming.Coming]) -> None:
        self._bests = found
        self._fill_coming()

    # ---- filling ---------------------------------------------------------------------------------
    @property
    def only(self) -> bool:
        return self.visible.isChecked() and self.result is not None and self.result.site is not None

    def _is_tonight(self, p: tonight.Tonight) -> bool:
        return self.result is not None and self.result.night is not None and abs(p.night.jd[0] - self.result.night.jd[0]) < 0.5

    def _visible_toggled(self, on: bool) -> None:
        kit.remember("planets.visible", on)
        self._fill()

    def _system_changed(self) -> None:
        self.time.set_system(self.system.key)
        self._fill()

    def _fill(self) -> None:
        r = self.result
        if r is None:
            return
        planets = [p for p in r.planets if p.visible or not self.only]
        self.planet_model.set_rows(planets)
        self.planets_none.setVisible(not planets)
        self.planets_none.setContentsMargins(theme.S4, theme.S4, theme.S4, theme.S4)
        self._fill_events()
        self._fill_coming()
        self._draw()
        self._say()

    def _fill_events(self) -> None:
        if self.result is None:
            return
        rows = [r for r in self.result.events if r.visible or not self.only]
        count = {k: sum(r.e.kind == k for r in rows) for k in jup.KINDS}
        self.kinds.set_chips([("", "All", len(rows)), *((k, t, count[k]) for k, t in jup.KINDS.items())], self.kinds.key)
        self.event_model.set_rows([r for r in rows if not self.kinds.key or r.e.kind == self.kinds.key])
        s, now = self.spot, now_jd()
        when = date.fromisoformat(s.on)
        text = (f"Red Spot: longitude {s.at(now):.0f}° today, carried on from {s.longitude:g}° on {when.day} {when:%b %Y} ({s.source}). "
                f"Its times may be off by about {s.minutes_off(now)} minutes.")  # fmt: skip
        if s.old(now):
            text += " That position is out of date, please update it."
        self.spot_text.setText(text)
        self.spot_row.setVisible(s.badly_old(now))
        self.spot_info.setToolTip(text + "\n\nClick to update it.")
        self.spot_info.setIcon(icons.icon("info", palettes.PLANETS["OLD" if s.old(now) else "FAINT"]))

    def _edge(self, r: EventRow, first: bool) -> str:
        e = r.e
        if e.hidden_begin if first else e.hidden_end:
            return "Hidden"
        return when_text(e.begin if first else e.end, self.system.key)

    def _edge_tip(self, r: EventRow, first: bool) -> str:
        e = r.e
        if e.hidden_begin if first else e.hidden_end:
            return "It cannot be seen, because the moon is behind Jupiter then." if e.kind == jup.ECLIPSE else "It cannot be seen, because the moon is dark in Jupiter's shadow then."
        jd = e.begin if first else e.end
        both = f"{when_text(jd, LOCAL)} local time, {when_text(jd, UTC_TIME)} UTC"
        return f"{both}. The spot is in the middle at {clock(e.middle, self.system.key)}." if e.moon < 0 else both

    def _show_event(self, r: EventRow) -> None:
        e = r.e
        inside = e.kind in (jup.TRANSIT, jup.SHADOW, jup.RED_SPOT)
        self.time.stop()
        self.time.show_moment(e.middle if inside else (e.end if e.hidden_begin else e.begin))

    def _next_event(self) -> None:
        """On to the next moment at which something begins or ends, among the events in the list."""
        soon = self.time.jd + 1 / 86400
        steps = []
        for i, r in enumerate(self.event_model.rows):
            e = r.e
            if e.moon < 0:
                steps.append((e.middle, i))
                continue
            steps += [(t, i) for t, hidden in ((e.begin, e.hidden_begin), (e.end, e.hidden_end)) if not hidden]
        ahead = [x for x in steps if soon < x[0] <= self.time.end]
        if not ahead:
            self.status.setText("Nothing more in this time. Choose a longer one above, or press Now.")
            return
        when, i = min(ahead)
        self.time.stop()
        self.time.show_moment(when)
        self.event_table.selectRow(i)

    def _fill_coming(self) -> None:
        if self.result is None:
            return
        rows = [r for r in self.result.coming if r.good or not self.only]
        self.coming_model.set_rows(rows)
        self.coming_none_box.setVisible(not rows)
        words = {upcoming.OPPOSITION: "opposition, up all night"}
        self.next_best.set_rows([
            (name_of(c.names[0]), f"{when_text(c.jd, self.system.key, True)}: " + words.get(c.kind, f"{c.degrees or 0:.0f}° from the Sun, in the {'evening' if c.evening else 'morning'}"))
            for c in self._bests] or [("", "Working it out")])  # fmt: skip

    # ---- drawings --------------------------------------------------------------------------------
    def _turn(self) -> None:
        south = self.result is not None and self.result.site is not None and self.result.site[0] < 0
        for d in (self.jupiter, self.strip, self.globe, self.saturn_strip):
            d.turn(self.view.key, south)

    def _draw(self) -> None:
        key, jd = self.chips.key, self.time.jd
        if key == JUPITER:
            self._draw_jupiter(jd)
        elif key in BODIES:
            self._draw_body(key, jd)

    def _draw_body(self, key: str, jd: float) -> None:
        a = views.aspect(key, jd)
        middle = a.lon_east
        if key == VENUS:
            middle = (middle - maps.VENUS_TURN * (jd - maps.VENUS_DAY)) % 360
        scene = globe.Scene(key, middle, a.tilt, a.sun)
        dots: list[pv.Dot] = []
        self.globe.marks = []
        far = f"{a.distance * th.AU_KM:,.0f} km" if key == MOON else f"{a.distance:.2f} times as far as the Sun is on average"
        size = f"{a.size / 60:.1f}′ across" if key == MOON else f"{a.size:.1f}″ across"
        pole = f"{'North' if a.tilt > 0 else 'South'} pole {abs(a.tilt):.1f}° towards us"
        self.first_head.setText("At this time")
        first = [("Lit", f"{a.lit * 100:.0f} %"), ("Size", size), ("Leaning", pole), ("Distance", far)]
        head, second = "When to look", self._when(key)
        if key == MOON:
            growing = float((views.longitude("moon", np.array([jd])) - views.longitude("sun", np.array([jd])))[0]) % 360 < 180
            first[0] = ("Lit", f"{a.lit * 100:.0f} %, {'growing' if growing else 'shrinking'}")
            head = "The side that faces us"
            lon = (a.lon_east + 180) % 360 - 180
            second = [("In the middle", f"{abs(lon):.1f}° {'east' if lon > 0 else 'west'}, {abs(a.tilt):.1f}° {'north' if a.tilt > 0 else 'south'}",
                       "The Moon seems to nod and rock a little (libration), so more than half of it can be seen over a month"),
                      ("Best for craters", "Along the edge of the shadow, where they stand out most"),
                      ("Seen from", "The centre of the Earth. From your place it is turned by up to 1°")]  # fmt: skip
        elif key == MARS:
            head, second = "Next in the middle of the disc", self._mars(jd, a, first)
        elif key == SATURN:
            dots, head, second = self._saturn(jd, a, first)
        self.globe.show_scene(scene, dots)
        if key == SATURN:
            self.saturn_strip.show_scene(scene, dots)
        self.first.set_rows(first)
        self.second_head.setText(head)
        self.second.set_rows(second)
        self.body_note.setText(SUN_WARNING if key in (MERCURY, VENUS) else "")
        self.note_box.setVisible(key in (MERCURY, VENUS))

    def _when(self, key: str) -> list[tuple[str, ...]]:
        r = self.result
        p = next((p for p in r.planets if p.name == key), None) if r else None
        if r is None or p is None:
            return [("Best time", "Enter your place under What's up")]
        look = views.appearance(key, np.array([self.time.jd]))
        facts: list[tuple[str, ...]] = []
        if p.best is not None and p.best_altitude >= 5:
            facts.append(("Best time", f"{when_text(p.best, self.system.key)}, {p.best_altitude:.0f}° high", "Tonight" if r.days == 1 else f"In the next {self.span.text}"))
        else:
            facts.append(("Best time", "Not tonight" if r.days == 1 else f"Not in the next {self.span.text}"))
        facts.append(("Worth a look?", f"{VERDICTS[p.verdict]}. {p.reason}"))
        facts.append(("From the Sun", f"{look.elongation[0]:.0f}° away, {'east of it: evening sky' if look.evening[0] else 'west of it: morning sky'}"))
        return facts

    def _mars(self, jd: float, a: views.Aspect, first: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
        lon, flat = a.lon_east, views.BODIES[MARS][1]
        ink, found = QColor(palettes.PLANETS["INK"]), {}
        for name, (lat, east) in MARS_PLACES.items():
            x, y, z = globe.place(lat, east - lon, a.tilt, flat)
            found[name] = z
            if z > 0.35 and x * a.sun[0] + y * a.sun[1] + z * a.sun[2] > 0.15:
                self.globe.marks.append((name, x, y, ink))
        first.insert(0, ("Nearest the middle", max(found, key=lambda n: found[n])))
        first.insert(1, ("Longitude", f"{lon:.0f}° east ({360 - lon:.0f}° west)"))
        rate = views.BODIES[MARS][3][1]
        nexts = sorted((jd + ((lon - east) % 360) / rate, n) for n, (_, east) in MARS_PLACES.items())
        return [(n, when_text(x, self.system.key)) for x, n in nexts[:6]]

    def _draw_jupiter(self, jd: float) -> None:
        n = jup.now(jd, self.result.source if self.result else th.THEORY)
        lead = n.middle - self.spot.at(jd)  # how far the Red Spot stands east of the middle
        shadows = tuple(globe.Shadow(m.axis, m.dark, m.soft) for m in n.moons if m.casts)
        scene = globe.Scene("jupiter", (maps.SPOT_EAST - lead) % 360, n.tilt, n.sun, shadows)
        dots = [pv.Dot(m.name, m.west, m.north, m.radius, m.in_front, m.light, m.why) for m in n.moons]
        self.jupiter.marks = [(f"{m.name}'s shadow", *m.shadow, QColor(palettes.PLANETS["INK"])) for m in n.moons if m.shadow]
        self.jupiter.show_scene(scene, dots)
        self.strip.show_scene(globe.Scene("jupiter", scene.middle, n.tilt, n.sun), dots)

    def _saturn(self, jd: float, a: views.Aspect, first: list[tuple[str, ...]]) -> tuple[list[pv.Dot], str, list[tuple[str, ...]]]:
        t = np.array([jd])
        s = views.look(SATURN, t)
        dots, facts, half = [], [], a.size / 2
        for name, number in th.SATURN_MOONS.items():
            seen, sunlit, _ = views.moon_and_shadow(SATURN, number, t, s)
            x, y, behind = float(seen.west[0]), float(seen.north[0]), bool(seen.behind[0] > 0)
            dark = bool(sunlit.rim[0] < 0 < sunlit.behind[0])
            why = "behind Saturn" if seen.rim[0] < 0 and behind else "in Saturn's shadow" if dark else ""
            if name in SATURN_KM:
                dots.append(pv.Dot(name, x, y, SATURN_KM[name] / views.BODIES[SATURN][0], not behind, 0.0 if dark else 1.0, why))
            side = "west" if x > 0 else "east"
            facts.append((name, why.capitalize() if why else f"{abs(x) * half:.0f}″ {side}, {abs(x):.1f} times Saturn's radius"))
        tilt, sun = a.tilt, float(views.appearance(SATURN, t).sun_tilt[0])
        later = float(views.appearance(SATURN, t + 365.25).tilt[0])
        first[2:3] = [
            ("Rings tilted", f"{abs(tilt):.1f}°, the {'north' if tilt > 0 else 'south'} side faces us", "0° is edge-on, 27° is as open as they get"),
            ("In a year", f"{abs(later):.1f}°, so they are {'opening' if abs(later) > abs(tilt) else 'closing'}"),
            ("Sunlight on them", "On the side we see" if tilt * sun > 0 else "On the other side, so they look dark"),
            ("Rings", f"{2 * half * 136775 / 60268:.0f}″ by {2 * half * 136775 / 60268 * abs(np.sin(np.radians(tilt))):.1f}″"),
        ]
        return dots, "Moons", facts

    # ---- other actions ---------------------------------------------------------------------------
    def _open_planet(self, name: str) -> None:
        if name in BODIES:
            self.chips.select(name)
            self._show_view(name)

    def edit_spot(self) -> None:
        d = SpotDialog(self, self.ctx, self.spot)
        if d.exec() == Dialog.DialogCode.Accepted:
            self.spot = redspot.load()
            self._work()

    def edit_place(self) -> None:
        self.ctx.navigate("settings", view="analysis")

    def _say(self) -> None:
        r, key = self.result, self.chips.key
        zone = "UTC" if self.system.key == UTC_TIME else "local time of this computer"
        words = [f"Times in {zone}. Calculated on this computer, not measured."]
        if key in BODIES:
            words.insert(0, maps.credit(key))
        elif key == PLANETS and r is not None and r.night is not None:
            n = r.night
            if n.light_all_night:
                words.insert(0, "The Sun does not set tonight.")
            elif n.dark_all_day:
                words.insert(0, "The Sun does not rise.")
            elif n.sunset is not None and n.sunrise is not None:
                words.insert(0, f"Tonight the Sun sets at {clock(n.sunset, self.system.key)} and rises at {clock(n.sunrise, self.system.key)}.")
        self.status.setText(" ".join(words))
        self.status.setToolTip(plain_tip(self.status.text()))

    def _credits(self) -> None:
        parts = [f"{b.title}: {b.picture}.\n{b.credit}. {b.licence}.\n{b.address}\nChanged: {b.changes}" for b in maps.BODIES.values() if b.picture]
        inform(self, "Map credits", pv.CAPTION + "\n\n" + "\n\n".join(parts))

    def _about(self) -> None:
        inform(self, "About these times",
               "Everything here is calculated on this computer, without the internet.\n\n"
               "Planets: VSOP87. Jupiter's moons: L1.2. Saturn's moons: TASS 1.7. All three are published theories of the Paris Observatory. "
               "Which side of a planet faces us follows the rotation published by the International Astronomical Union.\n\n"
               "The times of Jupiter's moons are for the middle of the moon crossing the edge. Moons fade slowly: Io takes about 4 minutes to vanish, "
               "Callisto 10 or more. Rising and setting are for a flat horizon.\n\n"
               "The Red Spot is a storm. Its position cannot be calculated, only measured and carried on for a while.\n\n"
               "\"Worth a look?\" goes by height, size and darkness. It knows nothing about clouds or the Moon.")  # fmt: skip
