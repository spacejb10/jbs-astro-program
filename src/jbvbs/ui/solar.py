"""Solar page: the Sun now, its spots and flares, the day at the user's place, eclipses, and the space station crossing. For planning."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QCheckBox, QSizePolicy, QStackedWidget, QWidget

from ..catalogues.client import Client
from ..planetary import tonight
from ..solar import eclipses as ec
from ..solar import online, station, sun, weather
from . import kit, theme
from . import sun_view as sv
from .background import Latest, run
from .choices import Choice, ChoiceMenu, Segments
from .context import AppContext
from .fit_row import FitRow
from .flare_graph import FlareGraph
from .page import Page
from .place import turn_on_lookups
from .planet_view import VIEWS
from .planetary import (
    PictureScroll,
    PlaceForm,
    TimeBar,
    clock,
    day,
    padded,
    site_of,
    sky,
)
from .registry import PageEntry
from .rows import RowColumn, RowsModel
from .sky_events import LOCAL, UTC_TIME, moment, when_text
from .sky_lists import now_jd
from .sun_mine import MySun
from .widgets import (
    Columns,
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
)

MINE = "mine"  # the user's own photo
NOW, SPOTS, ACTIVITY, TODAY, ECLIPSES, STATION = "now", "spots", "activity", "today", "eclipses", "station"
CHIPS = [(NOW, "Sun now"), (SPOTS, "Sunspots"), (MINE, "My photo"), (ACTIVITY, "Activity"), (TODAY, "Today"), (ECLIPSES, "Eclipses"), (STATION, "ISS transits")]
SAFETY = ("Never look at the Sun, or point a telescope, binoculars or a camera at it, without a proper solar filter on the front. "
          "One glimpse can blind you.")  # fmt: skip
YEARS = 20
OLD_AFTER = 1200  # seconds: then everything that depends on the time is worked out again
NEAR = [(25, "Within 25 km"), (50, "Within 50 km"), (100, "Within 100 km")]
POINTS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")
KINDS = {ec.TOTAL: "Total", ec.ANNULAR: "Ring (annular)", ec.HYBRID: "Total and ring (hybrid)", ec.PARTIAL: "Partial"}
Site = tuple[float, float]


def seconds_clock(jd: float, system: str) -> str:
    return f"{moment(jd + 0.5 / 86400, system):%H:%M:%S}"


def length(days: float) -> str:
    s = round(days * 86400)
    return f"{s // 60} min {s % 60} s" if s >= 60 else f"{s} s"


def percent(share: float) -> str:
    """Never "100 %" for an eclipse that is not total."""
    if share >= 1:
        return "100 %"
    p = share * 100
    return f"{min(p, 99.9):.1f} %" if p > 99 else "under 1 %" if p < 1 else f"{p:.0f} %"


@dataclass(slots=True)
class EclipseRow:
    e: ec.Eclipse
    here: ec.Local | None

    @property
    def jd(self) -> float:
        return self.here.best if self.here else self.e.greatest

    @property
    def seen(self) -> str:
        h = self.here
        if h is None:
            return "Not visible"
        if h.kind == ec.PARTIAL:
            return f"Partial, {percent(h.covered)} covered"
        return f"{'Total' if h.kind == ec.TOTAL else 'Ring'}, {length(h.inner[1] - h.inner[0])}" if h.inner else KINDS[h.kind]


def all_eclipses(site: Site | None, now: float, wanted: Callable[[], bool] = lambda: True) -> list[EclipseRow]:
    out = []
    for e in ec.eclipses(math.floor(now) - 0.5, YEARS * 365.25):
        if not wanted():
            break
        here = ec.local(e, site) if site else None
        if (here.end if here else e.greatest + 0.1) >= now:
            out.append(EclipseRow(e, here))
    return out


@dataclass(slots=True)
class GroupRow:
    data: dict[str, Any]
    lead: float  # degrees west of the middle, now
    gone: float  # when it reaches the edge

    @property
    def name(self) -> str:
        return f"AR {self.data['region']}"

    @property
    def where(self) -> str:
        if abs(self.lead) >= 90:
            return "On the far side"
        if abs(self.lead) < 5:
            return "In the middle"
        return f"{abs(self.lead):.0f}° {'west' if self.lead > 0 else 'east'} of the middle"


def group_rows(regions: dict[str, Any], jd: float) -> list[GroupRow]:
    out = []
    for g in regions["groups"]:
        at = (float(g["latitude"]), float(g["carrington_longitude"]), float(regions["valid"]))
        lead = sun.lead(*at, jd)
        # one that has gone round the edge since the list was made does not come back in it
        out.append(GroupRow(g, lead, sun.gone(*at, float(regions["valid"]))))
    return out


class Pick(QWidget):
    """One choice, as buttons where there is room and as a menu where there is not."""

    def __init__(self, choice: Choice):
        super().__init__()
        self.choice = choice
        self.wide = Segments(choice)
        self.narrow = kit.menu_button(choice.text, kind="quiet", tip=choice.title)
        self.narrow.setMenu(ChoiceMenu(choice, self.narrow))
        choice.updated.connect(self._say)
        self.setLayout(row(self.wide, self.narrow, spacing=0))
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.small(False)

    def small(self, on: bool) -> None:
        self.wide.setVisible(not on)
        self.narrow.setVisible(on)

    def _say(self) -> None:
        self.narrow.setText(self.choice.text)


class SolarPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.site: Site | None = None
        self.day: sun.Day | None = None
        self.eclipses: list[EclipseRow] | None = None
        self.chosen: EclipseRow | None = None
        self.passes: list[station.Transit] = []
        self.saved: dict[str, online.Saved] = {}
        self.problems: dict[str, str] = {}
        self._made, self._waiting = 0.0, False
        self._asked: dict[str, float] = {}
        self._busy = self._again = self._again_pressed = False  # one fetch at a time, so that a slow service cannot hold up the application
        self._pixmaps: tuple[tuple[str, float], QPixmap] | None = None
        self._eclipsing, self._crossing = Latest(self), Latest(self)
        self.kind = Choice("Picture", [(v.key, v.title) for v in online.VIEWS], "solar.kind")
        self.system = Choice("Times", [(LOCAL, "Local time"), (UTC_TIME, "UTC")], "planets.system")
        self.view = Choice("Drawings", VIEWS, "planets.view")
        self.up = Choice("Top of the drawing", sv.UPS, "solar.up")
        self.near = Choice("Distance", NEAR, "solar.near", 50)
        self._build_top()

        self.safety = kit.Banner()
        self.safety.show_message("warn", SAFETY, closable=False)
        self.message = kit.Banner()
        self.chips = kit.ChipRow("Part of this page")
        self.chips.set_chips([(k, t, None) for k, t in CHIPS], kit.recall("solar.page", NOW))
        self.chips.chosen.connect(self._show_view)
        head = QWidget()
        head.setLayout(column(self.chips, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))
        self.time = TimeBar(self.view)
        self.time.next.hide()
        self.time.set_system(self.system.key)
        self.time.moved.connect(self._draw)
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.pages = {NOW: self._build_now(), SPOTS: self._build_spots(), MINE: MySun(ctx), ACTIVITY: self._build_activity(), TODAY: self._build_today(),
                      ECLIPSES: self._build_eclipses(), STATION: self._build_station()}  # fmt: skip
        for w in self.pages.values():
            self.stack.addWidget(w)
        self.place = PlaceForm(ctx, "What you see of the Sun, its eclipses and the space station depends on where you are.")
        self.place_page = Scroll(self.place)
        self.stack.addWidget(self.place_page)
        self.status = label(role="faint")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        foot = QWidget()
        foot.setLayout(row(self.status, margins=(theme.S4, 6, theme.S4, 6)))
        for w in (self.safety, self.message, head, hline(), self.time, self.stack, hline(), foot):
            self.body.addWidget(w)
        self.body.setStretch(5, 1)

        self.kind.changed.connect(self._kind_changed)
        self.system.changed.connect(self._system_changed)
        self.view.changed.connect(self._turn)
        self.up.changed.connect(self._turn)
        self.near.changed.connect(self._fill_station)
        ctx.settings_changed.connect(self._settings_changed)
        self._clock = QTimer(self, interval=60_000)
        self._clock.timeout.connect(self._minute)
        self._clock.start()
        self._show_view(self.chips.key)

    # ---- construction ----------------------------------------------------------------------------
    def _build_top(self) -> None:
        self.picks = {NOW: Pick(self.kind), TODAY: Pick(self.up), STATION: Pick(self.near)}
        self.update_button = button("Update", lambda: self._fetch(True), "quiet", tip="Ask for newer data now")
        self.more = kit.more_button()
        menu = self.more.menu()
        menu.addMenu(ChoiceMenu(self.system, self.more))
        kit.fill_menu(menu, [None, ("My place", self.edit_place), ("About these numbers", self._about), ("Credits", self._credits)])
        size = lambda on: [p.small(on) for p in self.picks.values()]  # noqa: E731
        self.top = FitRow(*self.picks.values(), None, self.update_button, self.more, steps=(lambda: size(False), lambda: size(True)))
        self.tool_row.addWidget(self.top, 1)

    def _table(self, name: str, columns: Sequence[RowColumn], least: int = 190) -> tuple[Any, RowsModel]:
        model = RowsModel(columns)
        t = make_table(model)
        t.setSelectionMode(t.SelectionMode.SingleSelection)
        t.setAccessibleName(name)
        t.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        for i, c in enumerate(columns):
            t.setColumnWidth(i, c.width)
        t.setMinimumHeight(least)
        return t, model

    def _age_label(self) -> Any:
        w = label(role="dim", wrap=True)
        w.setContentsMargins(theme.S4, theme.S2, theme.S4, theme.S2)
        return w

    def _build_now(self) -> QWidget:
        self.picture = sv.SunPicture()
        self.named = QCheckBox("Name the sunspot groups")
        self.named.setChecked(bool(kit.recall("solar.named", True)))
        self.named.toggled.connect(lambda on: (kit.remember("solar.named", on), self._draw()))
        self.now_age, self.now_about = label(role="strong", wrap=True), label(role="dim", wrap=True)
        inner = QWidget()
        inner.setLayout(column(self.picture, padded(self.now_age, self.now_about, self.named, spacing=theme.S2), None, spacing=0))
        return PictureScroll(inner, self.picture, share=0.8)

    def _build_spots(self) -> QWidget:
        self.spot_table, self.spot_model = self._table("Sunspot groups", (
            RowColumn("Group", lambda r: r.name, lambda r: r.data["region"], width=92, tip=lambda _r: "Its number at NOAA (AR: active region)"),
            RowColumn("Size", lambda r: weather.earths_words(r.data["area"]), lambda r: r.data["area"], width=150,
                      tip=lambda r: f"All its spots together, compared with the disc of the Earth. Area: {r.data['area']} millionths of the Sun's visible half." if r.data["area"] else ""),
            RowColumn("Spots", lambda r: str(r.data["number_spots"]), lambda r: r.data["number_spots"], right=True, width=66),
            RowColumn("Flare risk", self._risk, lambda r: (r.data["x_flare_probability"] or 0, r.data["m_flare_probability"] or 0, r.data["c_flare_probability"] or 0),
                      width=110, tip=self._risk_tip),
            RowColumn("Chance of C, M, X", lambda r: " / ".join(f"{r.data[f'{k}_flare_probability']} %" if r.data[f"{k}_flare_probability"] is not None else "?" for k in "cmx") if self._risk_holds() else "", width=140,
                      tip=self._risk_tip),
            RowColumn("Where now", lambda r: r.where, lambda r: r.lead, width=180, tip=lambda _r: "Carried on to this moment with the Sun's rotation"),
            RowColumn("Turns out of view", self._gone_text, lambda r: r.gone, width=210,
                      tip=lambda _r: "When it reaches the western edge, give or take half a day. In the last day or so it is already hard to see at the edge."),
            RowColumn("Magnetic type", lambda r: weather.MAGNETIC.get(str(r.data["mag_class"]), "Not stated"), width=250, tip=lambda _r: "The more mixed, the more likely are strong flares"),
        ))  # fmt: skip
        self.spots_age = self._age_label()
        self.spots_none = label("", "dim", wrap=True)
        self.spots_none.setContentsMargins(theme.S4, theme.S2, theme.S4, theme.S4)
        w = QWidget()
        w.setLayout(column(self.spots_age, self.spots_none, self.spot_table, spacing=0))
        w.layout().setStretch(2, 1)
        return w

    def _build_activity(self) -> QWidget:
        self.activity_facts = KeyValues(150)
        self.graph = FlareGraph()
        self.graph.setFixedHeight(230)
        self.graph_age = label(role="dim", wrap=True)
        self.flare_table, self.flare_model = self._table("Recent flares", (
            RowColumn("Strongest at", lambda f: when_text(f["peak"], self.system.key), lambda f: f["peak"], width=180),
            RowColumn("Class", lambda f: f["size"], lambda f: ("ABCMX".find(f["size"][0]), float(f["size"][1:] or 0)), width=70),
            RowColumn("What that means", lambda f: weather.FLARES.get(f["size"][0], ""), width=320),
            RowColumn("Lasted", lambda f: f"{(f['end'] - f['begin']) * 1440:.0f} min" if f["end"] else "Still going on", lambda f: f["end"] and f["end"] - f["begin"], right=True, width=110),
        ), 210)  # fmt: skip
        inner = QWidget()
        inner.setLayout(column(padded(self.activity_facts), padded(label("Flares over three days", "heading"), self.graph_age, self.graph, spacing=theme.S2),
                               padded(label("Flares of the last seven days", "heading")), self.flare_table, None, spacing=0))  # fmt: skip
        return Scroll(inner)

    def _build_today(self) -> QWidget:
        self.guide = sv.SunGuide()
        self.day_facts, self.stand_facts = KeyValues(130), KeyValues(130)
        inner = QWidget()
        inner.setLayout(column(self.guide, Columns(padded(label("The Sun today", "heading"), self.day_facts), padded(label("How it stands at this time", "heading"), self.stand_facts)),
                               None, spacing=0))  # fmt: skip
        return PictureScroll(inner, self.guide, share=0.62)

    def _build_eclipses(self) -> QWidget:
        self.eclipse_table, self.eclipse_model = self._table("Solar eclipses", (
            RowColumn("When", lambda r: when_text(r.jd, self.system.key), lambda r: r.jd, width=180, tip=lambda r: "Most covered at your place" if r.here else "Greatest eclipse, seen from elsewhere"),
            RowColumn("From your place", lambda r: r.seen, lambda r: r.here.covered if r.here else 0, width=210),
            RowColumn("Begins", lambda r: self._contact(r, True), lambda r: r.here and r.here.begin, width=120),
            RowColumn("Ends", lambda r: self._contact(r, False), lambda r: r.here and r.here.end, width=120),
            RowColumn("Sun's height", lambda r: f"{max(r.here.height, 0):.0f}°" if r.here else "", lambda r: r.here and r.here.height, right=True, width=96, tip=lambda _r: "Above the horizon when most is covered"),
            RowColumn("At its best on Earth", lambda r: KINDS[r.e.kind], width=180),
        ))  # fmt: skip
        self.eclipse_table.clicked.connect(lambda i: self._choose(self.eclipse_model.rows[i.row()]))
        self.eclipse_table.activated.connect(lambda i: self._choose(self.eclipse_model.rows[i.row()]))
        self.only = QCheckBox("Only what I can see from my place")
        self.only.setChecked(bool(kit.recall("solar.only", True)))
        self.only.toggled.connect(lambda on: (kit.remember("solar.only", on), self._fill_eclipses()))
        self.eclipse = sv.EclipseView()
        self.eclipse_title = label("", "heading", wrap=True)
        self.eclipse_facts = KeyValues(150)
        inner = QWidget()
        inner.setLayout(column(self.eclipse, padded(self.only), self.eclipse_table, padded(self.eclipse_title, self.eclipse_facts), None, spacing=0))
        self.eclipse_page = PictureScroll(inner, self.eclipse, share=0.5)
        self.eclipse_veil = kit.Veil(self.eclipse_page)
        return self.eclipse_page

    def _build_station(self) -> QWidget:
        zone = lambda: self.system.key  # noqa: E731
        self.pass_table, self.pass_model = self._table("Space station in front of the Sun or Moon", (
            RowColumn("When", lambda t: f"{day(t.jd, zone())}, {seconds_clock(t.jd, zone())}", lambda t: t.jd, width=170, tip=lambda _t: "At the spot nearest to you on the middle of its path"),
            RowColumn("Time may be off by", lambda t: f"± {t.seconds_off:.1f} s", lambda t: t.seconds_off, right=True, width=136),
            RowColumn("In front of", lambda t: "The Sun" if t.body == "sun" else f"The Moon, {t.lit * 100:.0f} % lit", lambda t: t.body, width=150),
            RowColumn("Where to stand", self._stand, lambda t: t.away, width=230),
            RowColumn("Path may be off by", lambda t: f"± {t.km_off:.1f} km", lambda t: t.km_off, right=True, width=136),
            RowColumn("Lasts", lambda t: f"{t.seconds:.1f} s", lambda t: t.seconds, right=True, width=70),
            RowColumn("Height", lambda t: f"{t.height:.0f}°", lambda t: t.height, right=True, width=70, tip=lambda _t: "Of the Sun or Moon above the horizon"),
        ))  # fmt: skip
        self.pass_table.clicked.connect(lambda i: self._fill_pass(self.pass_model.rows[i.row()]))
        self.pass_table.activated.connect(lambda i: self._fill_pass(self.pass_model.rows[i.row()]))
        self.station_age = self._age_label()
        self.station_none = label("", "dim", wrap=True)
        self.station_none.setContentsMargins(theme.S4, theme.S2, theme.S4, theme.S4)
        self.pass_facts = KeyValues(150)
        self.pass_box = padded(label("The chosen one", "heading"), self.pass_facts)
        inner = QWidget()
        inner.setLayout(column(self.station_age, self.station_none, self.pass_table, self.pass_box, None, spacing=0))
        self.pass_table.setMaximumHeight(260)
        return Scroll(inner)

    # ---- working it out --------------------------------------------------------------------------
    def refresh(self) -> None:
        self.show_content()
        self._load()
        if self.day is None or time.monotonic() - self._made > OLD_AFTER:
            self._work()
        self._fetch()

    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self._work()  # its files may name another site
        self.refresh()

    def _settings_changed(self) -> None:
        self._made = 0.0
        if self.isVisible():
            self._work()
            self._fetch()

    def _minute(self) -> None:
        if not self.isVisible():
            return
        if time.monotonic() - self._made > OLD_AFTER or (self.day is not None and now_jd() > self.day.jd[-1]):
            self._work()
        self._fetch()
        self._fill()  # every age is a minute older

    def _work(self) -> None:
        self._made = time.monotonic()
        find, now = site_of(self.ctx), now_jd()

        def work(_wanted: Callable[[], bool]) -> tuple[Site | None, sun.Day | None]:
            site = find()
            return site, sun.day_of(now, site) if site else None

        self.latest.run(work, self._have_day, self._failed)

    def _failed(self, exc: Exception) -> None:
        self._waiting = False
        self.eclipse_veil.lift()
        self.message.show_message("error", f"This could not be worked out. {exc}", ("Try again", self._work))

    def _have_day(self, found: tuple[Site | None, sun.Day | None]) -> None:
        if found[0] != self.site:
            self.eclipses, self.chosen, self.passes = None, None, []
        self.site, self.day = found
        self._show_view(self.chips.key)
        self._cross()

    def _need_eclipses(self) -> None:
        if self.eclipses is None and self.site is not None:
            site, now = self.site, now_jd()
            self.eclipse_veil.show_text("Working out the eclipses of the next 20 years")
            self._eclipsing.run(lambda wanted: all_eclipses(site, now, wanted), self._have_eclipses, self._failed)

    def _have_eclipses(self, rows: list[EclipseRow]) -> None:
        self.eclipse_veil.lift()
        self.eclipses = rows
        self._fill_eclipses()

    def _cross(self) -> None:
        orbit, site, now = self.orbit, self.site, now_jd()
        if orbit is None or site is None:
            self.passes, self._waiting = [], False
            self._fill_station()
            return
        self._waiting = True
        self._crossing.run(lambda wanted: station.transits(orbit, site, now, NEAR[-1][0], wanted=wanted), self._have_passes, self._failed)
        self._fill_station()

    def _have_passes(self, found: list[station.Transit]) -> None:
        self.passes, self._waiting = found, False
        self._fill_station()

    @property
    def orbit(self) -> station.Orbit | None:
        s = self.saved.get(STATION)
        return station.Orbit(*s.data) if s else None

    # ---- data from the internet ------------------------------------------------------------------
    def _keys(self) -> tuple[str, ...]:
        return {NOW: (self.kind.key, "regions"), SPOTS: ("regions",), MINE: (), ACTIVITY: online.ACTIVITY, TODAY: ("regions",), ECLIPSES: (), STATION: (STATION,)}[self.chips.key]

    def _load(self) -> None:
        """The saved copies, whatever their age: each is shown with it."""
        before = self.orbit
        for key in (*online.PICTURE, *online.SOURCES):
            s = online.load(key)
            if s is not None:
                self.saved[key] = s
        if self.orbit != before:
            self._cross()

    def _fetch(self, pressed: bool = False) -> None:
        self._say_connection()
        if not self.ctx.settings.online_enabled or not self.isVisible():
            return
        if self._busy:
            self._again, self._again_pressed = True, self._again_pressed or pressed
            return
        now = time.monotonic()
        keys = tuple(k for k in self._keys() if online.due(k, now_jd(), pressed) and (pressed or now - self._asked.get(k, -1e9) > 300))
        if not keys:
            if pressed and self._keys():
                self.status.setText("These are renewed every two hours, so there is nothing newer yet." if self.chips.key == STATION else "Nothing newer yet.")
            return
        for k in keys:
            self._asked[k] = now
        store, settings, view = self.ctx.store, self.ctx.settings, self.chips.key
        self._busy = True
        self.update_button.setEnabled(False)
        self.update_button.setText("Updating")

        def work() -> dict[str, str]:
            return online.fetch(Client(store, settings), keys, pressed, lambda: self.chips.key == view)

        run(self, work, lambda problems: self._fetched(keys, problems), lambda exc: self._fetched(keys, dict.fromkeys(keys, str(exc))))

    def _fetched(self, keys: tuple[str, ...], problems: dict[str, str]) -> None:
        self._busy = False
        self.update_button.setEnabled(True)
        self.update_button.setText("Update")
        for k in keys:
            self.problems.pop(k, None)
            if k not in problems and online.due(k, now_jd()):
                self._asked.pop(k, None)  # given up because another view was opened: free to be asked again
        self.problems |= problems
        self._load()
        self._say_connection()
        self._fill()
        if self._again:
            pressed, self._again, self._again_pressed = self._again_pressed, False, False
            self._fetch(pressed)

    def _say_connection(self) -> None:
        on, keys = self.ctx.settings.online_enabled, self._keys()
        self.update_button.setVisible(on and bool(keys))
        failed = [self.problems[k] for k in keys if k in self.problems]
        if keys and not on:
            self.message.show_message("info", "Online lookups are switched off, so only what was saved earlier can be shown here.", ("Turn on lookups", lambda: turn_on_lookups(self, self.ctx)))
        elif failed:
            self.message.show_message("warn", f"Newer data could not be fetched. What is shown was saved earlier. {failed[0]}", ("Try again", lambda: self._fetch(True)))
        else:
            self.message.hide()

    def _dated(self, key: str) -> tuple[str, bool]:
        """(how old the data are in words, whether they are too old to stand for now)."""
        s = self.saved.get(key)
        if s is None:
            return "Nothing saved yet", True
        now = now_jd()
        return f"{when_text(s.seen, self.system.key)} {self._zone()}, {online.ago(s.age(now))}", not s.fresh(now)

    def _zone(self) -> str:
        return "UTC" if self.system.key == UTC_TIME else "local time"

    def _missing(self) -> str:
        if not self.ctx.settings.online_enabled:
            return "Nothing is saved yet, and online lookups are switched off in Settings."
        return "Nothing is saved yet. It is being fetched, or press Update to try again."

    # ---- which view ------------------------------------------------------------------------------
    def activate(self, view: str | None = None, **_: Any) -> None:
        """``view`` is a key of CHIPS."""
        self.chips.go_to(view)

    def _show_view(self, key: str) -> None:
        before = self.stack.currentWidget()
        kit.remember("solar.page", key)
        needs = key in (TODAY, ECLIPSES, STATION) and self.site is None
        if not needs or self.day is not None or self._made:
            self.stack.setCurrentWidget(self.place_page if needs else self.pages[key])
        self.time.setVisible(key in (TODAY, ECLIPSES) and not needs)
        self.time.now.setVisible(key == TODAY)
        self.time.speed = 3600.0 if key == TODAY else 600.0
        self.picks[NOW].setVisible(key == NOW)
        self.picks[TODAY].setVisible(key in (TODAY, ECLIPSES) and not needs)
        self.picks[STATION].setVisible(key == STATION and not needs)
        self.top.refit(again=True)
        self.time.stop()
        if key == TODAY and self.day is not None:
            self.time.set_span(float(self.day.jd[0]), float(self.day.jd[-1]))
            if self.stack.currentWidget() is not before or self.time.live:
                self.time.go_live()
        if key == ECLIPSES:
            self._need_eclipses()
            self._choose(self.chosen, keep=True)
        self._fetch()
        self._turn()
        self._fill()

    def _kind_changed(self) -> None:
        self._fetch()
        self._fill()

    def _system_changed(self) -> None:
        self.time.set_system(self.system.key)
        self._fill()

    def _turn(self) -> None:
        south = self.site is not None and self.site[0] < 0 and self.up.key == sv.SKY_NORTH
        for d in (self.guide, self.eclipse):
            d.turn(self.view.key, south)
        self._draw()

    # ---- filling ---------------------------------------------------------------------------------
    def _fill(self) -> None:
        {NOW: self._draw, SPOTS: self._fill_spots, MINE: lambda: None, ACTIVITY: self._fill_activity, TODAY: self._fill_today, ECLIPSES: self._fill_eclipses, STATION: self._fill_station}[self.chips.key]()
        self._say()

    def _groups(self, jd: float) -> list[GroupRow]:
        s = self.saved.get("regions")
        return group_rows(s.data, jd) if s else []

    def _marks(self, jd: float) -> list[sv.Group]:
        """For a drawing. A list many days away from it says nothing about it."""
        s = self.saved.get("regions")
        if s is None or abs(jd - s.data["valid"]) > 3:
            return []
        return sv.groups_at([(g.name, float(g.data["latitude"]), g.lead) for g in self._groups(jd)], sun.stand(jd).tilt)

    def _draw(self) -> None:
        key = self.chips.key
        if key == NOW:
            self._draw_now()
        elif key == TODAY:
            self._draw_today()
        elif key == ECLIPSES:
            self._draw_eclipse()

    def _draw_now(self) -> None:
        view = online.PICTURE[self.kind.key]
        s = self.saved.get(view.key)
        self.now_about.setText(view.about)
        self.named.setVisible(s is not None)
        if s is None:
            self.picture.show_picture(None, view, 1920, (), "", "", self._missing())
            self.now_age.setText("No picture yet")
            return
        if self._pixmaps is None or self._pixmaps[0] != (view.key, s.seen):
            pm = QPixmap()
            pm.loadFromData(s.data)
            self._pixmaps = ((view.key, s.seen), pm)
        age, old = self._dated(view.key)
        marks = self._marks(s.seen) if self.named.isChecked() else []
        taken = f"Taken {when_text(s.seen, self.system.key)} {self._zone()}"
        warning = f"Saved picture, {online.ago(s.age(now_jd()))}. The Sun looks different by now." if old else ""
        self.picture.show_picture(self._pixmaps[1], view, sun.stand(s.seen).size, marks, taken, warning)
        self.now_age.setText(f"{'Saved picture, not the Sun as it is now' if old else 'Latest picture'}: taken {age}.")

    def _risk_holds(self) -> bool:
        """NOAA's chances are for one day; from an older list they say nothing about today."""
        s = self.saved.get("regions")
        return s is not None and s.fresh(now_jd())

    def _risk(self, r: GroupRow) -> str:
        return weather.risk(r.data)[0] if self._risk_holds() else "Not known"

    def _risk_tip(self, r: GroupRow) -> str:
        return weather.risk(r.data)[1] if self._risk_holds() else "The saved list is too old to say anything about today."

    def _gone_text(self, r: GroupRow) -> str:
        left = r.gone - now_jd()
        if left <= 0:
            return "Has turned out of view"
        about = f"in {left:.0f} days" if left >= 1.5 else "within about a day"
        return f"{when_text(r.gone, self.system.key, True).rsplit(' ', 1)[0]}, {about}"

    def _fill_spots(self) -> None:
        s = self.saved.get("regions")
        rows = self._groups(now_jd())
        self.spot_model.set_rows(rows)
        self.spot_table.setVisible(bool(rows))
        self.spots_none.setVisible(not rows)
        if s is None:
            self.spots_age.setText("")
            self.spots_none.setText(self._missing())
            return
        counted = when_text(s.data["valid"] - 0.5, UTC_TIME, True)
        old = not s.fresh(now_jd())
        self.spots_age.setText(f"{'Old list, sunspots may have appeared or vanished since: counted' if old else 'Counted'} by NOAA for {counted}, fetched {online.ago(now_jd() - s.fetched)}. "
                               "Size: how many discs of the Earth the spots would cover.")  # fmt: skip
        self.spots_none.setText("No numbered sunspot group faced us on that day.")

    def _fill_activity(self) -> None:
        now, facts = now_jd(), []

        def add(name: str, key: str, text: Callable[[Any], str], tip: str = "") -> None:
            s = self.saved.get(key)
            if s is None:
                facts.append((name, "No data yet"))
                return
            when = online.ago(s.age(now))
            facts.append((name, text(s.data) if s.fresh(now) else f"Old data, {when}: {text(s.data)}", f"{tip} From {when}.".strip()))

        x = self.saved.get("xrays")
        fresh = x is not None and x.fresh(now)
        add("X-rays", "xrays", lambda d: f"Class {weather.flare_class(d[-1][1])}" + (f". {weather.now_words(d[-1][1])}" if fresh else " was measured then"), "Measured by a GOES satellite.")

        def strongest(d: list[dict[str, Any]]) -> str:
            f = self.saved["flares"]
            last = [y for y in d if f.fetched - y["peak"] <= 1]
            if not last:
                return "None"
            top = max(last, key=lambda y: ("ABCMX".find(y["size"][0]), float(y["size"][1:] or 0)))
            return f"{top['size']} at {when_text(top['peak'], self.system.key)}. {weather.FLARES.get(top['size'][0], '')}"

        add("Strongest in 24 hours", "flares", strongest)
        add("Solar wind", "wind", lambda d: f"{d['speed']:.0f} km/s, {weather.wind_words(d['speed'])}", "Measured 1.5 million km before the Earth, 30 to 60 minutes ahead.")
        add("Its magnetic field", "field", lambda d: f"{d['total']:.0f} nT. It {weather.field_words(d['north'])}", f"Its north-south part decides how much aurora there is: {self.saved['field'].data['north']:.0f} nT." if "field" in self.saved else "")

        def storms(d: list[list[Any]]) -> str:
            ahead = [r for r in d if now - 0.125 < r[0] < now + 3]
            if not ahead:
                return "The forecast has run out"
            top = max(ahead, key=lambda r: r[1])
            return f"Up to Kp {top[1]:.0f} in the next three days ({when_text(top[0], self.system.key)}): {weather.kp_words(top[1])}"

        add("Magnetic storms", "kp", storms, "Kp runs from 0 to 9. A storm begins at 5.")
        a = self.saved.get("aurora")
        if self.site is None:
            facts.append(("Aurora at your place", "Enter your place under Today"))
        elif a is None:
            facts.append(("Aurora at your place", "No data yet"))
        elif now > a.data["for"] + 1 / 24:
            facts.append(("Aurora at your place", f"Not known: the newest forecast was for {when_text(a.data['for'], self.system.key)}, {online.ago(now - a.data['for'])}"))
        else:
            c = weather.aurora_at(a.data["grid"], self.site)
            bright = float(tonight.height("sun", np.array([now]), self.site)[0]) > -8
            facts.append(("Aurora at your place", f"{c.words}. {c.overhead} % overhead, {c.nearby} % towards the pole, around {clock(a.data['for'], self.system.key)}." + (" The sky is too bright for it right now." if bright else ""),
                          "From NOAA's map of the whole Earth, read for your place on this computer"))  # fmt: skip
        self.activity_facts.set_rows(facts)
        flares = self.saved.get("flares")
        self.graph.setVisible(x is not None)
        self.graph.show_flux(x.data if x else [], flares.data if flares else [], self.system.key == UTC_TIME)
        age, old = self._dated("xrays")
        self.graph_age.setText(self._missing() if x is None else ("Old data. " if old else "") + f"Last measured {age}. Each letter is ten times stronger than the one below.")
        self.flare_model.set_rows(flares.data if flares else [])

    def _fill_today(self) -> None:
        d = self.day
        if d is None:
            return
        zone = self.system.key
        at = lambda jd: f"{clock(jd, zone)} {self._zone()}"  # noqa: E731
        none = "The Sun does not set today" if d.never_down else "The Sun does not rise today" if d.never_up else "Not today"
        self.day_facts.set_rows([
            ("Sunrise", at(d.rise) if d.rise else none), ("Highest", f"{at(d.noon)}, {d.highest:.0f}° high" if d.highest > 0 else "Below the horizon"), ("Sunset", at(d.set) if d.set else none),
            ("Best time to observe", f"{clock(d.best[0], zone)} to {clock(d.best[1], zone)}" if d.best else "Not today"), ("Why", d.why + (" A rule of thumb: look at the real sky." if d.best else "")),
        ])  # fmt: skip
        self._draw_today()

    def _draw_today(self) -> None:
        if self.site is None or self.day is None:
            return
        jd = self.time.jd
        s, q = sun.stand(jd), sun.zenith_angle(jd, self.site)
        up = q if self.up.key == sv.UPWARDS else 0.0
        marks = self._marks(jd)
        note = "Calculated drawing, not a photo." + (" Dots: sunspot groups, from the last list." if marks else "")
        self.guide.show_stand(s.axis, s.tilt, up, marks, note)
        height = float(np.interp(jd, self.day.jd, self.day.height))
        side = lambda v: "east" if v > 0 else "west"  # noqa: E731
        lean = (s.axis - q + 180) % 360 - 180
        self.stand_facts.set_rows([
            ("Height", f"{height:.0f}° above the horizon" if height > 0 else "Below the horizon"),
            ("Axis in the sky (P)", f"North pole {abs(s.axis):.1f}° {side(s.axis)} of the sky's north"),
            ("Axis and the horizon", f"North pole {abs(lean):.0f}° to the {'left' if lean > 0 else 'right'} of straight up", "For a mount that moves up and down, as seen in binoculars"),
            ("Tilt (B0)", f"{'North' if s.tilt > 0 else 'South'} pole {abs(s.tilt):.1f}° towards us"),
            ("Middle of the disc (L0)", f"Carrington longitude {s.lon:.1f}°"), ("Size", f"{s.size / 60:.1f}′ across"),
            ("To find west", "Switch the tracking off: the Sun drifts towards the west of the picture"),
        ])  # fmt: skip

    # ---- eclipses --------------------------------------------------------------------------------
    def _contact(self, r: EclipseRow, first: bool) -> str:
        h = r.here
        if h is None:
            return ""
        if h.rises if first else h.sets:
            return "Before sunrise" if first else "After sunset"
        return clock(h.begin if first else h.end, self.system.key)

    def _fill_eclipses(self) -> None:
        rows = [r for r in self.eclipses or [] if r.here or not self.only.isChecked()]
        if rows != self.eclipse_model.rows:
            self.eclipse_model.set_rows(rows)
        if self.eclipses and (self.chosen is None or self.chosen not in self.eclipses):
            self._choose(next((r for r in self.eclipses if r.here), None))
        else:
            self._show_facts()

    def _choose(self, r: EclipseRow | None, keep: bool = False) -> None:
        self.chosen = r
        if r is not None and r.here is not None:
            self.time.set_span(r.here.begin, r.here.end)
            if not (keep and r.here.begin <= self.time.jd <= r.here.end):
                self.time.stop()
                self.time.show_moment(r.here.best)
        self.time.setVisible(self.chips.key == TODAY or (r is not None and r.here is not None and self.chips.key == ECLIPSES)) if self.site else None
        self._show_facts()
        self._draw_eclipse()

    def _show_facts(self) -> None:
        r, zone = self.chosen, self.system.key
        if r is None:
            self.eclipse_title.setText("No eclipse can be seen from your place in the next 20 years" if self.eclipses is not None else "")
            self.eclipse_facts.set_rows([])
            return
        h = r.here
        if h is None:
            self.eclipse_title.setText(f"{when_text(r.e.greatest, zone, True)}: not visible from your place")
            self.eclipse_facts.set_rows([("On Earth", KINDS[r.e.kind]), ("Greatest", f"{when_text(r.e.greatest, zone)} {self._zone()}")])
            return
        self.eclipse_title.setText(f"{when_text(h.best, zone, True)}: {r.seen[0].lower() + r.seen[1:]}")
        facts = [("Begins", f"{clock(h.begin, zone)}, " + ("before the Sun rises" if h.rises else "first bite of the Moon"))]
        if h.inner:
            facts.append(("Total" if h.kind == ec.TOTAL else "Ring", f"{seconds_clock(h.inner[0], zone)} to {seconds_clock(h.inner[1], zone)}, {length(h.inner[1] - h.inner[0])}"))
        facts += [("Most covered", f"{clock(h.best, zone)}: {percent(h.covered)} of the Sun's surface, the Sun {max(h.height, 0):.0f}° high"),
                  ("Ends", f"{clock(h.end, zone)}" + (", after sunset" if h.sets else ""))]  # fmt: skip
        if h.edge:
            facts.append(("Careful", "You are within some 10 km of the edge of the path. Check a detailed map before you rely on this."))
        if h.kind == ec.PARTIAL:
            facts.append(("Filter", "Needed the whole time. Even a thin remaining sliver of the Sun blinds."))
        elif h.kind == ec.ANNULAR:
            facts.append(("Filter", "Needed the whole time, also while the ring shows."))
        else:
            facts.append(("Filter", "Needed during every partial phase, before and after totality."))
        self.eclipse_facts.set_rows([*facts, ("On Earth", KINDS[r.e.kind]), ("Accuracy", "Times within about 20 seconds")])

    def _draw_eclipse(self) -> None:
        r = self.chosen
        if self.site is None or r is None or r.here is None:
            self.eclipse.show_moment(None, 0.0, "" if r is None else "Not visible from your place", "")
            return
        t = np.array([self.time.jd])
        s = ec.sight(t, self.site)
        up = sun.zenith_angle(self.time.jd, self.site) if self.up.key == sv.UPWARDS else 0.0
        share = float(ec.covered(s.apart, s.sun, s.moon)[0])
        down = float(s.height[0]) < tonight.SUNSET
        word = "The Sun is below the horizon" if down else "Total: the whole Sun is covered" if share >= 1 else f"{percent(share)} covered" if share > 0 else "Not covered"
        self.eclipse.show_moment((float(s.west[0]), float(s.north[0]), float(s.moon[0] / s.sun[0])), up, word, "Calculated drawing, sizes to scale. Letters: directions in the sky.")

    # ---- the space station -----------------------------------------------------------------------
    def _stand(self, t: station.Transit) -> str:
        if t.away < 0.5:
            return "Where you are"
        way = f"{t.away:.0f} km {POINTS[round(t.bearing / 45) % 8]} of you"
        return f"{way}, seen from home too" if t.here else way

    def _fill_station(self) -> None:
        orbit, now = self.orbit, now_jd()
        rows = [t for t in self.passes if t.away <= self.near.key and t.jd > now and t.age <= station.TRUSTED_DAYS]
        same = rows == self.pass_model.rows
        if not same:
            self.pass_model.set_rows(rows)
        self.pass_table.setVisible(bool(rows))
        self.station_none.setVisible(not rows)
        self.pass_box.setVisible(bool(rows))
        if orbit is None:
            self.station_age.setText("")
            self.station_none.setText(self._missing())
            return
        age, last = now - orbit.epoch, orbit.epoch + station.TRUSTED_DAYS
        measured = f"Orbit measured {when_text(orbit.epoch, self.system.key)} {self._zone()}, {online.ago(age)}."
        if last <= now:
            self.station_age.setText(measured)
            self.station_none.setText(f"That is too old to trust: after {station.TRUSTED_DAYS:.0f} days the station can be many seconds and kilometres away from where it is expected. "
                                      "Nothing is shown until there is a newer orbit.")  # fmt: skip
            return
        self.station_age.setText(f"{measured} Looking ahead to {when_text(last, self.system.key)}; anything later would be too uncertain to show. The limits of error are estimates and "
                                 "grow each day. If the station fires its engines, all of this changes: look again on the day itself.")  # fmt: skip
        self.station_none.setText("Working it out" if self._waiting else f"None {self.near.text.lower()} of your place until then. Try a larger distance, or come back in a few days.")
        if rows and not same:
            self.pass_table.selectRow(0)
            self._fill_pass(rows[0])

    def _fill_pass(self, t: station.Transit) -> None:
        zone = self.system.key
        facts = [
            ("When", f"{day(t.jd, zone)}, {seconds_clock(t.jd, zone)} {self._zone()}, ± {t.seconds_off:.1f} s"),
            ("Middle of the path", f"{self._stand(t)}, near {t.lat:.3f}, {t.lon:.3f}", "Latitude and longitude for a map. Worked out on this computer."),
            ("Width of the path", f"{2 * t.half_width:.1f} km. Its middle may lie {t.km_off:.1f} km to either side" + (", so being inside it is not certain." if t.km_off > t.half_width / 2 else ".")),
            ("The station", f"{t.size:.0f}″ long, {t.distance:,.0f} km away, across in {t.seconds:.1f} s"),
            ("Orbit data by then", f"{t.age:.1f} days old"),
        ]  # fmt: skip
        if t.body == "moon":
            facts.append(("Sky", sky(t.height, float(tonight.height("sun", np.array([t.jd]), (t.lat, t.lon))[0]))))
        else:
            facts.append(("Filter", "A proper solar filter on the front of the telescope, as always"))
        self.pass_facts.set_rows(facts)

    # ---- other actions ---------------------------------------------------------------------------
    def edit_place(self) -> None:
        self.ctx.navigate("settings", view="analysis")

    def _say(self) -> None:
        zone = "UTC" if self.system.key == UTC_TIME else "local time of this computer"
        source = {NOW: "Picture: courtesy of NASA/SDO and the AIA, EVE and HMI science teams. Groups: NOAA SWPC.", SPOTS: "Data: NOAA SWPC.", MINE: "Lists of sunspot groups: Greenwich, US Air Force and NOAA, collected by David Hathaway.", ACTIVITY: "Data: NOAA SWPC.",
                  STATION: "Orbit: CelesTrak. Transits calculated on this computer."}.get(self.chips.key, "Calculated on this computer, not measured.")  # fmt: skip
        self.status.setText(f"{source} Times in {zone}.")
        self.status.setToolTip(plain_tip(self.status.text()))

    def _credits(self) -> None:
        inform(self, "Credits",
               "Pictures of the Sun: courtesy of NASA/SDO and the AIA, EVE, and HMI science teams. Not copyrighted. https://sdo.gsfc.nasa.gov\n\n"
               "Sunspot groups, X-rays, flares, solar wind, magnetic storms and aurora: NOAA Space Weather Prediction Center. Public domain. https://www.swpc.noaa.gov\n\n"
               "Daily lists of sunspot groups since 1874, for your own photos: Royal Greenwich Observatory, US Air Force and NOAA, collected and corrected by David Hathaway. https://solarcyclescience.com\n\n"
               "Orbit of the space station: CelesTrak, from data of the US Space Force. https://celestrak.org\n\n"
               "Carrying the orbit forward: sgp4 for Python by Brandon Rhodes, after Vallado and others. MIT licence.\n\n"
               "None of these organisations has checked or endorsed this application.")  # fmt: skip

    def _about(self) -> None:
        inform(self, "About these numbers",
               "Sunrise, the Sun's tilt and eclipses are calculated on this computer, without the internet. Eclipse times were compared with NASA and the US Naval Observatory and "
               "agree within about 20 seconds. Mountains, both the Moon's and yours, are not taken into account.\n\n"
               "Pictures, sunspots, flares, solar wind, aurora and the orbit of the space station are fetched while this page is open, if online lookups are allowed in Settings. "
               "The same general files are fetched for everybody. Your place is never sent: what they mean for it is worked out here.\n\n"
               "Everything fetched is saved, so it can be looked at offline. It then always says how old it is.\n\n"
               "Flare risk is NOAA's chance for the next day. Here Low means under 10 % for a medium flare, High 40 % or more, or 10 % or more for a strong one.\n\n"
               "ISS transits last about a second. The limits of error are rough estimates of how orbits drift, not a guarantee.")  # fmt: skip
