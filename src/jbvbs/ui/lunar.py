"""Lunar page: the Moon tonight and what to look at, a large Moon to explore, what comes next, and the dark hours. For planning."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QStringListModel, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QCompleter,
    QFrame,
    QLineEdit,
    QSizePolicy,
    QStackedWidget,
    QWidget,
)

from ..lunar import best, dark, eclipses, moon, places, relief
from ..lunar import coming as cm
from ..lunar.drawing import Light
from ..planetary import tonight
from . import kit, theme
from .background import Latest
from .choices import Choice, ChoiceMenu
from .context import AppContext
from .dark_calendar import DarkCalendar
from .fit_row import FitRow
from .moon_mine import MyMoon
from .moon_view import VIEWS, MoonView
from .page import Page
from .planetary import PictureScroll, PlaceForm, TimeBar, clock, day, padded, site_of, sky
from .registry import PageEntry
from .rows import RowColumn, RowsModel
from .sky_events import LOCAL, UTC_TIME, when_text
from .sky_lists import now_jd
from .solar import Pick as ChoicePick
from .widgets import (
    Columns,
    KeyValues,
    Scroll,
    button,
    clear_layout,
    column,
    hline,
    inform,
    label,
    make_table,
    plain_tip,
    row,
    tool,
)

TONIGHT, MOON, MINE, COMING, DARK = "tonight", "moon", "mine", "coming", "dark"
CHIPS = [(TONIGHT, "Tonight"), (MOON, "The Moon"), (MINE, "My photo"), (COMING, "Coming up"), (DARK, "Dark hours")]
SPANS = [(1, "Tonight"), (7, "7 days"), (30, "30 days"), (365, "A year")]
NORTH, HORIZON = "north", "horizon"
UPS = [(NORTH, "Moon's north or south up"), (HORIZON, "As it stands in my sky")]
ALL = "all"
OLD_AFTER = 1200  # seconds: then everything that depends on the time is worked out again
AHEAD = 30.0  # days that the time slider reaches
SPEED = 6 * 3600.0  # seconds that go by in one while playing
KEEPS = 90_000  # milliseconds after which the maps are let go once nobody looks at the page
ECLIPSE_YEARS = 6
CAPTION = "Drawn from NASA's map and heights, lit for this time. Not a live photo."
Site = tuple[float, float]


@dataclass(slots=True)
class Evening:
    """The night at hand, and the first one on which the Moon is up in the dark."""

    night: tonight.Night
    passage: moon.Pass | None
    look: float | None  # when to look, None if there is no such night within a month
    high: float
    tonight: bool
    picks: list[best.Pick]


def evening_of(now: float, site: Site) -> Evening:
    night = tonight.night_of(now, site)
    end = float(night.jd[-1])
    here = float(moon.height(np.array([now]), site)[0])
    if here >= 10 and float(tonight.height("sun", np.array([now]), site)[0]) < -6:
        found: tuple[float, float] | None = (now, here)  # it is up right now
    else:
        found = dark.best_between(site, max(now, float(night.jd[0])), end)
    same = found is not None
    for k in range(1, 31):
        if found:
            break
        found = dark.best_between(site, end + k - 1, end + k)
    look, high = found or (None, 0.0)
    return Evening(night, moon.pass_of_night(night, site), look, high, same, best.picks(look, site) if look else [])


def tall_words(p: places.Place) -> str:
    if p.tall is None:
        return ""
    km = f"about {p.tall / 1000:.1f} km" if p.tall >= 950 else f"about {round(p.tall, -1)} m"
    return f"{km} {'high' if p.kind == places.MOUNTAIN else 'deep'}"


def size_words(p: places.Place) -> str:
    """The IAU gives of every place its longest side."""
    n = f"{p.size:.0f}" if p.size >= 10 else f"{p.size:.1f}"
    return f"{n} km {'across' if p.kind in (places.CRATER, places.SATELLITE, *places.SEAS) else 'long'}"


def light_of(jd: float, site: Site | None) -> Light:
    s = moon.stand(jd, site)
    shade = eclipses.on_disc(jd) if s.lit[0] > 0.98 else None
    return Light(float(s.lon[0]), float(s.lat[0]), float(s.sun_lon[0]), float(s.sun_lat[0]), shade)


def in_words(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


class PickRow(QWidget):
    """One thing to look at: its name, why now, how big, and what to look through."""

    def __init__(self, number: int, p: best.Pick, go: Callable[[places.Place], None]):
        super().__init__()
        q = p.place
        name = button(f"{number}. {q.name}", lambda: go(q), "link", tip="Show it on the large Moon")
        needs = label(p.needs, "strong")
        needs.setToolTip(p.needs_why)
        facts = ", ".join(t for t in (q.word if q.kind != places.CRATER else "Crater", size_words(q), tall_words(q)) if t)
        self.setLayout(column(row(name, None, needs), label(f"{facts}.", "dim", wrap=True), label(p.why, wrap=True), spacing=2, margins=(0, theme.S2, 0, theme.S2)))


class PlaceCard(QFrame):
    """What is known of the place that was clicked. Lies over the Moon."""

    def __init__(self, parent: QWidget, close: Callable[[], None]):
        super().__init__(parent)
        self.setProperty("surface", "float")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.name, self.kind, self.when = label("", "heading", wrap=True), label(wrap=True), label("", "dim", wrap=True)
        self.setLayout(column(row(self.name, tool("close", "Close", close), spacing=theme.S1), self.kind, self.when, spacing=theme.S1, margins=(theme.S3, theme.S2, theme.S2, theme.S3)))
        self.layout().itemAt(0).layout().setStretch(0, 1)
        self.hide()

    def show_place(self, title: str, about: str, when: str) -> None:
        self.name.setText(title)
        self.kind.setText(about)
        self.when.setText(when)
        self.when.setVisible(bool(when))
        self.show()
        self.fit()

    def fit(self) -> None:
        wide = min(290, max(210, self.parentWidget().width() // 3))
        self.setFixedWidth(wide)
        self.layout().activate()
        self.setFixedHeight(min(self.layout().totalHeightForWidth(wide), self.parentWidget().height() - 16))
        self.move(8, 8)


class LunarPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.site: Site | None = None
        self.evening: Evening | None = None
        self.events: list[cm.Event] | None = None
        self.chosen: cm.Event | None = None
        self.next_eclipse: cm.Event | None | bool = False  # False while it is not known
        self._events_of: tuple[Any, ...] = ()
        self._year: tuple[Site, dark.Grid, moon.Stand] | None = None
        self._made, self._known = 0.0, False  # whether it has been asked where the user is
        self._coming, self._lighting, self._eclipsing = Latest(self), Latest(self), Latest(self)
        self.system = Choice("Times", [(LOCAL, "Local time"), (UTC_TIME, "UTC")], "planets.system")
        self.view = Choice("Drawings", VIEWS, "planets.view")
        self.up = Choice("Top of the drawing", UPS, "lunar.up")
        self.span = Choice("Show", SPANS, "lunar.span", 30)
        self.kind = Choice("Kind of event", [(ALL, "Everything"), *cm.KINDS.items()], default=ALL)
        self._build_top()

        self.message = kit.Banner()
        self.chips = kit.ChipRow("Part of this page")
        self.chips.set_chips([(k, t, None) for k, t in CHIPS], kit.recall("lunar.page", TONIGHT))
        self.chips.chosen.connect(self._show_view)
        head = QWidget()
        head.setLayout(column(self.chips, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))
        self.time = TimeBar(self.view, 60, "One hour")
        self.time.next.hide()
        self.time.speed = SPEED
        self.time.set_system(self.system.key)
        self.time.moved.connect(self._draw)
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.pages = {TONIGHT: self._build_tonight(), MOON: self._build_moon(), MINE: MyMoon(ctx), COMING: self._build_coming(), DARK: self._build_dark()}
        for w in self.pages.values():
            self.stack.addWidget(w)
        self.place = PlaceForm(ctx, "When the Moon is up, and what it hides, depends on where you are.")
        self.place_page = Scroll(self.place)
        self.stack.addWidget(self.place_page)
        self.status = label(role="faint")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        foot = QWidget()
        foot.setLayout(row(self.status, margins=(theme.S4, 6, theme.S4, 6)))
        for w in (self.message, head, hline(), self.time, self.stack, hline(), foot):
            self.body.addWidget(w)
        self.body.setStretch(4, 1)
        self.message.hide()

        self.system.changed.connect(self._system_changed)
        self.view.changed.connect(self._turn)
        self.up.changed.connect(self._turn)
        self.span.changed.connect(self._need_events)
        self.kind.changed.connect(self._fill_events)
        ctx.settings_changed.connect(self._settings_changed)
        self._clock = QTimer(self, interval=60_000)
        self._clock.timeout.connect(self._minute)
        self._clock.start()
        self._away = QTimer(self, interval=KEEPS, singleShot=True)
        self._away.timeout.connect(self._let_go)
        self._show_view(self.chips.key)

    # ---- construction ----------------------------------------------------------------------------
    def _build_top(self) -> None:
        self.find = QLineEdit()
        self.find.setPlaceholderText("Find a crater, mountain or sea")
        self.find.setAccessibleName("Find a place on the Moon")
        self.find.setClearButtonEnabled(True)
        self.find.setMinimumWidth(150)
        self.find.setMaximumWidth(260)
        self._names = QStringListModel(self)
        done = QCompleter(self._names, self)
        done.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
        done.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        done.activated.connect(self._found)
        self.find.setCompleter(done)
        self.find.textEdited.connect(self._look_up)
        self.find.returnPressed.connect(lambda: self._found(self.find.text()))
        self.up_pick, self.span_pick = ChoicePick(self.up), ChoicePick(self.span)
        self.up_pick.small(True)
        self.kind_menu = kit.menu_button(self.kind.text, kind="quiet", tip=self.kind.title)
        self.kind_menu.setMenu(ChoiceMenu(self.kind, self.kind_menu))
        self.kind.updated.connect(lambda: self.kind_menu.setText(self.kind.text))
        self.only = QCheckBox("Only what I can see from my place")
        self.only.setChecked(bool(kit.recall("lunar.only", True)))
        self.only.toggled.connect(lambda on: (kit.remember("lunar.only", on), self._fill_events()))
        self.more = kit.more_button()
        menu = self.more.menu()
        menu.addMenu(ChoiceMenu(self.system, self.more))
        kit.fill_menu(menu, [None, ("My place", self.edit_place), ("About these numbers", self._about), ("Credits", self._credits)])
        self.top = FitRow(self.find, self.up_pick, self.span_pick, self.kind_menu, self.only, None, self.more,
                          steps=(lambda: self._small(False), lambda: self._small(True)))  # fmt: skip
        self.tool_row.addWidget(self.top, 1)

    def _small(self, on: bool) -> None:
        self.span_pick.small(on)
        self.find.setMinimumWidth(150 if on else 240)
        self.only.setText("Only what I can see" if on else "Only what I can see from my place")

    def _build_tonight(self) -> QWidget:
        self.small = MoonView("The Moon tonight", still=True)
        self.small.picked.connect(lambda p: self.show_place(p) if p else None)
        self.small.show_landings = False
        self.facts = KeyValues(96)
        self.best_title, self.best_note = label("", "heading", wrap=True), label("", "dim", wrap=True)
        self.best_list = QWidget()
        self.best_list.setLayout(column(spacing=0))
        inner = QWidget()
        inner.setLayout(column(self.small, Columns(padded(label("The Moon now", "heading"), self.facts), padded(self.best_title, self.best_note, self.best_list, spacing=theme.S1),
                                                   ratio=(2, 3)), None, spacing=0))  # fmt: skip
        return PictureScroll(inner, self.small, share=0.55, below=130)

    def _build_moon(self) -> QWidget:
        self.big = MoonView("The Moon at the chosen time")
        self.big.picked.connect(self._picked)
        self.card = PlaceCard(self.big, lambda: self._picked(None))
        self.big.clear_of = self.card
        self.big.playing = lambda: self.time.playing
        self.big.installEventFilter(self)
        self.names = QCheckBox("Names")
        self.landings = QCheckBox("Apollo landing sites")
        for box, key in ((self.names, "names"), (self.landings, "landings")):
            box.setChecked(bool(kit.recall(f"lunar.{key}", True)))
            box.toggled.connect(lambda on, key=key: (kit.remember(f"lunar.{key}", on), self._marks()))
        self.moon_now = label(role="dim")
        self.moon_now.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        line = QWidget()
        line.setLayout(row(self.moon_now, self.names, self.landings, spacing=theme.S4, margins=(theme.S4, 6, theme.S4, 6)))
        line.layout().setStretch(0, 1)
        w = QWidget()
        w.setLayout(column(self.big, line, spacing=0))
        w.layout().setStretch(0, 1)
        self._marks()
        return w

    def _build_coming(self) -> QWidget:
        zone = lambda: self.system.key  # noqa: E731
        columns = (
            RowColumn("When", lambda e: when_text(e.jd, zone()), lambda e: e.jd, width=176, tip=lambda _e: "Of the event itself"),
            RowColumn("What", lambda e: e.what, width=250),
            RowColumn("Best seen from my place", lambda e: f"{day(e.best[0], zone())}, {clock(e.best[0], zone())}" if e.best else "Not visible", lambda e: e.best and e.best[0], width=170),
            RowColumn("Moon's height", lambda e: f"{e.best[1]:.0f}°" if e.best else "", lambda e: e.best and e.best[1], right=True, width=104, tip=lambda _e: "Above the horizon at that time"),
            RowColumn("What to expect", lambda e: e.about, width=470, tip=lambda e: e.about),
        )
        self.model = RowsModel(columns)
        self.table = make_table(self.model)
        self.table.setSelectionMode(self.table.SelectionMode.SingleSelection)
        self.table.setAccessibleName("What the Moon does next")
        self.table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        for i, c in enumerate(columns):
            self.table.setColumnWidth(i, c.width)
        self.table.setMinimumHeight(150)
        self.table.clicked.connect(lambda i: self._choose(self.model.rows[i.row()]))
        self.table.activated.connect(lambda i: self._choose(self.model.rows[i.row()]))
        self.none = label("", "dim", wrap=True)
        self.none.setContentsMargins(theme.S4, theme.S3, theme.S4, theme.S3)
        self.eclipse_line = label("", "dim", wrap=True)
        self.eclipse_line.setContentsMargins(theme.S4, theme.S2, theme.S4, theme.S2)
        self.event_title, self.event_facts = label("", "heading", wrap=True), KeyValues(130)
        self.on_moon = button("Show it on the Moon", self._show_event, tip="The large Moon at that time")
        self.event_box = padded(row(self.event_title, self.on_moon), self.event_facts, spacing=theme.S2)
        self.event_box.layout().itemAt(0).layout().setStretch(0, 1)
        w = QWidget()
        w.setLayout(column(self.eclipse_line, self.none, self.table, hline(), self.event_box, spacing=0))
        w.layout().setStretch(2, 1)
        self.veil = kit.Veil(w)
        return w

    def _build_dark(self) -> QWidget:
        self.calendar = DarkCalendar()
        self.calendar.set_system(self.system.key)
        box = QWidget()
        box.setLayout(column(self.calendar, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))
        return Scroll(box)

    # ---- working it out --------------------------------------------------------------------------
    def refresh(self) -> None:
        self.show_content()
        if self.evening is None or time.monotonic() - self._made > OLD_AFTER:
            self._work()

    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self._work()  # its files may name another site
        self.show_content()

    def _settings_changed(self) -> None:
        self._made = 0.0
        if self.isVisible():
            self._work()

    def _minute(self) -> None:
        if not self.isVisible():
            return
        if time.monotonic() - self._made > OLD_AFTER:
            self._work()
        elif self.chips.key == TONIGHT:
            self._fill_tonight()

    def _work(self) -> None:
        self._made = time.monotonic()
        find, now = site_of(self.ctx), now_jd()

        def work(_wanted: Callable[[], bool]) -> tuple[Site | None, Evening | None]:
            site = find()
            return site, evening_of(now, site) if site else None

        self.latest.run(work, self._have, self._failed)

    def _failed(self, exc: Exception) -> None:
        self.veil.lift()
        self.message.show_message("error", f"This could not be worked out. {exc}", ("Try again", self._again))

    def _again(self) -> None:
        self.message.hide()
        self._work()

    def _have(self, found: tuple[Site | None, Evening | None]) -> None:
        if found[0] != self.site:
            self.events, self.chosen, self._year, self._events_of, self.next_eclipse = None, None, None, (), False
        self.site, self.evening = found
        self._known = True
        self.calendar.set_site(self.site)
        self._show_view(self.chips.key)

    # ---- which view ------------------------------------------------------------------------------
    def activate(self, view: str | None = None, **_: Any) -> None:
        """``view`` is a key of CHIPS."""
        self.chips.go_to(view)

    def _show_view(self, key: str) -> None:
        kit.remember("lunar.page", key)
        needs = self.site is None and key != MINE  # a photo tells by itself how the Moon stood
        self.stack.setCurrentWidget(self.place_page if needs and self._known else self.pages[key])
        on_moon, on_list = key == MOON and not needs, key == COMING and not needs
        self.time.setVisible(on_moon)
        for w in (self.find, self.up_pick):
            w.setVisible(on_moon)
        for w in (self.span_pick, self.kind_menu, self.only):
            w.setVisible(on_list)
        self.top.refit(again=True)
        if key != MOON:
            self.time.stop()
        elif self.time.live:
            self._span_from(now_jd())
            self.time.go_live()
        if on_list:
            self._need_events()
        self._turn()
        self._fill_tonight()
        self._say()

    def _span_from(self, jd: float) -> None:
        self.time.set_span(jd - 1, jd + AHEAD)

    def _system_changed(self) -> None:
        self.time.set_system(self.system.key)
        self.calendar.set_system(self.system.key)
        self.table.viewport().update()
        self._fill_tonight()
        self._show_facts()
        self._say_eclipse()
        self._say_card()
        self._say()

    def _turn(self) -> None:
        south = self.site is not None and self.site[0] < 0
        self.big.level = self.up.key == HORIZON
        for v in (self.big, self.small):
            v.turn(self.view.key, south)
        self._draw()

    def _zone(self) -> str:
        return "UTC" if self.system.key == UTC_TIME else "local time"

    # ---- tonight ---------------------------------------------------------------------------------
    def _fill_tonight(self) -> None:
        e, site, zone = self.evening, self.site, self.system.key
        if e is None or site is None:
            return
        now = now_jd()
        s = moon.stand(now)
        far, size, lit = float(s.distance[0]), float(s.size[0]), float(s.lit[0])
        there, sun = float(moon.height(np.array([now]), site)[0]), float(tonight.height("sun", np.array([now]), site)[0])
        p = e.passage
        both = lambda jd: f"{day(jd, zone)}, {clock(jd, zone)}"  # noqa: E731
        other = lambda jd: f"{clock(jd, UTC_TIME if zone == LOCAL else LOCAL)} {'UTC' if zone == LOCAL else 'local time'}"  # noqa: E731
        moment_of = lambda jd, none: f"{both(jd)} ({other(jd)})" if jd else none  # noqa: E731
        never = p is None or p.highest < 0
        self.facts.set_rows([
            ("Phase", moon.name_of_phase(now)), ("Lit", f"{lit * 100:.0f} % of the disc"), ("Age", f"{moon.age(now):.1f} days since new Moon"),
            ("Distance", f"{far:,.0f} km", "From the middle of the Earth to the middle of the Moon"), ("Size", f"{size:.1f}′ across" + (", larger than usual" if size > 32.3 else ", smaller than usual" if size < 30 else ", about average")),
            ("Right now", sky(there, sun)),
            ("Rises", "Not tonight, it stays below the horizon" if never else moment_of(p.rise, "Up all the time around now")),
            ("Highest", "" if never else f"{moment_of(p.top, '')}, {p.highest:.0f}° high"),
            ("Sets", "Not tonight, it stays below the horizon" if never else moment_of(p.set, "Does not set around now")),
        ])  # fmt: skip
        clear_layout(self.best_list.layout())
        if e.look is None:
            self.best_title.setText("Best things to look at")
            self.best_note.setText("The Moon is not up in a dark sky from your place in the next 30 days.")
            self.small.wanted = []
        else:
            self.best_title.setText("Best things to look at tonight" if e.tonight else f"Best things to look at on {day(e.look, zone)}")
            shadow = float(moon.stand(e.look).lit[0])
            words = [] if e.tonight else ["The Moon is not up in a dark sky tonight, so this is for the next night on which it is."]
            words.append(f"Chosen for {both(e.look)} {self._zone()}, with the Moon {e.high:.0f}° high. Shadows change within hours.")
            if shadow > 0.97:
                words.append("Around full Moon the Sun shines straight down, so only places near the edge show shadows. The bright rays of Tycho, Copernicus and Kepler are at their best.")
            elif not e.picks:
                words.append("The crescent is so thin that none of the named places is well lit.")
            self.best_note.setText(" ".join(words))
            for i, q in enumerate(e.picks, 1):
                if i > 1:
                    self.best_list.layout().addWidget(hline())
                self.best_list.layout().addWidget(PickRow(i, q, self.show_place))
            self.small.wanted = [q.place for q in e.picks]
            self.small.note = f"As it looks {both(e.look)}. {CAPTION}"
            self.small.show_light(light_of(e.look, site))
        self.small.update()

    # ---- the large Moon --------------------------------------------------------------------------
    def _marks(self) -> None:
        self.big.show_names, self.big.show_landings = self.names.isChecked(), self.landings.isChecked()
        self.big.update()

    def _draw(self) -> None:
        site, t = self.site, self.time
        if site is None or self.chips.key != MOON:
            return
        if t.live and not t.start <= t.jd <= t.end:
            self._span_from(t.jd)
        self.big.show_light(light_of(t.jd, site), moon.lean(t.jd, site) if self.big.level else 0.0)
        s, at = moon.stand(t.jd, site), np.array([t.jd])
        lit = float(moon.stand(t.jd).lit[0])  # from the middle of the Earth, as almanacs and the Tonight view give it
        phase = f"{moon.name_of_phase(t.jd)}, {lit * 100:.0f} % lit"
        light = self.big.light
        if light is not None and light.shadow:
            apart, umbra = float(np.hypot(*light.shadow[:2])), light.shadow[2]
            phase = "Totally eclipsed by the Earth" if apart + 1 <= umbra else "Partly in the Earth's dark shadow" if apart - 1 < umbra else "Full Moon, in the Earth's faint half shadow"
        self.moon_now.setText(f"{phase}. {sky(float(moon.height(at, site)[0]), float(tonight.height('sun', at, site)[0]))}.")
        self.moon_now.setToolTip(f"Tipped towards us: {abs(float(s.lon[0])):.1f}° of its {'east' if s.lon[0] > 0 else 'west'} side, {abs(float(s.lat[0])):.1f}° of its {'north' if s.lat[0] > 0 else 'south'}")
        self.big.note = CAPTION

    def eventFilter(self, watched: Any, event: Any) -> bool:
        if watched is self.big and event.type() == QEvent.Type.Resize and self.card.isVisible():
            self.card.fit()
        return super().eventFilter(watched, event)

    def _look_up(self, text: str) -> None:
        self._names.setStringList([p.name for p in places.search(text)])

    def _found(self, text: str) -> None:
        hits = places.search(text, 1)
        if hits:
            self.show_place(hits[0])
        elif text.strip():
            self.card.show_place("Nothing found", f"No official name on the Moon contains “{text.strip()}”.", "")

    def show_place(self, p: places.Place) -> None:
        """On the large Moon, close up, at the time shown there."""
        if self.chips.key != MOON:
            self.chips.select(MOON)
            self._show_view(MOON)
            e = self.evening
            if e is not None and e.look is not None and any(q.place == p for q in e.picks):
                self._go_to(e.look)
        self._picked(p)
        self.big.choose(p, close=p.reachable)

    def _go_to(self, jd: float) -> None:
        self.time.stop()
        if not self.time.start <= jd <= self.time.end:
            self._span_from(jd)
        self.time.show_moment(jd)

    def _picked(self, p: places.Place | None) -> None:
        self.big.choose(p)
        if p is None:
            self.card.hide()
            self._lighting.cancel()
            return
        self._lit_at: tuple[float, float] | None | bool = False
        self._say_card()
        site = self.site
        if site is None or not p.reachable:
            return
        kept, now = self._year, now_jd()

        def work(_wanted: Callable[[], bool]) -> tuple[Any, Any]:
            year = kept if kept and kept[0] == site and now - kept[1].jd[0] < 3 else None
            if year is None:
                g = dark.grid(now, 370, site, 20)
                year = (site, g, moon.stand(g.jd, site))
            first = int(np.searchsorted(year[1].jd, now))
            g, s = year[1], year[2]
            rest = dark.Grid(site, g.jd[first:], g.sun[first:], g.moon[first:], g.a_day)
            return year, best.next_lit(p, rest, moon.Stand(*(getattr(s, k)[first:] for k in ("jd", "lon", "lat", "sun_lon", "sun_lat", "distance", "lit"))))

        self._lighting.run(work, self._have_light, self._failed)

    def _have_light(self, found: tuple[Any, Any]) -> None:
        self._year, self._lit_at = found
        self._say_card()

    def _say_card(self) -> None:
        p = self.big.chosen
        if p is None:
            return
        about = [f"{p.word}."]
        if p.kind != places.APOLLO:
            about.append(f"{size_words(p)[0].upper() + size_words(p)[1:]}.")
            if p.tall is not None:
                t = tall_words(p)
                about.append(f"{t[0].upper() + t[1:]}, from NASA's height map.")
            elif p.kind in (places.CRATER, places.SATELLITE, places.MOUNTAIN):
                about.append(f"{'Height' if p.kind == places.MOUNTAIN else 'Depth'} not known here.")
        if p.origin:
            about.append(p.origin if p.kind == places.APOLLO else f"Its name: {p.origin.rstrip('.')}.")
        if not p.reachable:
            when = "On the far side. It can never be seen from the Earth."
        elif self._lit_at is False:
            when = "Working out when it is next well lit"
        elif self._lit_at is None:
            when = "Not well lit in a dark sky from your place in the coming year."
        else:
            jd, high = self._lit_at  # type: ignore[misc]
            other = UTC_TIME if self.system.key == LOCAL else LOCAL
            when = f"Next well lit in your night sky: {day(jd, self.system.key)}, {clock(jd, self.system.key)} {self._zone()} ({clock(jd, other)} {'UTC' if other == UTC_TIME else 'local'}), the Moon {high:.0f}° high."
        self.card.show_place(p.name, " ".join(about), when)
        self.big.update()

    # ---- what comes next -------------------------------------------------------------------------
    def _need_events(self) -> None:
        site, days = self.site, self.span.key
        if site is None or self.chips.key != COMING:
            return
        key = (site, days, int(now_jd() * 24))
        if key == self._events_of:
            self._fill_events()
            return
        now = now_jd()
        if days == 1 and self.evening is not None:
            days = max(0.05, float(self.evening.night.sunrise or self.evening.night.jd[-1]) - now)
        self.veil.show_text("Working out a whole year. This takes some seconds." if days > 60 else "Working out what comes")

        def have(events: list[cm.Event]) -> None:
            self.veil.lift()
            self._events_of, self.events, self.chosen = key, events, None
            self._fill_events()

        self._coming.run(lambda wanted: cm.coming(now, days, site, wanted), have, self._failed)
        if self.next_eclipse is False:
            def seek(wanted: Callable[[], bool]) -> cm.Event | None:
                for k in range(ECLIPSE_YEARS):
                    for e in cm.lunar_eclipses(now + 365.25 * k, 365.25, site) if wanted() else []:
                        if e.best and not e.what.startswith("Faint"):
                            return e
                return None

            def got(e: cm.Event | None) -> None:
                self.next_eclipse = e
                self._say_eclipse()

            self._eclipsing.run(seek, got)

    def _say_eclipse(self) -> None:
        e = self.next_eclipse
        if e is False:
            text = ""
        elif e is None:
            text = f"No total or partial lunar eclipse can be seen from your place in the next {ECLIPSE_YEARS} years."
        else:
            text = f"Next good lunar eclipse from your place: {when_text(e.best[0], self.system.key)} {self._zone()}. {e.what}, the Moon {e.best[1]:.0f}° high."
        self.eclipse_line.setText(text)
        self.eclipse_line.setVisible(bool(text))

    def _fill_events(self) -> None:
        if self.events is None:
            return
        rows = [e for e in self.events if (e.best or not self.only.isChecked()) and self.kind.key in (ALL, e.kind)]
        self.model.set_rows(rows)
        self.table.setVisible(bool(rows))
        self.none.setVisible(not rows)
        self.none.setText("Nothing of this kind that you can see from your place in this time. Choose a longer time, or untick “Only what I can see”." if self.only.isChecked() else "Nothing of this kind in this time. Choose a longer time.")
        if rows and self.chosen not in rows:
            self.table.selectRow(0)
        self._choose(self.chosen if self.chosen in rows else rows[0] if rows else None)

    def _choose(self, e: cm.Event | None) -> None:
        self.chosen = e
        self._show_facts()

    def _show_facts(self) -> None:
        e, zone = self.chosen, self.system.key
        self.event_box.setVisible(e is not None)
        if e is None:
            return
        other = UTC_TIME if zone == LOCAL else LOCAL
        word = {UTC_TIME: "UTC", LOCAL: "local time"}
        stamp = lambda jd: f"{when_text(jd, zone)} {word[zone]} ({clock(jd, other)} {word[other]})"  # noqa: E731
        self.event_title.setText(e.what)
        middle = {cm.ECLIPSE: "Middle", cm.LETTERS: "Complete", cm.COVER: "Vanishes", cm.PAIR: "Closest", cm.EDGE: "Best"}.get(e.kind, "Exactly")
        rows = [(middle, ("About " if e.kind == cm.LETTERS else "") + stamp(e.jd))]
        if e.parts:
            rows += [(name, f"{clock(a, zone)} to {clock(b, zone)}") for name, a, b in e.parts]
        elif e.kind == cm.COVER and e.end:
            rows.append(("Comes back", stamp(e.end)))
        elif e.begin and e.end:
            rows.append(("Look between", f"{clock(e.begin, zone)} and {clock(e.end, zone)}"))
        rows.append(("From my place", f"Best {when_text(e.best[0], zone)}, the Moon {e.best[1]:.0f}° high" if e.best else self._why_not(e)))
        rows.append(("What to expect", f"{e.about}."))
        if e.note:
            rows.append(("How sure", e.note))
        self.event_facts.set_rows(rows)
        self.on_moon.setVisible(e.kind not in (cm.COVER, cm.PAIR))

    def _why_not(self, e: cm.Event) -> str:
        if e.kind == cm.PHASE and e.what == "New Moon":
            return "The Moon stands beside the Sun and cannot be seen"
        return "Not visible: the Moon is down, or the sky is too bright"

    def _show_event(self) -> None:
        e = self.chosen
        if e is None:
            return
        self.chips.select(MOON)
        self._show_view(MOON)
        self._picked(None)
        self._go_to(e.show if e.show is not None else e.best[0] if e.best else e.jd)
        self.big.whole()
        if e.kind == cm.LETTERS:
            self.big.look_at(*cm.X_PLACE, 130)

    # ---- other actions ---------------------------------------------------------------------------
    def showEvent(self, event: Any) -> None:
        self._away.stop()
        super().showEvent(event)

    def hideEvent(self, event: Any) -> None:
        self._away.start()
        super().hideEvent(event)

    def _let_go(self) -> None:
        self.big.forget()
        self.small.forget()
        relief.forget()

    def edit_place(self) -> None:
        self.ctx.navigate("settings", view="analysis")

    def _say(self) -> None:
        zone = "UTC" if self.system.key == UTC_TIME else "local time of this computer"
        self.status.setText("Matched and measured on this computer. Map and heights: NASA. Names: IAU." if self.chips.key == MINE
                            else f"Calculated on this computer, not measured. Times in {zone}. Map: NASA. Names: IAU.")  # fmt: skip
        self.status.setToolTip(plain_tip(self.status.text()))

    def _credits(self) -> None:
        inform(self, "Credits",
               f"{relief.CREDIT} Free to use. https://svs.gsfc.nasa.gov/4720\n\n"
               "Names and sizes: Gazetteer of Planetary Nomenclature, International Astronomical Union and US Geological Survey. Public domain. https://planetarynames.wr.usgs.gov\n\n"
               "Apollo landing sites: Wagner and others 2017, from pictures by the Lunar Reconnaissance Orbiter.\n\n"
               "Stars: Bright Star Catalogue, 5th edition, Hoffleit and Warren 1991. Their names: IAU Working Group on Star Names.\n\n"
               "None of these organisations has checked or endorsed this application.")  # fmt: skip

    def _about(self) -> None:
        inform(self, "About these numbers",
               "Everything here is calculated on this computer and works without the internet. Your place never leaves it.\n\n"
               "Compared with published tables, phases, rising and setting agree within a minute, lunar eclipses within 15 seconds, and stars hidden by the Moon within about half a minute. "
               "Rising and setting are for a flat horizon.\n\n"
               "Lunar X and V: no exact moment exists. Published times differ from one another by hours, so a window of about five hours is given. The V is taken to light up with the X.\n\n"
               "Sizes are the official ones of the IAU. Depths and heights were measured from NASA's height map and are rounded. Where the map could not tell, it says that they are not known.\n\n"
               "The best things to look at are chosen by how low the Sun stands there, how squarely the place faces us, and its size and depth. The weights are a matter of taste.\n\n"
               "The colour of the Moon in an eclipse is only typical. The real one depends on the air around the Earth on that day.")  # fmt: skip
