"""Sky events page: when known variable stars and transiting planets are predicted to change, and which of them suit you."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QSizePolicy, QWidget

from ..catalogues import events as ev
from ..catalogues import identity as idn
from ..core import privacy
from ..reporting.text import csv_text, write_csv
from . import exports, kit, theme
from . import format as fmt
from .background import run
from .choices import Choice, ChoiceMenu, Segments
from .context import AppContext
from .dip_graph import ALLOWED, DipGraph
from .fit_row import FitRow
from .flow import FlowRow
from .page import Page
from .params import guard_wheel
from .registry import PageEntry
from .rows import RowColumn, RowsModel
from .sky_lists import SkyLists, now_jd
from .widgets import KeyValues, NoteList, button, column, hline, inform, label, make_table, plain_tip, row

LOCAL, UTC_TIME = "local", "utc"
NORTH, SOUTH = "north", "south"
OLD_AFTER = 600  # seconds: then the page looks again what comes next
STALE_AFTER = 180  # days
NUMBER_COMING = 8
_ALIASES = {
    "algol": "betper", "mira": "omicet", "sheliak": "betlyr", "polaris": "alfumi", "mekbuda": "zetgem", "northstar": "alfumi",
    "tabbysstar": "kic8462852",
}  # fmt: skip
_GREEK = {
    "alpha": "alf", "beta": "bet", "gamma": "gam", "delta": "del", "epsilon": "eps", "zeta": "zet", "theta": "tet", "iota": "iot",
    "kappa": "kap", "lambda": "lam", "omicron": "omi", "sigma": "sig", "upsilon": "ups", "omega": "ome",
}  # fmt: skip
ABOUT_STARS = (
    "The catalogue gives no error for the times of variable stars. The uncertainty shown covers only the rounding of its "
    "numbers. The real one can be larger, above all when the reference time is old, because periods change slowly."
)
KIND_NOTES = {
    ev.ECLIPSE: "Shown is the deeper of the two eclipses in each orbit.",
    ev.MIRA: "Mira stars keep poor time. The brightest day can come weeks before or after the one predicted, so only a date is given.",
}


# ---- times as text -----------------------------------------------------------------------------
def moment(jd: float, system: str = UTC_TIME) -> datetime:
    t = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=jd - 2440587.5)
    return t.astimezone() if system == LOCAL else t


def when_text(jd: float, system: str, date_only: bool = False) -> str:
    t = moment(jd + 0 if date_only else jd + 30 / 86400, system)  # to the nearest minute
    day = f"{t:%a} {t.day} {t:%b %Y}"
    return day if date_only else f"{day}, {t:%H:%M}"


def span_text(days: float) -> str:
    minutes = days * 1440
    if minutes < 1:
        return "under 1 min"
    if minutes < 100:
        return f"{minutes:.0f} min"
    return f"{minutes / 60:.1f} h" if days < 2 else f"{days:.0f} days"


def length_text(days: float) -> str:
    minutes = round(days * 1440)
    if minutes < 60:
        return f"{max(minutes, 1)} min"
    if days < 2:
        return f"{minutes // 60} h {minutes % 60} min" if minutes % 60 else f"{minutes // 60} h"
    return f"{days:.1f} days" if days < 20 else f"{days:.0f} days"


def rough_text(days: float) -> str:
    """For durations known to two digits at best."""
    value, unit = (days * 1440, "min") if days < 1 / 24 else (days * 24, "h") if days < 2 else (days, "days")
    return f"about {float(f'{value:.2g}'):g} {unit}"


def lasts_text(e: ev.Known) -> str:
    days, basis = ev.lasts(e)
    if days is None:
        return "Not stated"
    if basis == ev.CYCLE:
        return f"Cycle of {length_text(days)}"
    return length_text(days) if basis == ev.PUBLISHED else rough_text(days)


ABOUT_LENGTH = {
    ev.PUBLISHED: "From the beginning to the end of the transit, as published",
    ev.ROUNDED: "From the beginning to the end of the eclipse. Published in whole percent of the period, so it is approximate.",
    ev.HALF_ORBIT: "Half an orbit. The light of this kind of star never stops changing: one eclipse follows the other without a pause.",
    ev.CYCLE: "From one brightest moment to the next. The star brightens and fades all the time.",
    "": "No catalogue used here says how long it lasts.",
}


def error_text(r: Row) -> str:
    if r.error is None:
        return "Not stated"
    if r.e.rounded_only:
        return f"at least {span_text(r.error)}" if r.error * 1440 >= 1 else "some seconds"
    return span_text(r.error)


# ---- rows and filters --------------------------------------------------------------------------
@dataclass(slots=True)
class Row:
    index: int  # in the lists
    e: ev.Known
    jd: float
    error: float | None
    altitude: float | None
    sun: float | None
    share: float | None  # of the light that is missing at the faintest moment

    @property
    def visible(self) -> bool:
        return self.altitude is not None and self.sun is not None and self.altitude >= ev.MIN_ALTITUDE and self.sun <= ev.MAX_SUN


def share_of(e: ev.Known) -> float | None:
    if e.change is None:
        return None
    return e.change if e.kind == ev.TRANSIT else 1 - 10 ** (-0.4 * e.change)


def rows_of(lists: ev.Lists, p: ev.Predicted) -> list[Row]:
    def value(a: np.ndarray, i: int) -> float | None:
        return float(a[i]) if np.isfinite(a[i]) else None

    out = [
        Row(int(i), e := lists.entries[i], float(p.jd[i]), value(p.error, i), value(p.altitude, i), value(p.sun, i), share_of(e))
        for i in np.flatnonzero(np.isfinite(p.jd))
    ]
    out.sort(key=lambda r: r.jd)
    return out


MOST_NAMED = 300  # objects looked up beyond the chosen days: half a name can fit thousands
FAR_AHEAD = 1100.0  # days: longer than the period of nearly every entry


def rows_beyond(lists: ev.Lists, words: str, have: Iterable[int], start: float, site: tuple[float, float] | None, only_visible: bool) -> list[Row]:
    """The next event of everything with this name that has none in the chosen days."""
    taken = set(have)
    found = [i for i, e in enumerate(lists.entries) if i not in taken and (words in plain(e.name) or words in plain(e.ident))]
    found.sort(key=lambda i: (plain(lists.entries[i].name) != words, len(lists.entries[i].name)))
    found = found[:MOST_NAMED]
    if not found:
        return []
    some = ev.Lists([lists.entries[i] for i in found], lists.fetched, lists.lengths)
    rows = rows_of(some, ev.predict(some, start, FAR_AHEAD, site, only_visible and site is not None))
    for r in rows:
        r.index = found[r.index]
    return rows


@dataclass(slots=True)
class Filter:
    kind: str = ""
    hemisphere: str = ""
    constellation: str = ""
    mag: float = 0.0  # 0: any
    share: float = 0.0
    words: str = ""


def plain(text: str) -> str:
    """Names as people type them: "Beta Persei" stays, "beta per", "Bet Per" and "betper" become the same."""
    words = [_GREEK.get(w, w) for w in text.casefold().replace("-", " ").replace("'", "").split()]
    joined = "".join(words)
    return _ALIASES.get(joined, joined)


def passes(r: Row, f: Filter, skip: str = "") -> bool:
    e = r.e
    if f.kind and skip != "kind" and e.kind != f.kind:
        return False
    if (f.hemisphere == NORTH and e.dec < 0) or (f.hemisphere == SOUTH and e.dec >= 0):
        return False
    if f.constellation and skip != "constellation" and e.constellation != f.constellation:
        return False
    if f.mag and (e.mag is None or e.mag > f.mag):
        return False
    if f.share and (r.share is None or r.share < f.share):
        return False
    return not f.words or f.words in plain(e.name) or f.words in plain(e.ident)


# ---- table -------------------------------------------------------------------------------------
def wait_text(days: float) -> str:
    """How long until something, as people say it."""
    minutes = max(round(days * 1440), 1)
    if minutes < 60:
        return f"{minutes} min"
    if minutes < 600:
        return f"{minutes // 60} h {minutes % 60} min" if minutes % 60 else f"{minutes // 60} h"
    if days < 2:
        return f"{round(days * 24)} h"
    return f"{round(days)} days"


def happens(r: Row) -> str:
    """What happens and whether it is still to come, seen from now."""
    now, word = now_jd(), {ev.TRANSIT: "Transit", ev.ECLIPSE: "Eclipse"}.get(r.e.kind)
    half, error = (r.e.duration or 0) / 2, r.error or 0
    if ev.only_a_date(r.e.kind, r.error):
        days = round(r.jd - now)
        when = f"in {fmt.count(days, 'day')}" if days >= 1 else "about now" if days > -1 else "is over"
        return f"{word or ev.HAPPENS[r.e.kind]} {when}"
    if word is None or not half:  # one moment: the brightest, or the middle of something that lasts nobody says how long
        name = f"{word} middle" if word else ev.HAPPENS[r.e.kind]
        return f"{name} in {wait_text(r.jd - now)}" if r.jd > now else f"{name}, just passed"
    if error >= half and abs(now - r.jd) <= error:
        return f"{word} may be happening now"
    if now < r.jd - half:
        return f"{word} starts in {wait_text(r.jd - half - now)}"
    return f"{word} happening now" if now <= r.jd + half else f"{word} finished"


def time_tip(r: Row, system: str) -> str:
    """What the time in the table is the time of."""
    what = {ev.TRANSIT: "Halfway through the transit", ev.ECLIPSE: "Halfway through the eclipse"}.get(r.e.kind, "The brightest moment")
    if r.e.duration and not ev.only_a_date(r.e.kind, r.error):
        what += f". It starts {when_text(r.jd - r.e.duration / 2, system)} and ends {when_text(r.jd + r.e.duration / 2, system)}"
    return f"{what}. {when_text(r.jd, UTC_TIME)} UTC"


def change_text(e: ev.Known) -> str:
    if e.change is None:
        return "Not stated"
    return f"{e.change * 100:.2g} %" if e.kind == ev.TRANSIT else f"{e.change:.2f} mag"


def type_words(code: str) -> str:
    words = idn.vsx_type(code)[0]
    return f"{words[0].upper()}{words[1:]} ({code})" if words else code


def mag_words(e: ev.Known) -> str:
    return ", ".join(t for t in ("" if e.kind == ev.TRANSIT else "at its brightest", f"band {e.band}" if e.band else "") if t)


def sky_text(altitude: float | None, sun: float | None, date_only: bool = False) -> str:
    if altitude is None or sun is None:
        return ""
    if date_only:
        return f"Up to {altitude:.0f}° at night" if altitude >= 1 else "Not up at night"
    if altitude < 0:
        return "Below horizon"
    return f"{altitude:.0f}°, {'dark' if sun <= ev.MAX_SUN else 'twilight' if sun < -0.8 else 'daylight'}"


def altitude_text(r: Row) -> str:
    return sky_text(r.altitude, r.sun, ev.only_a_date(r.e.kind, r.error))


def columns_for(system: str, with_site: bool) -> tuple[RowColumn, ...]:
    title = "Predicted (local time)" if system == LOCAL else "Predicted (UTC)"
    site = (RowColumn("At your site", altitude_text, lambda r: r.altitude, width=124,
                      tip=lambda _r: "Height above the horizon at the predicted moment, and how dark the sky is"),)  # fmt: skip
    return (
        RowColumn(title, lambda r: when_text(r.jd, system, ev.only_a_date(r.e.kind, r.error)), lambda r: r.jd, width=176,
                  tip=lambda r: time_tip(r, system)),
        RowColumn("Uncertainty", error_text, lambda r: r.error, width=112, tip=lambda r: ABOUT_STARS if r.e.rounded_only else ""),
        RowColumn("Name", lambda r: r.e.name, lambda r: r.e.name.casefold(), width=150),
        RowColumn("What happens", happens, lambda r: f"{r.e.kind} {r.jd:.5f}", width=206),
        RowColumn("Lasts", lambda r: lasts_text(r.e), lambda r: ev.lasts(r.e)[0], width=132, tip=lambda r: ABOUT_LENGTH[ev.lasts(r.e)[1]]),
        *(site if with_site else ()),
        RowColumn("Constellation", lambda r: r.e.constellation, width=118),
        RowColumn("Magnitude", lambda r: "Not stated" if r.e.mag is None else f"{r.e.mag:.1f}", lambda r: r.e.mag, right=True, width=88,
                  tip=lambda r: mag_words(r.e)),
        RowColumn("Change", lambda r: change_text(r.e), lambda r: r.share, right=True, width=92,
                  tip=lambda r: "" if r.share is None else f"{r.share * 100:.2g} % of the light is missing at the faintest moment"),
    )  # fmt: skip


def table_text(rows: Sequence[Row], fetched: str) -> str:
    """The rows as CSV, always with the time in UTC."""
    names = ("Predicted (UTC)", "Predicted (local time)", "JD (UTC)", "Uncertainty (days)", "Uncertainty is", "Name", "What happens", "Type",
             "Constellation", "RA (J2000, deg)", "Dec (J2000, deg)", "Magnitude", "Band", "Change", "Change unit", "Duration (h)",
             "Duration is", "Rise to the brightest moment (h)", "Period (days)", "Reference time (HJD, planets BJD TDB)", "Source", "Notes")  # fmt: skip

    kinds = {ev.PUBLISHED: "as published", ev.ROUNDED: "published in whole percent of the period", ev.HALF_ORBIT: "half an orbit, no pause between eclipses",
             ev.CYCLE: "one full cycle"}  # fmt: skip

    def line(r: Row) -> tuple[Any, ...]:
        e = r.e
        days, basis = ev.lasts(e)
        return (
            f"{moment(r.jd):%Y-%m-%d %H:%M}", f"{moment(r.jd, LOCAL):%Y-%m-%d %H:%M}", round(r.jd, 5), r.error,
            "" if r.error is None else "rounding only, a lower limit" if e.rounded_only else "as published", e.name, ev.HAPPENS[e.kind], e.type,
            e.constellation, e.ra, e.dec, e.mag, e.band, e.change, "" if e.change is None else "share of light" if e.kind == ev.TRANSIT else "mag",
            None if days is None else round(days * 24, 3), kinds.get(basis, ""), None if e.rise is None else round(e.rise * 24, 3), e.period, e.t0, e.reference, e.notes,
        )  # fmt: skip

    return csv_text(names, [line(r) for r in rows], (
        "Predictions calculated from public catalogues. Nothing here was measured by your telescope.",
        f"Lists fetched {fetched}. {ev.SOURCES}", ABOUT_STARS,
    ))  # fmt: skip


@dataclass(slots=True)
class Prediction:
    rows: list[Row]
    left_out: int
    site: tuple[float, float] | None


def rough(site: Any) -> tuple[float, float] | None:
    """The place to 0.1 degrees (11 km). Which events are listed would otherwise tell more than that to whoever gets the list."""
    return None if site is None else (privacy.coarse(site.lat_deg), privacy.coarse(site.lon_deg))  # type: ignore[return-value]


class SkyEventsPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.sky = SkyLists.of(ctx)
        self.rows: list[Row] = []
        self.site: tuple[float, float] | None = None
        self._left_out, self._made, self._chosen = 0, 0.0, -1
        self._beyond: tuple[Any, list[Row]] = (None, [])  # for which name, and its events after the chosen days
        self._drawn_from: ev.Lists | None = None

        self.when = Choice("When", [(1, "24 hours"), (7, "7 days"), (30, "30 days"), (90, "3 months")], "sky.when", 7)
        self.system = Choice("Times", [(LOCAL, "Local time"), (UTC_TIME, "UTC")], "sky.system")
        self.hemisphere = Choice("Half of the sky", [("", "Whole sky"), (NORTH, "Northern"), (SOUTH, "Southern")], "sky.hemisphere")
        self._build_top()
        self._build_filters()
        self._build_table()
        self.panel = kit.SidePanel("sky")
        self._build_details()
        main = QWidget()
        main.setLayout(column(self.message, self.filters, hline(), self.table, hline(), self.foot, spacing=0))
        main.layout().setStretch(3, 1)
        self.veil = kit.Veil(self.table)
        self.host = kit.PanelHost(main, self.panel, replace_below=900)
        self.body.addWidget(self.host, 1)

        self.when.changed.connect(self._predict)
        self.system.changed.connect(self._new_columns)
        self.hemisphere.changed.connect(self._filter)
        self.sky.changed.connect(self._lists_changed)
        ctx.settings_changed.connect(self._settings_changed)
        self._clock = QTimer(self, interval=60_000)
        self._clock.timeout.connect(self._look_again)
        self._clock.start()

    # ---- construction --------------------------------------------------------------------------
    def _build_top(self) -> None:
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find by name")
        self.search.setAccessibleName("Find a star or planet by name")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(220)
        self.search.setMinimumWidth(130)
        self._typing = QTimer(self, singleShot=True, interval=200)
        self._typing.timeout.connect(self._filter)
        self.search.textChanged.connect(lambda _t: self._typing.start())
        QShortcut(QKeySequence("Ctrl+F"), self, self.search.setFocus, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.when_buttons = Segments(self.when)
        self.when_menu = button("", None, "quiet", tip="How far ahead")
        self.when_menu.setProperty("menu", "true")
        self.when_menu.setMenu(ChoiceMenu(self.when, self.when_menu))
        self.when.updated.connect(self._name_when)
        self._name_when()
        self.export = button("Export", self._export, "quiet", "export", "Save the rows of this list as a table (CSV)")
        self.export.setAccessibleName("Export")
        self.more = kit.more_button()
        menu = self.more.menu()
        menu.addMenu(ChoiceMenu(self.system, self.more))
        actions = kit.fill_menu(menu, [
            None, ("Fetch measurements of clicked stars", lambda on: kit.remember(ALLOWED, on), bool(kit.recall(ALLOWED, False))), None, ("Update the lists", self._fetch), ("About these predictions", self._about),
        ])  # fmt: skip
        self.fetch_action = actions["Fetch measurements of clicked stars"]
        menu.aboutToShow.connect(self._show_consent)
        self.update_action = actions["Update the lists"]

        def wide(on: bool) -> None:
            self.when_buttons.setVisible(on)
            self.when_menu.setVisible(not on)

        def named(on: bool) -> None:
            self.export.setText("Export" if on else "")

        self.top = FitRow(self.search, self.when_buttons, self.when_menu, None, self.export, self.more,
                          steps=(lambda: (wide(True), named(True)), lambda: (wide(True), named(False)), lambda: (wide(False), named(False))))  # fmt: skip
        self.tool_row.addWidget(self.top, 1)

    def _show_consent(self) -> None:
        self.fetch_action.blockSignals(True)
        self.fetch_action.setChecked(bool(kit.recall(ALLOWED, False)))
        self.fetch_action.blockSignals(False)

    def _name_when(self) -> None:
        self.when_menu.setText(f"Next {self.when.text}")
        self.when_menu.setAccessibleName(f"How far ahead: {self.when.text}")

    def _combo(self, name: str, items: Sequence[tuple[Any, str]], memory: str, default: Any) -> QComboBox:
        c = QComboBox()
        c.setAccessibleName(name)
        c.setToolTip(plain_tip(name))
        for key, text in items:
            c.addItem(text, key)
        kept = kit.recall(memory, default)
        c.setCurrentIndex(max(0, c.findData(kept)))
        guard_wheel(c, self)
        c.currentIndexChanged.connect(lambda _i: (kit.remember(memory, c.currentData()), self._filter()))
        return c

    def _build_filters(self) -> None:
        self.message = kit.Banner()
        self.kinds = kit.ChipRow("Kind of event")
        self.kinds.key = kit.recall("sky.kind", "")
        self.kinds.chosen.connect(self._kind_chosen)
        self.constellation = QComboBox()
        self.constellation.setAccessibleName("Constellation")
        self.constellation.setToolTip("Constellation")
        self.constellation.setMaxVisibleItems(16)
        self.constellation.setStyleSheet("QComboBox { combobox-popup: 0; }")  # a list that scrolls, not one as tall as the screen
        self.constellation.addItem("All constellations", "")
        if kept := kit.recall("sky.constellation", ""):
            self.constellation.addItem(kept, kept)
            self.constellation.setCurrentIndex(1)
        self.constellation.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.constellation.setMinimumContentsLength(17)
        guard_wheel(self.constellation, self)
        self.constellation.currentIndexChanged.connect(self._constellation_chosen)
        self.mag = self._combo("Brightness at its brightest", (
            (0.0, "Any brightness"), (12.0, "Magnitude 12 or brighter"), (10.0, "Magnitude 10 or brighter"),
            (8.0, "Magnitude 8 or brighter"), (6.0, "Visible to the naked eye (6)"),
        ), "sky.mag", 12.0)  # fmt: skip
        self.change = self._combo("How much of the light goes missing", (
            (0.0, "Any change"), (0.01, "Changes by 1 % or more"), (0.05, "Changes by 5 % or more"), (0.1, "Changes by 10 % or more"),
            (0.5, "Changes by half or more"),
        ), "sky.change", 0.0)  # fmt: skip
        self.visible = QCheckBox("Up in the dark at my site")
        self.visible.setChecked(bool(kit.recall("sky.visible", False)))
        self.visible.toggled.connect(self._visible_toggled)
        self.halves = Segments(self.hemisphere)
        self.halves.setToolTip("Which half of the sky the star is in: north or south of the celestial equator")
        chosen = FlowRow(self.halves, self.constellation, self.mag, self.change, self.visible, spacing=theme.S2)
        self.filters = QWidget()
        self.filters.setLayout(column(self.kinds, chosen, spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))

    def _build_table(self) -> None:
        self.model = RowsModel(columns_for(self.system.key, False))
        self.table = make_table(self.model)
        self.table.setSelectionMode(self.table.SelectionMode.SingleSelection)
        self.table.setAccessibleName("Predicted events")
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._row_changed())
        self.table.clicked.connect(lambda _i: self.panel.open("event"))
        self.table.activated.connect(lambda _i: self.panel.open("event"))
        self.none = QWidget(self.table)
        self.none_text = label(role="dim", wrap=True)
        self.none_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clear = button("Clear the filters", self.clear_filters)
        self.none.setLayout(column(None, self.none_text, row(None, self.clear, None), None, spacing=theme.S3))
        self.none.hide()
        self.status = label(role="faint")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.foot = QWidget()
        self.foot.setLayout(row(self.status, margins=(theme.S4, 6, theme.S4, 6)))
        self._widths()

    def _widths(self) -> None:
        for i, c in enumerate(self.model.columns):
            self.table.setColumnWidth(i, c.width)

    def _build_details(self) -> None:
        self.nothing = label("Choose a row to see its details.", "dim", wrap=True)
        self.what = label(role="strong", wrap=True)
        self.origin = kit.origin_tag("catalogue")
        self.next = KeyValues(104)
        self.warnings = NoteList(kind="warn")
        self.dip = DipGraph(self.sky)
        self.coming_title = label("After that", "heading")
        self.coming = KeyValues(170)
        self.facts_title = label("From the catalogue", "heading")
        self.facts = KeyValues(104)
        self.notes = NoteList()
        self.link = button("Open its catalogue page", self._open_link, "link")
        self.details = QWidget()
        self.details.setLayout(column(self.what, self.origin, self.next, self.warnings, self.dip, self.coming_title, self.coming, self.facts_title,
                                      self.facts, self.link, self.notes, spacing=theme.S3))  # fmt: skip
        self.panel.add("event", "Event", column_widget(self.nothing, self.details))
        self._show_details()

    # ---- the lists -----------------------------------------------------------------------------
    def refresh(self) -> None:
        self.sky.read()
        self._lists_changed()

    def _settings_changed(self) -> None:
        self._made = 0.0
        if self.isVisible():
            self._lists_changed()

    def _look_again(self) -> None:
        if not self.isVisible() or self.sky.lists is None:
            return
        if time.monotonic() - self._made > OLD_AFTER:
            self._predict()
            return
        self.table.viewport().update()  # "starts in 5 min" is worked out anew when it is drawn
        if self.chosen is not None:
            self.what.setText(happens(self.chosen))

    def _fetch(self) -> None:
        if self.ctx.settings.online_enabled:
            self.sky.fetch()
        else:
            self._lists_changed()
            self.message.show_message("info", "Online lookups are switched off, so the lists cannot be fetched.",
                                      ("Open settings", lambda: self.ctx.navigate("settings")))  # fmt: skip

    def _lists_changed(self) -> None:
        sky = self.sky
        self.update_action.setEnabled(not sky.busy)
        if sky.lists is None:
            if sky.busy:
                self.show_empty("Fetching the lists", f"{sky.text}. This takes about half a minute.")
            elif not sky.ready:
                self.show_loading("Reading the lists")
            elif not self.ctx.settings.online_enabled:
                self.show_empty(
                    "Known variable stars and planet transits",
                    "This page needs public lists. Online lookups are switched off, so they cannot be fetched yet.",
                    ("Open settings", lambda: self.ctx.navigate("settings")))  # fmt: skip
            else:
                problem = f"That did not work: {sky.problem}\n\n" if sky.problem else ""
                self.show_empty(
                    "Known variable stars and planet transits",
                    f"{problem}See when they are predicted to change brightness. The lists come from AAVSO VSX, the General "
                    "Catalogue of Variable Stars and the NASA Exoplanet Archive, about 25 MB. Nothing about you, your exposures or your site is sent.",
                    ("Try again" if sky.problem else "Download the lists", self.sky.fetch))  # fmt: skip
            return
        self.show_content()
        if sky.busy:
            self.message.show_message("info", f"Updating the lists: {sky.text}", closable=False)
        elif sky.problem:
            self.message.show_message("warn", f"The lists could not be updated, so the earlier ones are shown. {sky.problem}", ("Try again", self._fetch))
        elif not sky.lists.lengths and self.ctx.settings.online_enabled:
            self.message.show_message("info", "New: how long the eclipses of stars last. Update the lists once to see it.", ("Update now", self._fetch))
        else:
            self.message.hide()
        if self._drawn_from is not sky.lists or time.monotonic() - self._made > OLD_AFTER:
            self._predict()

    def _predict(self) -> None:
        lists = self.sky.lists
        if lists is None:
            return
        self._drawn_from, self._made = lists, time.monotonic()
        days, only, start = self.when.key, self.visible.isChecked(), now_jd()
        store, ds, settings = self.ctx.store, self.ctx.dataset_id, self.ctx.settings
        if not self.rows:
            self.veil.show_text("Working out the times")

        def work(wanted: Callable[[], bool]) -> Prediction:
            from ..photometry.timing import observer_site

            found = observer_site(store.exposures(ds) if ds is not None else [], settings)
            site = rough(found)
            p = ev.predict(lists, start, days, site, only and site is not None, wanted)
            return Prediction(rows_of(lists, p), ev.unpredictable(lists, start), site)

        self.latest.run(work, self._predicted, self._failed)

    def _failed(self, exc: Exception) -> None:
        self.veil.lift()
        self.message.show_message("error", f"The times could not be worked out. {exc}", ("Try again", self._predict))

    def _predicted(self, p: Prediction) -> None:
        self.veil.lift()
        had_site = self.site is not None
        self.rows, self.site, self._left_out = p.rows, p.site, p.left_out
        self._beyond = (None, [])
        known = p.site is not None
        self.visible.setEnabled(known)
        self.visible.setToolTip(
            f"At least {ev.MIN_ALTITUDE:.0f}° high, with the Sun at least {-ev.MAX_SUN:.0f}° below the horizon, at the predicted moment. "
            "Worked out on this computer." if known
            else "Your observing site is not known. Enter it in Settings, or choose a dataset whose files name it.")  # fmt: skip
        if known != had_site or len(self.model.columns) != len(columns_for(self.system.key, known)):
            self._new_columns()
        self._filter()

    # ---- filters -------------------------------------------------------------------------------
    @property
    def filter(self) -> Filter:
        return Filter(self.kinds.key or "", self.hemisphere.key, self.constellation.currentData() or "", self.mag.currentData(),
                      self.change.currentData(), plain(self.search.text()))  # fmt: skip

    def activate(self, kind: str | None = None, **_: Any) -> None:
        """``kind`` is a key of events.KINDS."""
        if kind in ev.KINDS:
            self.kinds.go_to(kind)

    def _kind_chosen(self, key: str) -> None:
        kit.remember("sky.kind", key)
        self._filter()

    def _constellation_chosen(self, _i: int) -> None:
        kit.remember("sky.constellation", self.constellation.currentData())
        self._filter()

    def _visible_toggled(self, on: bool) -> None:
        kit.remember("sky.visible", on)
        self._predict()

    def clear_filters(self) -> None:
        """Everything but the name typed in, unless that is what finds nothing."""
        if self.filter == Filter(words=self.filter.words) and not self.visible.isChecked():
            self.search.clear()
        for box in (self.constellation, self.mag, self.change):
            box.setCurrentIndex(0)
        self.kinds.select("")
        kit.remember("sky.kind", "")
        self.hemisphere.pick("")
        self.visible.setChecked(False)
        self._filter()

    def _rows_for(self, words: str) -> list[Row]:
        """The rows of the chosen days. Whoever asks for a name wants its next event, however far away that is."""
        lists = self.sky.lists
        if len(words) < 2 or lists is None:
            return self.rows
        if self._beyond[0] != words:
            only = self.visible.isChecked() and self.site is not None
            self._beyond = (words, rows_beyond(lists, words, (r.index for r in self.rows), now_jd(), self.site, only))
        return sorted([*self.rows, *self._beyond[1]], key=lambda r: r.jd)

    def _filter(self) -> None:
        f = self.filter
        rows = self._rows_for(f.words)
        per_kind = Counter(r.e.kind for r in rows if passes(r, f, "kind"))
        chips = [("", "All", per_kind.total()), *((k, t, per_kind[k]) for k, t in ev.KINDS.items())]
        self.kinds.set_chips(chips, f.kind)
        per_place = Counter(r.e.constellation for r in rows if passes(r, f, "constellation"))
        box = self.constellation
        box.blockSignals(True)
        box.clear()
        box.addItem("All constellations", "")
        for name in sorted({*per_place, *([f.constellation] if f.constellation else [])}):
            box.addItem(f"{name}  {per_place[name]:,}", name)
        box.setCurrentIndex(max(0, box.findData(f.constellation)))
        box.blockSignals(False)
        shown = [r for r in rows if passes(r, f)]
        if f.words:  # the very name first, then the others by time
            shown.sort(key=lambda r: plain(r.e.name) != f.words)
        self.model.set_rows(shown)
        self._select()
        self.none.setVisible(not shown)
        self.none.setGeometry(self.table.rect())
        by_name = f.words and (f != Filter(words=f.words) or self.visible.isChecked())
        self.none_text.setText(
            "Nothing with this name matches the other filters." if by_name
            else "Nothing with this name is in the lists, or its period is too uncertain to predict from." if f.words
            else "No predicted event matches. Look further ahead, or loosen the filters.")  # fmt: skip
        self.clear.setText("Clear the other filters" if by_name else "Clear the name" if f.words else "Clear the filters")
        self.export.setEnabled(bool(shown))
        self.export.setToolTip("Save the rows of this list as a table (CSV)" if shown else "There is nothing in the list")
        self._say(len(shown), len(f.words) > 1)

    def _say(self, n: int, by_name: bool = False) -> None:
        lists = self.sky.lists
        if lists is None:
            return
        then = fmt.parse_time(lists.fetched)
        old = then is not None and (datetime.now(UTC) - then).days > STALE_AFTER
        span = "with this name" if by_name else f"with an event in the next {self.when.text}"
        ahead = "each with its next event, however far ahead" if by_name else "each with its next one"
        text = f"{fmt.count(n, 'object')} {span}, {ahead}. Predicted from catalogues, not measured."
        self.status.setText(f"{text} Lists from {fmt.date(lists.fetched)}{', update them in the menu' if old else ''}.")
        self.status.setToolTip(plain_tip(self.status.text()))

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.none.setGeometry(self.table.rect())

    def _new_columns(self) -> None:
        self.model.beginResetModel()
        self.model.columns = columns_for(self.system.key, self.site is not None)
        self.model.endResetModel()
        self._widths()
        self._select()
        self._show_details()

    # ---- one event -----------------------------------------------------------------------------
    @property
    def chosen(self) -> Row | None:
        found = self.table.selectionModel().selectedRows()
        return self.model.rows[found[0].row()] if found else None

    def _select(self) -> None:
        """Choose the same star again after the rows changed."""
        at = next((n for n, r in enumerate(self.model.rows) if r.index == self._chosen), None)
        if at is not None:
            self.table.selectRow(at)
        else:
            self.table.clearSelection()
        self._show_details()

    def _row_changed(self) -> None:
        r = self.chosen
        if r is not None:
            self._chosen = r.index
        self._show_details()

    def _show_details(self) -> None:
        r, lists = self.chosen, self.sky.lists
        self.nothing.setVisible(r is None)
        self.details.setVisible(r is not None)
        self.panel.set_title("event", r.e.name if r else "Event")
        if r is None or lists is None or r.index >= len(lists):
            self.dip.show_entry(None)
            return
        e, date_only = r.e, ev.only_a_date(r.e.kind, r.error)
        self.what.setText(happens(r))
        first, other = (LOCAL, UTC_TIME) if self.system.key == LOCAL else (UTC_TIME, LOCAL)
        names = {LOCAL: "Local time", UTC_TIME: "UTC"}
        name = "Halfway" if e.kind in (ev.TRANSIT, ev.ECLIPSE) else "Brightest"
        facts = [(f"{name}, {names[s] if s == UTC_TIME else 'local'}", when_text(r.jd, s, date_only)) for s in (first, other)]
        if e.duration:
            about = "" if e.kind == ev.TRANSIT else " about"
            for title, jd in ((f"Starts{about}", r.jd - e.duration / 2), (f"Ends{about}", r.jd + e.duration / 2)):
                there = sky_text(*ev.at_site(e, jd, self.site)) if self.site else ""
                facts.append((title, when_text(jd, first, date_only) + (f"\n{there}" if there else "")))
        _, basis = ev.lasts(e)
        if basis == ev.CYCLE:
            facts.append(("Full cycle", length_text(e.period)))
            if e.rise:
                facts.append(("Of that", f"{rough_text(e.rise)} brightening, {rough_text(e.period - e.rise)} fading"))
        else:
            facts.append(("Lasts", lasts_text(e) + (", half an orbit" if basis == ev.HALF_ORBIT else "")))
        facts.append(("Uncertainty", f"± {error_text(r)}" if r.error is not None else "Not stated"))
        if r.altitude is not None:
            facts.append(("At your site", altitude_text(r)))
        self.next.set_rows(facts)
        self.dip.show_entry(e)
        self.warnings.set_texts([e.notes] if e.notes else [], "warn")
        later = [x for x in ev.coming(lists, r.index, r.jd + 1e-3 + (e.duration or 0) / 2, NUMBER_COMING, self.site)]
        self.coming.set_rows([
            (when_text(x.jd, first, ev.only_a_date(e.kind, x.error)),
             sky_text(x.altitude, x.sun, ev.only_a_date(e.kind, x.error))) for x in later
        ])  # fmt: skip
        ago = (now_jd() - e.t0) / 365.25
        change = {ev.TRANSIT: "Transit depth"}.get(e.kind, "Brightness range")
        self.facts.set_rows([
            ("Type", e.type if e.kind == ev.TRANSIT else type_words(e.type)),
            ("Constellation", e.constellation),
            ("Position", f"{fmt.ra(e.ra)}, {fmt.dec(e.dec)} (J2000)"),
            ("Magnitude", "Not stated" if e.mag is None else f"{e.mag:.2f} {mag_words(e)}"),
            (change, change_text(e)),
            ("Period", f"{e.period:.8g} days"),
            ("Counted from", f"{when_text(e.t0, UTC_TIME, True)}, {f'{ago:.0f} years ago' if ago >= 1.5 else 'about a year ago or less'}"),
            ("Source", e.reference),
        ])  # fmt: skip
        self.notes.set_texts([t for t in (KIND_NOTES.get(e.kind, ""), ABOUT_STARS if e.rounded_only else "") if t])

    def _open_link(self) -> None:
        r = self.chosen
        if r is not None:
            QDesktopServices.openUrl(QUrl(ev.page_of(r.e)))

    # ---- other actions -------------------------------------------------------------------------
    def _about(self) -> None:
        inform(self, "About these predictions",
               "A prediction is a published reference time plus a whole number of periods, turned into the time at which the light reaches "
               "the Earth. It comes from catalogues and was not measured by your telescope.\n\n"
               f"{ABOUT_STARS}\n\n"
               f"Included are variable stars up to magnitude {ev.MAX_MAG:g} that repeat regularly, and all known transiting planets with a "
               "published transit time. Irregular, semi-regular and spotted stars are left out, because a period alone does not say when they "
               f"will be bright.\n\nHow long something lasts is published for most planets and for some eclipsing stars. Stars that change without a pause "
               "show half an orbit, pulsating stars one full cycle. Where no catalogue says it, it reads Not stated.\n\n"
               f"{fmt.count(self._left_out, 'more object')} left out because the prediction could be wrong by more than "
               f"{ev.MAX_LOST * 100:.0f} % of a period.\n\nSources: {ev.SOURCES}.")  # fmt: skip

    def _export(self) -> None:
        lists, rows = self.sky.lists, list(self.model.rows)
        path = exports.ask_path(self, "Save the predicted events", "Predicted sky events", ".csv", "Table") if lists and rows else None
        if path is None or lists is None:
            return
        fetched = lists.fetched

        def work() -> Path:
            write_csv(path, table_text(rows, fetched))
            return path

        run(self, work, self._saved, lambda exc: self.message.show_message("error", f"The table could not be saved. {exc}"))

    def _saved(self, path: Path) -> None:
        self.message.show_message("good", f"Saved {path.name}", ("Open file", lambda: exports.open_file(path)),
                                  ("Open folder", lambda: exports.open_file(path.parent)))  # fmt: skip


def column_widget(*items: Any) -> QWidget:
    w = QWidget()
    w.setLayout(column(*items, spacing=theme.S3))
    return w
