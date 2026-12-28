"""Radio, What's on: what is above the horizon, Jupiter's storms and meteor showers. Everything is calculated on this computer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QWidget

from ..radio import jupiter, meteors, sky
from . import kit, theme
from .planetary import clock, day, padded
from .rows import RowColumn, RowsModel
from .sky_events import when_text
from .up_chart import UpChart
from .widgets import Scroll, column, label, make_table

if TYPE_CHECKING:
    from .radio import RadioPage

Site = tuple[float, float]
STORM_DAYS = 30
CHANCE = {jupiter.GOOD: "Good", jupiter.FAIR: "Fair", jupiter.POOR: "Poor"}


@dataclass(slots=True)
class On:
    """Everything the view shows, for one place and moment."""

    made: float
    up: list[sky.Up]
    storms: list[jupiter.Storm]
    showers: list[meteors.Coming]
    now: dict[str, float]  # height of the radiant now, of the showers going on


def work_out(now: float, site: Site, wanted: Callable[[], bool] = lambda: True) -> On:
    up = sky.day(now, site)
    showers = meteors.coming(now, site, wanted=wanted)
    storms = jupiter.storms(now, STORM_DAYS, site, wanted)
    return On(now, up, storms, showers, {c.shower.code: meteors.height_now(c.shower, now, site) for c in showers if c.active(now)})


class WhatsOn(Scroll):
    def __init__(self, page: RadioPage):
        self.page = page
        self.on: On | None = None
        zone = lambda: page.system.key  # noqa: E731
        self.answer = label("", "strong", wrap=True)
        self.chart = UpChart()
        self.chart_note = label("Bars: above the horizon in the next 24 hours, by day or night. Orange on Jupiter: a radio storm is more likely then.", "dim", wrap=True)

        self.only = QCheckBox("Only while Jupiter is up at my place")
        self.only.setChecked(bool(kit.recall("radio.storms_up", True)))
        self.only.toggled.connect(self._only_changed)
        self.storm_table, self.storm_model = simple_table("Jupiter's radio storms", (
            RowColumn("When", lambda s: f"{day(s.begin, zone())}, {clock(s.begin, zone())} to {clock(s.end, zone())}", lambda s: s.begin, width=210),
            RowColumn("Chance here", lambda s: CHANCE[s.chance], lambda s: ("poor", "fair", "good").index(s.chance), width=110, tip=lambda s: s.why + "."),
            RowColumn("Why", lambda s: s.why, width=400),
            RowColumn("Kind", lambda s: s.kind.name, width=80,
                      tip=lambda _s: "Named after the side of Jupiter it comes from, and after its moon Io, which sets it off"),
        ), 210)  # fmt: skip
        self.storm_none = label("", "dim", wrap=True)
        self.storm_note = label("Listen between 18 and 24 MHz, at night if you can. These are times at which storms were heard more often in the past: many pass in silence.", "dim", wrap=True)

        self.shower_table, self.shower_model = simple_table("Meteor showers", (
            RowColumn("Shower", lambda c: c.shower.name, width=230, tip=self._about),
            RowColumn("Strongest", self._peak, lambda c: c.peak, width=170, tip=lambda c: "Good to about an hour or a few" if c.shower.sharp else "Broad: give or take a day"),
            RowColumn("Radiant then", self._then, lambda c: c.height, right=True, width=116, tip=lambda _c: "Height above your horizon of the point the meteors come from, at the peak itself"),
            RowColumn("At its highest", lambda c: f"{c.top:.0f}°, {clock(c.top_at, zone())}" if c.top > 0 else "Never rises", lambda c: c.top, right=True, width=130,
                      tip=lambda _c: "In the 24 hours around the peak"),
            RowColumn("High enough", self._window, lambda c: c.spans[0][0] if c.spans else None, width=190, tip=lambda _c: f"Above {meteors.LOW:.0f}° in the 24 hours around the peak"),
            RowColumn("Strength", self._strength, lambda c: c.shower.rate, width=190, tip=self._strength_tip),
            RowColumn("Going on", lambda c: "Now" if c.active(page.now()) else f"From {day(c.begin + 0.5, 'utc')}", lambda c: c.begin, width=130,
                      tip=lambda c: f"{day(c.begin + 0.5, 'utc')} to {day(c.end + 0.5, 'utc')}"),
        ), 330)  # fmt: skip
        self.shower_note = label("Radio hears meteors by day, through clouds and in moonlight. A receiver counts echoes of all meteors, also of those that belong to no shower.", "dim", wrap=True)

        inner = QWidget()
        inner.setLayout(column(
            padded(self.answer, label("Above the horizon", "heading"), self.chart, self.chart_note),
            padded(label(f"Jupiter's radio storms, next {STORM_DAYS} days", "heading"), self.storm_note, self.only, self.storm_none), self.storm_table,
            padded(label("Meteor showers", "heading"), self.shower_note), self.shower_table, None, spacing=0))  # fmt: skip
        super().__init__(inner)

    # ---- words -----------------------------------------------------------------------------------
    def _about(self, c: meteors.Coming) -> str:
        s = c.shower
        parts = ["Its meteors come out of the direction of the Sun, so only radio can follow it." if s.daytime else ""]
        if s.speed:
            parts.append(f"Its meteors enter the air at {s.speed:.0f} km/s.")
        if c.shower.code in (self.on.now if self.on else {}):
            h = self.on.now[c.shower.code]  # type: ignore[union-attr]
            parts.append(f"Radiant now {h:.0f}° above your horizon." if h > 0 else "Its radiant is below your horizon now.")
        return " ".join(x for x in parts if x)

    def _peak(self, c: meteors.Coming) -> str:
        zone = self.page.system.key
        if c.shower.sharp:
            return when_text(c.peak, zone)
        return f"About {when_text(c.peak, zone, True)}"

    def _then(self, c: meteors.Coming) -> str:
        if not c.shower.sharp:
            return "Broad peak"  # its hour is not known, so neither is the height then
        return f"{c.height:.0f}°" if c.height > 0 else "Not up"

    def _window(self, c: meteors.Coming) -> str:
        if not c.spans:
            return "Not at your place"
        if c.spans[0][0] <= c.peak - 0.499 and c.spans[-1][1] >= c.peak + 0.499 and len(c.spans) == 1:
            return "All day and night"
        zone = self.page.system.key
        spans = c.spans
        if len(spans) == 2 and spans[0][0] <= c.peak - 0.499 and spans[1][1] >= c.peak + 0.499:
            spans = [(spans[1][0], spans[0][1])]  # one stretch, cut by the ends of the 24 hours
        return ", ".join(f"{clock(a, zone)} to {clock(b, zone)}" for a, b in spans)

    @staticmethod
    def _strength(c: meteors.Coming) -> str:
        s = c.shower
        if s.varies:
            return "Mostly weak, can surprise"
        if s.rate is None:
            return "By radio only"
        word = "Strong" if s.rate >= 50 else "Medium" if s.rate >= 15 else "Weak"
        return f"{word}, by radio only" if s.daytime else word

    @staticmethod
    def _strength_tip(c: meteors.Coming) -> str:
        r = c.shower.rate
        return f"At best about {r} an hour for the eye, under a perfect sky with the radiant overhead. Counts by radio depend on the receiver." if r else "No rate for the eye is given."

    # ---- filling ---------------------------------------------------------------------------------
    def show_on(self, on: On | None) -> None:
        self.on = on
        self.fill()

    def _only_changed(self, on: bool) -> None:
        kit.remember("radio.storms_up", on)
        self.fill()

    def fill(self) -> None:
        on, zone = self.on, self.page.system.key
        if on is None:
            return
        now = self.page.now()
        self.chart.show_day(on.up, on.storms, now, zone)
        storms = [s for s in on.storms if s.end > now and (s.visible or not self.only.isChecked())]
        if storms != self.storm_model.rows:
            self.storm_model.set_rows(storms)
        self.storm_table.setVisible(bool(storms))
        self.storm_none.setVisible(not storms)
        self.storm_none.setText(f"Jupiter is not up at your place during any likely time in the next {STORM_DAYS} days.")
        self.shower_model.set_rows(on.showers)
        self.answer.setText(self._answer(on, now))

    def _answer(self, on: On, now: float) -> str:
        zone, out = self.page.system.key, []
        up = [u.source.name for u in on.up if any(a <= now <= b for a, b in u.spans)]
        out.append(f"Up now: {', '.join(up)}." if up else "None of these sources is up right now.")
        good = next((s for s in on.storms if s.end > now and s.chance == jupiter.GOOD), None) or next((s for s in on.storms if s.end > now and s.chance == jupiter.FAIR), None)
        if good:
            out.append(f"Next {CHANCE[good.chance].lower()} chance for Jupiter: {when_text(good.begin, zone)}.")
        going = [c for c in on.showers if c.active(now) and c.reaches and (c.shower.rate or 0) >= 15]
        ahead = [c for c in on.showers if c.peak > now and c.reaches and (c.shower.rate or 0) >= 15]
        if going:
            out.append(f"Going on: {', '.join(c.shower.name for c in going)}.")
        if ahead:
            out.append(f"Next strong or medium shower: {ahead[0].shower.name}, {when_text(ahead[0].peak, zone, True)}.")
        return " ".join(out)


def simple_table(name: str, columns: tuple[RowColumn, ...], least: int) -> tuple[Any, RowsModel]:
    model = RowsModel(columns)
    t = make_table(model)
    t.setSelectionMode(t.SelectionMode.SingleSelection)
    t.setAccessibleName(name)
    t.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
    for i, c in enumerate(columns):
        t.setColumnWidth(i, c.width)
    t.setMinimumHeight(least)
    t.setMaximumHeight(least + 6 * theme.ROW_H)
    return t, model
