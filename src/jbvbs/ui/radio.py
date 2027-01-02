"""Radio page: what can be received when, public recordings, and the user's own data."""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QSizePolicy, QStackedWidget, QWidget

from ..radio.examples import EXAMPLES
from . import kit, theme
from .choices import Choice, ChoiceMenu
from .context import AppContext
from .fit_row import FitRow
from .page import Page
from .planetary import PlaceForm, site_of
from .radio_guide import Guide
from .radio_mine import MyData
from .radio_on import On, WhatsOn, work_out
from .radio_public import Hydrogen, PublicView, Pulsars, SolarBursts
from .registry import PageEntry
from .sky_events import LOCAL, UTC_TIME
from .sky_lists import now_jd
from .widgets import Scroll, column, hline, inform, label, row

ON, SUN, GAS, PULSARS, MINE, GUIDE = "on", "sun", "gas", "pulsars", "mine", "guide"
CHIPS = [(ON, "What's on"), (SUN, "Solar bursts"), (GAS, "Hydrogen map"), (PULSARS, "Pulsars"), (MINE, "My data"), (GUIDE, "Beginner's guide")]
OLD_AFTER = 1200  # seconds: then what depends on the time is worked out again
Site = tuple[float, float]


class RadioPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.site: Site | None = None
        self._made = 0.0
        self.system = Choice("Times", [(LOCAL, "Local time"), (UTC_TIME, "UTC")], "planets.system")
        self.more = kit.more_button()
        self.more.menu().addMenu(ChoiceMenu(self.system, self.more))
        kit.fill_menu(self.more.menu(), [None, ("My place", self.edit_place), ("About these numbers", self._about), ("Credits", self._credits)])
        self.top = FitRow(None, self.more, steps=(lambda: None,))
        self.tool_row.addWidget(self.top, 1)

        self.message = kit.Banner()
        self.chips = kit.ChipRow("Part of this page")
        self.chips.set_chips([(k, t, None) for k, t in CHIPS], kit.recall("radio.page", ON))
        self.chips.chosen.connect(self.show_view)
        head = QWidget()
        head.setLayout(column(self.chips, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.whats_on = WhatsOn(self)
        self.bursts, self.hydrogen, self.pulsars = SolarBursts(self), Hydrogen(self), Pulsars(self)
        self.mine, self.guide = MyData(self), Guide(self)
        self.views: dict[str, QWidget] = {ON: self.whats_on, SUN: self.bursts, GAS: self.hydrogen, PULSARS: self.pulsars, MINE: self.mine, GUIDE: self.guide}
        for w in self.views.values():
            self.stack.addWidget(w)
        self.place = PlaceForm(ctx, "What is above the horizon depends on where you are.")
        self.place_page = Scroll(self.place)
        self.stack.addWidget(self.place_page)
        self.status = label(role="faint")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        foot = QWidget()
        foot.setLayout(row(self.status, margins=(theme.S4, 6, theme.S4, 6)))
        for w in (self.message, head, hline(), self.stack, hline(), foot):
            self.body.addWidget(w)
        self.body.setStretch(3, 1)

        self.system.changed.connect(self._fill)
        ctx.settings_changed.connect(self._settings_changed)
        self._clock = QTimer(self, interval=60_000)
        self._clock.timeout.connect(self._minute)
        self._clock.start()
        self.show_view(self.chips.key)

    def now(self) -> float:
        return now_jd()

    # ---- working it out --------------------------------------------------------------------------
    def refresh(self) -> None:
        self.show_content()
        self._open()
        if time.monotonic() - self._made > OLD_AFTER or not self._made:
            self._work()

    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self._made = 0.0  # its files may name another site
        self.refresh()

    def _settings_changed(self) -> None:
        self._made = 0.0
        if self.isVisible():
            self._work()
            self._open()

    def _minute(self) -> None:
        if self.isVisible() and time.monotonic() - self._made > OLD_AFTER:
            self._work()

    def _work(self) -> None:
        self._made = time.monotonic()
        find, now = site_of(self.ctx), self.now()

        def work(wanted: Any) -> tuple[Site | None, On | None]:
            site = find()
            return site, work_out(now, site, wanted) if site else None

        self.latest.run(work, self._have, self._failed)

    def _failed(self, exc: Exception) -> None:
        self.message.show_message("error", f"This could not be worked out. {exc}", ("Try again", self._work))

    def _have(self, found: tuple[Site | None, On | None]) -> None:
        self.site = found[0]
        self.whats_on.show_on(found[1])
        self.show_view(self.chips.key)

    # ---- which view ------------------------------------------------------------------------------
    def activate(self, view: str | None = None, **_: Any) -> None:
        """``view`` is a key of CHIPS."""
        self.chips.go_to(view)

    def show_view(self, key: str) -> None:
        kit.remember("radio.page", key)
        needs = key == ON and self.site is None and self._made > 0
        before = self.stack.currentWidget()
        self.stack.setCurrentWidget(self.place_page if needs else self.views[key])
        if isinstance(before, PublicView) and before is not self.stack.currentWidget():
            before.closed()
        self._fill()
        self._open()

    def go(self, key: str) -> None:
        """Opens a part of the page from another one."""
        self.chips.go_to(key)

    def open_bursts(self, jd: float) -> None:
        self.bursts.show_moment(jd)
        self.go(SUN)

    def try_example(self) -> None:
        self.go(MINE)
        self.mine.try_example()

    def _open(self) -> None:
        """Only a view that the user looks at asks for anything."""
        view = self.stack.currentWidget()
        if self.isVisible() and isinstance(view, PublicView):
            view.opened()

    def _fill(self) -> None:
        self.views[self.chips.key].fill()  # type: ignore[attr-defined]
        self.say_foot()

    def say_foot(self) -> None:
        view = self.views[self.chips.key]
        zone = "UTC" if self.system.key == UTC_TIME else "local time of this computer"
        self.status.setText(view.foot() if isinstance(view, PublicView) else "What you receive depends on your surroundings." if view is self.guide else f"Calculated on this computer, not measured. Times in {zone}.")

    # ---- other actions ---------------------------------------------------------------------------
    def edit_place(self) -> None:
        self.ctx.navigate("settings", view="analysis")

    def _about(self) -> None:
        inform(self, "About these numbers",
               "Your place is never sent. Everything under What's on is calculated on this computer, without the internet. The other parts fetch only what you open, and keep it on this computer.\n\n"
               "Meteor showers: the peak is where the Earth meets the thickest part of a stream. The hours agree with the calendar of the International Meteor Organization within about "
               "an hour, except for broad showers. How many meteors come differs from year to year.\n\n"
               "Jupiter: the times agree with the lists of Radio JOVE within a few minutes. They are odds, not a promise: many likely times pass in silence. "
               "Good means that Jupiter is at least 25° high at night.\n\n"
               "Heights ignore hills, houses and the bending of radio waves.\n\n"
               "Hydrogen: speeds come from the shift of the 1420.4058 MHz line, relative to the average motion of the stars near the Sun. The amount assumes that no gas hides behind other gas, "
               "so near the plane of the Milky Way there is more.\n\n"
               "Pulsars: the sound is generated from the catalogue, not a recording. It has the real rate of the pulses, and their real shape where one was measured.")  # fmt: skip

    def _credits(self) -> None:
        inform(self, "Credits",
               "Meteor showers: the working lists of the International Meteor Organization's 2027 Meteor Shower Calendar, edited by J. Rendtel. https://www.imo.net\n\n"
               "Jupiter's storms: limits read off the predictions of Radio JOVE, made with Radio-Jupiter Pro by Radio-Sky Publishing. https://radiojove.net\n\n"
               "Solar bursts: e-CALLISTO network, Institute for Data Science FHNW Brugg/Windisch, Switzerland. Lists by C. Monstein and, since 2025, the University of Alcalá. https://e-callisto.org\n\n"
               "Hydrogen: HI4PI survey (HI4PI Collaboration 2016, A&A 594, A116), as prepared by CDS, Strasbourg, © CNRS/Unistra, licence ODbL 1.0. https://alasky.cds.unistra.fr\n\n"
               "Pulsars: ATNF Pulsar Catalogue (Manchester, Hobbs, Teoh & Hobbs 2005, AJ 129, 1993), https://www.atnf.csiro.au/research/pulsar/psrcat. "
               "Pulse shapes: EPN Database of Pulsar Profiles, Jodrell Bank, https://psrweb.jb.man.ac.uk/epndb, and the authors named beside each.\n\n"
               "Examples: " + " ".join(f"{e.title}: {e.credit}" for e in EXAMPLES) + "\n\n"
               "None of these organisations has checked or endorsed this application.")  # fmt: skip
