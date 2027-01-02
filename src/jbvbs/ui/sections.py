"""The tiles of the home screen: the big areas of the application, built or only planned.

To turn a placeholder into a real section: write its page, add the page to ``registry.PAGES``, and give the section
below that page's key as ``page``. Nothing else has to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import registry

SHOW_PLACEHOLDERS = True  # the one switch: False hides every section that is not built yet, for the public release


@dataclass(frozen=True, slots=True)
class Link:
    """Something inside a section that its tile opens directly."""

    text: str
    page: str
    args: dict[str, Any] = field(default_factory=dict)  # for Page.activate
    dataset: int | None = None  # chosen first, when the link is to one dataset


@dataclass(frozen=True, slots=True)
class Section:
    title: str
    about: str  # one short line: what it does, or would do
    icon: str  # a name in icons.py
    page: str = ""  # key of the page it opens, see registry.py; empty: a placeholder
    inside: tuple[Link, ...] = ()  # at most four
    args: dict[str, Any] = field(default_factory=dict)  # for Page.activate of that page

    @property
    def ready(self) -> bool:
        return registry.has(self.page)


def _views(page: str, *views: tuple[str, str]) -> tuple[Link, ...]:
    return tuple(Link(text, page, {"view": view}) for text, view in views)


SECTIONS: tuple[Section, ...] = (
    Section("Variables & Transits", "Search your exposures for changing stars, planets and more", "lightcurves", "variables",
            (Link("Import exposures", "datasets", {"import_now": True}), Link("Run an analysis", "analysis", {"view": "modules"}), Link("See what was found", "candidates"), Link("Light curves", "lightcurves"))),
    Section("Tonight", "What is worth shooting tonight, best first", "telescope", "tonight",
            (Link("Galaxies, nebulae and clusters", "tonight", {"group": "deep"}), Link("Planets", "tonight", {"group": "planet"}), Link("Stars that change", "tonight", {"group": "change"}))),
    Section("Sky events", "See when known stars and planets will change", "events", "events",
            (Link("Planet transits", "events", {"kind": "transit"}), Link("Eclipsing stars", "events", {"kind": "eclipse"}),
             Link("Meteor showers", "radio", {"view": "on"}), Link("Solar and lunar eclipses", "solar", {"view": "eclipses"}))),
    Section("Deep Sky", "See what is in your images, and pick your next target", "galaxy", "deepsky",
            (Link("Open a stacked picture", "deepsky", {"view": "image"}), Link("Pick a target", "deepsky", {"view": "targets"}), Link("My Messier collection", "deepsky", {"view": "messier"}), Link("Nights without moonlight", "lunar", {"view": "dark"}))),
    Section("Planetary", "Moon transits, the Red Spot and what's up tonight", "planet", "planetary",
            _views("planetary", ("What's up", "planets"), ("Jupiter and its moons", "jupiter"), ("Saturn's rings", "saturn"), ("Best time of each planet", "coming"))),
    Section("Solar", "The Sun today, sunspots, flares, eclipses and ISS transits", "sun", "solar",
            _views("solar", ("The Sun now", "now"), ("Sunspots in my photo", "mine"), ("Flares and aurora", "activity"), ("Eclipses", "eclipses"))),
    Section("Lunar", "Best craters tonight, eclipses and dark hours", "moon", "lunar",
            _views("lunar", ("The Moon tonight", "tonight"), ("Map of the Moon", "moon"), ("Eclipses and more", "coming"), ("Dark hours", "dark"))),
    Section("Radio", "Explore public data or load your own", "radio", "radio",
            _views("radio", ("Meteor showers", "on"), ("Hydrogen map", "gas"), ("My recordings", "mine"), ("Beginner's guide", "guide"))),
)  # fmt: skip


# the boxes of Variables & Transits, in the order of the work
STEPS: tuple[Section, ...] = (
    Section("Import exposures", "Open a folder of exposures. Your files are never changed", "datasets", "datasets",
            (Link("All my exposures", "datasets"), Link("Exclude bad ones", "blink"), Link("Look at one exposure", "viewer"), Link("Timeline", "timeline")), {"import_now": True}),
    Section("Run an analysis", "Search them with one module, or several at once", "analysis", "analysis",
            (Link("Variable stars", "analysis", {"engine": "variable_star"}), Link("Planets of other stars", "analysis", {"engine": "transit"}),
             Link("Asteroids and comets", "analysis", {"engine": "moving_object"}), Link("Flashes and new sources", "analysis", {"engine": "transient"})), {"view": "modules"}),
    Section("See what was found", "Look at each finding and decide what it is", "candidates", "candidates",
            (Link("Summary of the dataset", "dashboard"), Link("Light curves", "lightcurves"), Link("Save a report", "reports"))),
    Section("Previous analyses", "Open earlier data and what was found in it", "clock", "earlier"),  # its links are the latest ones
)  # fmt: skip


def shown() -> list[Section]:
    return [s for s in SECTIONS if s.ready or SHOW_PLACEHOLDERS]
