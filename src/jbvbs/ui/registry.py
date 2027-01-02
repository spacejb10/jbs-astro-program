"""The pages of the application, in navigation order. Classes are imported when first opened.

Only list pages that exist. Controls that lead to a page ask ``ctx.has_page(key)`` first, so adding an
entry here is also what makes the links to that page appear. Keys other pages already link to:

    candidates    activate(candidate_id=int)
    blink         activate(exposure_ids=list[int]) shows only those, activate(exposure_id=int) starts there
    lightcurves   activate(candidate_id=int), activate(lightcurve_id=int) or activate(group_key=str, star_id=int)
    timeline      activate()
    reports       activate(run_id=int | None, candidate_ids=list[int] | None)
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .page import Page


@dataclass(frozen=True, slots=True)
class PageEntry:
    key: str
    title: str
    section: str  # navigation heading, may be empty; entries with the same section must be adjacent
    icon: str  # a name in icons.py
    target: str  # "module:Class" inside jbvbs.ui
    uses_dataset: bool = True  # whether the dataset chooser belongs beside its title
    about: str = ""  # one line below the title: what the page is for
    in_menu: bool = True  # False: opened from Home, which stays marked in the navigation


BOTTOM = "Application"  # this section sits at the foot of the navigation

HOME = "home"  # opens when the application starts

IMAGES, CHANGES, SKY = "Your images", "Find what changed", "Sky and planning"  # named after what you want to do

PAGES: tuple[PageEntry, ...] = (
    PageEntry(HOME, "Home", "", "home", "home:HomePage", False, "Everything the application can do. Press Ctrl+K anywhere to search it."),
    PageEntry("variables", "Variables & Transits", "", "lightcurves", "variables:VariablesPage", about="Import your exposures, search them, and see what was found.", in_menu=False),
    PageEntry("earlier", "Previous analyses", "", "clock", "variables:EarlierPage", False, "Everything you have analysed, the latest first. Click one to see what was found.", in_menu=False),
    PageEntry("dashboard", "Dashboard", IMAGES, "dashboard", "dashboard:DashboardPage", about="What was found in your exposures, how good the night was, and what to do next."),
    PageEntry("datasets", "Datasets", IMAGES, "datasets", "datasets:DatasetsPage", about="Start here: import your exposures, look through them, and leave out bad ones."),
    PageEntry("viewer", "Image viewer", IMAGES, "viewer", "viewer:ViewerPage", about="Look at one exposure at full size, with marks on what was found."),
    PageEntry("blink", "Blink", IMAGES, "blink", "blink:BlinkPage", about="Flick through your exposures and leave out bad ones. Your files are never moved or changed."),
    PageEntry("timeline", "Timeline", IMAGES, "timeline", "timeline:TimelinePage", about="When each exposure was taken, and in which ones something was found."),
    PageEntry("deepsky", "Deep Sky", IMAGES, "galaxy", "deep_sky:DeepSkyPage", False, "Open a stacked picture to see what is in it and how far away, or pick your next target."),
    PageEntry("analysis", "Analysis", CHANGES, "analysis", "analysis:AnalysisPage", about="Search your exposures for asteroids, changing stars, planets and more."),
    PageEntry("candidates", "Candidates", CHANGES, "candidates", "candidates:CandidatesPage", about="Everything an analysis found. Look at the evidence and decide what each one is."),
    PageEntry("lightcurves", "Light curves", CHANGES, "lightcurves", "lightcurves:LightCurvesPage", about="How bright a star was over time."),
    PageEntry("reports", "Reports", CHANGES, "reports", "reports:ReportsPage", about="Save what was found as a web page, a PDF or tables."),
    PageEntry("tonight", "Tonight", SKY, "telescope", "tonight:TonightPage", False, "What is worth pointing your telescope at tonight, best first, and why."),
    PageEntry("events", "Sky events", SKY, "events", "sky_events:SkyEventsPage", False, "When known stars will change in brightness, and when planets will cross their stars."),
    PageEntry("planetary", "Planetary", SKY, "planet", "planetary:PlanetaryPage", False, "Which planets are worth a look, and how each one looks at any time."),
    PageEntry("lunar", "Lunar", SKY, "moon", "lunar:LunarPage", False, "The Moon tonight, a map with real shadows, eclipses, and nights without moonlight."),
    PageEntry("solar", "Solar", SKY, "sun", "solar:SolarPage", False, "The Sun now, sunspots, flares, aurora chance, eclipses, and the space station crossing it."),
    PageEntry("radio", "Radio", SKY, "radio", "radio:RadioPage", False, "The sky in radio: public recordings, or your own. You need no equipment to begin."),
    PageEntry("settings", "Settings", BOTTOM, "settings", "settings_page:SettingsPage", False, "Colours, your place, what may be looked up online, and where your data is kept."),
)

# fixed, so that a new order of the menu does not change what the hands have learnt
KEYS = {
    HOME: "Alt+Home", "variables": "Ctrl+H", "earlier": "Ctrl+J", "dashboard": "Ctrl+1", "datasets": "Ctrl+2", "viewer": "Ctrl+3", "timeline": "Ctrl+4", "analysis": "Ctrl+5", "candidates": "Ctrl+6", "lightcurves": "Ctrl+7",
    "reports": "Ctrl+8", "events": "Ctrl+9", "settings": "Ctrl+0", "deepsky": "Ctrl+G", "planetary": "Ctrl+P", "solar": "Ctrl+U", "lunar": "Ctrl+L", "radio": "Ctrl+R", "blink": "Ctrl+B", "tonight": "Ctrl+T",
}  # fmt: skip


def entry(key: str) -> PageEntry | None:
    return next((p for p in PAGES if p.key == key), None)


def has(key: str) -> bool:
    return entry(key) is not None


def uses_dataset(key: str) -> bool:
    e = entry(key)
    return e is None or e.uses_dataset


def load(e: PageEntry) -> type[Page]:
    module, _, name = e.target.partition(":")
    return getattr(import_module(f"{__package__}.{module}"), name)
