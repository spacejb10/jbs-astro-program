"""One name for every candidate and every kind of finding, the same on all pages.

Uses only what is stored with the candidate: no network, no database, nothing slow.
"""

from __future__ import annotations

import re

from ..core.models import Candidate, Category
from ..reporting import identity as idn
from . import format as fmt

# What may stand behind a star's name: the class that catalogues/identity.py worked out, in plain words and never
# stronger. "unidentified" is missing on purpose, because there the rules say that the star is not known.
_CLASS_WORDS: dict[str, str] = {
    "known_variable": "known variable star",
    "possible_match": "possible match",
    "potential_variable": "possible variable star",
    "known_transit": "known planet host",
    "known_host": "known planet host",
    "potential_transit": "possible transit",
    "incomplete": "catalogue check incomplete",
}
_SHORT: dict[str, str] = {
    Category.VARIABLE_STAR: "Variable star",
    Category.TRANSIT: "Transit",
    Category.COSMIC_RAY: "Cosmic ray",
    Category.SATELLITE: "Satellite",
    Category.MOVING_OBJECT: "Moving object",
    Category.TRANSIENT: "Transient source",
    Category.SENSOR_DEFECT: "Sensor defect",
    Category.IMAGE_QUALITY: "Image quality",
    Category.ANOMALY: "Unexplained",
}
_FILE = re.compile(r" in (\S.*\.(?:fits?|fts)(?:\.\w+)?)(?= and \d+ more$|$)", re.I)
_PLACE = re.compile(r" at \(\d+, \d+\)$")


def display_title(candidate: Candidate) -> str:
    """ "NSV 2175 (possible match)" when the stored catalogue identity names the star, otherwise the stored title.

    The name is the stored ``extra["identity"]["star"]``, which the identity rules only fill from entries without a
    doubt. A star known by its Gaia number alone keeps the stored title: 19 digits help nobody to recognise it.
    """
    i = idn.identity(candidate) or {}
    star, words = str(i.get("star") or "").strip(), _CLASS_WORDS.get(str(i.get("class")))
    if not star or not words or star.startswith("Gaia DR"):
        return candidate.title
    return f"{star} ({words})"


def list_title(candidate: Candidate) -> str:
    """For narrow lists. Pixel positions would push out the part that tells such findings apart: the number of pixels."""
    title = display_title(candidate)
    return _PLACE.sub("", title) if candidate.category in (Category.COSMIC_RAY, Category.SENSOR_DEFECT) else title


def kind_name(category: str, short: bool = False) -> str:
    """ "Possible variable star". ``short`` gives "Variable star", only for places where a heading or the neighbouring
    text already says that the findings are possible ones and not verified."""
    return _SHORT.get(category, fmt.category(category)) if short else fmt.category(category)


def split_file(title: str) -> tuple[str, str]:
    """A title without the file name some modules store at its end, and that file name ("" when there is none)."""
    m = _FILE.search(title)
    return (title[: m.start()] + title[m.end() :], m[1]) if m else (title, "")


# As the modules call themselves. Asking them would load the numerical libraries, see engine_info.py; a test compares.
_MODULES: dict[str, str] = {
    "forensics": "Image forensics",
    "cosmic_ray": "Cosmic rays",
    "satellite": "Satellite trails",
    "variable_star": "Variable stars",
    "transit": "Exoplanet transits",
    "moving_object": "Moving objects",
    "transient": "Transient events",
    "discovery": "Discovery mode",
    "combined": "Combined analysis",
}


def module_name(engine: str | None) -> str:
    return _MODULES.get(engine or "", (engine or "").replace("_", " ").capitalize())
