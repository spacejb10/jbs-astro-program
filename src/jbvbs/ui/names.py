"""One name for every candidate and every kind of finding, the same on all pages.

Uses only what is stored with the candidate: no network, no database, nothing slow.
"""

from __future__ import annotations

import re

from ..core.models import Candidate, Category, Provenance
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
_FILE = re.compile(r" in (\S.*\.(?:fits?|fts|xisf)(?:\.\w+)?)(?= and \d+ more$|$)", re.I)
_PLACE = re.compile(r" at \(\d+, \d+\)$")


def satellite_name(candidate: Candidate) -> str:
    """The only known satellite that fits a trail, when an accident is unlikely. Otherwise nothing."""
    found = candidate.extra.get("satellites") if candidate.category == Category.SATELLITE else None
    fits = found.get("fits") if isinstance(found, dict) and found.get("sure") else None
    return str(fits[0].get("name") or "") if fits else ""


def asteroid_name(candidate: Candidate) -> str:
    """The known asteroid or comet that the catalogue check found at the place of a moving object, if it was the only one."""
    if candidate.category != Category.MOVING_OBJECT:
        return ""
    lead = "Separation from "
    found = {m.name.removeprefix(lead) for m in candidate.measurements if m.name.startswith(lead) and m.note.startswith("SkyBoT")}
    return found.pop() if len(found) == 1 else ""


def _long(km: float) -> str:
    if km < 1:
        return f"{float(f'{km * 1000:.2g}'):.0f} m"
    return f"{km:.1f} km" if km < 10 else f"{km:,.0f} km"


def _far(au: float) -> str:
    """Million km."""
    return f"{au * 149.598:,.0f}" if au * 149.598 >= 10 else f"{au * 149.598:.1f}"


def about_asteroid(candidate: Candidate) -> str:
    """How large the matching asteroid is and how far away it was, in a sentence. Empty if nothing is known."""
    name = asteroid_name(candidate)
    if not name:
        return ""
    value = {m.name: m.value for m in candidate.measurements if isinstance(m.value, (int, float))}

    parts, note = [], ""
    size, low, high = (value.get(f"{w} of {name}") for w in ("Diameter", "Smallest likely diameter", "Largest likely diameter"))
    if size is not None:
        parts.append(f"it is about {_long(size)} across")
    elif low is not None and high is not None:
        parts.append(f"it is roughly {_long(low)} to {_long(high)} across")
        note = " Its size has not been measured; this is an estimate from its brightness."
    if (au := value.get(f"Distance of {name} from the Earth")) is not None:
        parts.append(f"{'it ' if not parts else ''}was {_far(au)} million km from the Earth when you photographed it ({au:.2g} times as far as the Sun)")
    return f"If this is {name}, {' and '.join(parts)}.{note}" if parts else ""


def asteroid_facts(candidate: Candidate) -> list[tuple[str, str]]:
    """(what, value) for the box about the matching asteroid. Empty without a match, or if it was looked up before this was kept."""
    name = asteroid_name(candidate)
    value = {m.name: m.value for m in candidate.measurements if m.provenance == Provenance.CATALOGUE} if name else {}
    if f"Type of {name}" not in value:
        return []

    def number(title: str) -> float | None:
        v = value.get(title)
        return float(v) if isinstance(v, (int, float)) else None

    rows = [("Type", str(value[f"Type of {name}"]))]
    if (mag := number(f"Predicted magnitude of {name}")) is not None:
        rows.append(("Magnitude that night", f"{mag:.1f} (calculated)"))
    size, low, high = (number(f"{w} of {name}") for w in ("Diameter", "Smallest likely diameter", "Largest likely diameter"))
    if size is not None:
        rows.append(("Size", f"{_long(size)} across (measured)"))
    elif low is not None and high is not None:
        rows.append(("Size", f"{_long(low)} to {_long(high)} across (estimated from its brightness)"))
    else:
        rows.append(("Size", "not known"))
    for of in ("Earth", "Sun"):
        if (au := number(f"Distance of {name} from the {of}")) is not None:
            rows.append((f"Distance from the {of}", f"{_far(au)} million km"))
    if (year := number(f"Time {name} takes to go round the Sun")) is not None:
        rows.append(("Once round the Sun", f"{year / 365.25:,.1f} years"))
    day = number(f"Time {name} takes to turn once")
    rows.append(("Length of its day", "not known" if day is None else f"{day:.3g} hours" if day < 100 else f"{day:,.0f} hours"))
    rows.append(("Discovered", str(value.get(f"Discovery of {name}", "not known"))))
    for title, entry in (("Comes near the Earth's path", f"{name} is a near-Earth object"), ("Listed as potentially hazardous", f"{name} is listed as potentially hazardous")):
        if entry in value:
            rows.append((title, str(value[entry])))
    return rows


def display_title(candidate: Candidate) -> str:
    """ "NSV 2175 (possible match)" when the stored catalogue identity names the star, otherwise the stored title.

    The name is the stored ``extra["identity"]["star"]``, which the identity rules only fill from entries without a
    doubt. A star known by its Gaia number alone keeps the stored title: 19 digits help nobody to recognise it.
    """
    if known := satellite_name(candidate) or asteroid_name(candidate):
        return f"{known} (possible match)"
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


# What each kind of finding might be, to follow "This might be".
_MIGHT_BE: dict[str, str] = {
    Category.VARIABLE_STAR: "a star that changes its brightness",
    Category.TRANSIT: "a planet passing in front of its star",
    Category.COSMIC_RAY: "a particle, such as a cosmic ray, that hit the camera",
    Category.SATELLITE: "the trail of a satellite, an aircraft or a meteor",
    Category.MOVING_OBJECT: "an asteroid or another object moving between the stars",
    Category.TRANSIENT: "something that shone only for a while",
    Category.SENSOR_DEFECT: "a fault of the camera sensor",
    Category.IMAGE_QUALITY: "a problem with the picture itself",
    Category.ANOMALY: "something unusual that the program cannot explain",
}
_HOW_SURE = {
    "high": "The evidence is strong, but that is no proof.",
    "medium": "The evidence is moderate, so look at the other causes too.",
    "low": "The evidence is weak, so it may well be something else.",
}


def opening(candidate: Candidate) -> str:
    """The first thing to read about a finding: what it might be, and how sure we are. No numbers."""
    if candidate.extra.get("uncertain"):
        return "This might be a trail, but it is too uncertain to be listed as a finding."
    what = _MIGHT_BE.get(candidate.category, "something unusual")
    return f"This might be {what}. {_HOW_SURE.get(candidate.quality, _HOW_SURE['low'])}"


def split_file(title: str) -> tuple[str, str]:
    """A title without the file name some modules store at its end, and that file name ("" when there is none)."""
    m = _FILE.search(title)
    return (title[: m.start()] + title[m.end() :], m[1]) if m else (title, "")


# As the modules call themselves. Asking them would load the numerical libraries, see engine_info.py; a test compares.
_MODULES: dict[str, str] = {
    "forensics": "Camera and sharpness",
    "cosmic_ray": "Cosmic rays",
    "satellite": "Satellite trails",
    "variable_star": "Variable stars",
    "transit": "Planets of other stars",
    "moving_object": "Asteroids and comets",
    "transient": "Flashes and new sources",
    "discovery": "Anything unusual",
    "combined": "Combined analysis",
}


def module_name(engine: str | None) -> str:
    return _MODULES.get(engine or "", (engine or "").replace("_", " ").capitalize())
