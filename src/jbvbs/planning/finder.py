"""Pick a deep-sky object by what the user wants: how high it gets, its type, the filter, and whether it fits the camera."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..lunar import dark, moon
from ..planetary import tonight as planets
from ..planetary import views
from . import tonight as tn
from .framing import Rig, panels, words

BROAD, DUAL, NARROW = "broad", "dual", "narrow"
SINGLE, MOSAIC = "single", "mosaic"
# Moonlight that such a filter lets through, about, compared with none. A rule of thumb for sorting.
THROUGH = {"": 1.0, BROAD: 1.0, DUAL: 0.35, NARROW: 0.3}

EMISSION, REFLECTION = "Emission nebula", "Reflection nebula"
KINDS = ("Galaxy", EMISSION, "Planetary nebula", "Supernova remnant", REFLECTION, "Dark nebula", "Open cluster", "Globular cluster")
# OpenNGC calls many nebulae just that. These shine by the light of their stars or are dust; the others glow in hydrogen.
DUSTY = {
    "IC 341", "IC 348", "IC 353", "IC 354", "IC 360", "IC 447", "IC 448", "IC 4601", "IC 4603", "IC 4604", "IC 4605", "NGC 1333", "NGC 1432",
    "NGC 1435", "NGC 1977", "NGC 6729", "NGC 7023",
}  # fmt: skip
GLOWING = {"IC 2177"}  # listed as a reflection nebula
BEFORE_GLOW = {"B 33"}  # dark, but in front of a glowing nebula


def kind_of(t: tn.Target) -> str:
    if t.name in GLOWING:
        return EMISSION
    if t.name in DUSTY:
        return REFLECTION
    return {"Nebula": EMISSION, "Cluster and nebula": EMISSION, "Galaxies": "Galaxy"}.get(t.kind, t.kind)


def glows(t: tn.Target) -> bool:
    """Whether most of its light is in the few colours that narrowband and dual-band filters let through."""
    return kind_of(t) in (EMISSION, "Planetary nebula", "Supernova remnant") or t.name in BEFORE_GLOW


def light_text(t: tn.Target) -> str:
    return "Dual band or narrowband" if glows(t) else "Broadband"


@dataclass(frozen=True, slots=True)
class Wanted:
    height: float = 30.0  # degrees it must reach and keep
    hours: float = 1.0  # for this long, in the dark
    kinds: frozenset[str] = frozenset()  # none: all
    filter: str = ""  # BROAD, DUAL or NARROW
    fit: str = ""  # SINGLE or MOSAIC
    text: str = ""


@dataclass(slots=True)
class Found:
    target: tn.Target
    kind: str
    pick: tn.Pick  # times, height, moon and points
    fit: str  # in words

    @property
    def title(self) -> str:
        return self.target.title


@dataclass(slots=True)
class Night:
    begin: float | None
    end: float | None
    twilight: bool
    lit: float
    found: list[Found]
    hidden: int = 0  # that meet everything but the height


def _named(t: tn.Target, text: str) -> bool:
    plain = text.casefold().replace(" ", "")
    return any(plain in n.casefold().replace(" ", "") for n in (t.name, t.other, t.common, kind_of(t)))


def suits(t: tn.Target, w: Wanted, rig: Rig | None) -> bool:
    if w.kinds and kind_of(t) not in w.kinds:
        return False
    if w.filter in (DUAL, NARROW) and not glows(t):
        return False
    if w.text.strip() and not _named(t, w.text):
        return False
    if w.fit and rig is not None:
        if t.size is None:
            return False
        a, b = panels(t.size, t.width or t.size, rig)
        return a * b == 1 and t.size >= 0.1 * rig.field.long if w.fit == SINGLE else a * b > 1
    return True


def search(now: float, site: tn.Site, w: Wanted, rig: Rig | None, wanted: Callable[[], bool] = lambda: True, among: Sequence[tn.Target] | None = None) -> Night:
    """For the night that is going on at ``now`` (JD, UTC), or the next one. Best first. ``among``: these instead of all targets."""
    now = planets.worth_planning(now, site, tn.LEAST_HOURS)
    night = planets.night_of(now, site)
    begin = end = None
    twilight = False
    for level in (dark.DARK, tn.TWILIGHT):
        run = tn._longest((night.sun < level) & (night.jd >= now))
        if run is not None and night.jd[run[1]] > night.jd[run[0]]:
            twilight, begin, end = level == tn.TWILIGHT, float(night.jd[run[0]]), float(night.jd[run[1]])
            break
    lit = float(moon.stand(np.array([float(night.jd[int(np.argmin(night.sun))])])).lit[0])
    if begin is None or end is None or not wanted():
        return Night(begin, end, twilight, lit, [])
    t = np.linspace(begin, end, max(int((end - begin) * 288) + 1, 8))
    moon_at = views.direction("moon", t)
    moon_up = planets.height_of(moon_at, t, site) > dark.MOON_GONE
    pool = [g for g in (tn.targets() if among is None else among) if suits(g, w, rig)]
    judged = tn.judge(pool, t, site, rig.field if rig else None, moon_up, moon_at, lit, w.height, w.hours, THROUGH[w.filter])
    found = [Found(g, kind_of(g), p, words(g.size, g.width, rig) if rig else "") for g, p in judged]
    found.sort(key=lambda f: -f.pick.points)
    return Night(begin, end, twilight, lit, found, len(pool) - len(found))
