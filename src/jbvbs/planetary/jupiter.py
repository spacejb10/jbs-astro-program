"""What Jupiter's four big moons do in front of and behind it, and when the Great Red Spot faces us."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import theory as th
from . import views
from .redspot import Spot

TRANSIT, SHADOW, ECLIPSE, OCCULTATION, RED_SPOT = "transit", "shadow", "eclipse", "occultation", "red spot"
KINDS = {TRANSIT: "Moon transits", SHADOW: "Shadows", ECLIPSE: "Eclipses", OCCULTATION: "Occultations", RED_SPOT: "Red Spot"}
STEP = 4 / 1440
SPOT_SHOWS = 50 / 1440  # days before and after the middle in which the spot is well placed
LONGEST = 0.35  # days: longer than any passage, so that one going on at the start is found whole


@dataclass(slots=True)
class Event:
    kind: str
    moon: int  # 0 Io to 3 Callisto; -1 the Red Spot
    begin: float
    end: float
    middle: float
    hidden_begin: bool = False  # an eclipse that begins behind Jupiter, an occultation that begins in its shadow
    hidden_end: bool = False

    @property
    def seen(self) -> tuple[float, float]:
        """The part to look at: of a moon that vanishes, the moments at which it goes and comes back."""
        return self.begin, self.end


SIDES = {TRANSIT: (0, -1), OCCULTATION: (0, 1), ECLIPSE: (1, 1), SHADOW: (2, -1)}  # which of the three views counts, in front or behind


def going_on(kind: str, sights: tuple[views.Spot, views.Spot, views.Spot]) -> np.ndarray:
    """Whether it happens, from the answer of ``views.moon_and_shadow``. The list of events and the drawing both ask here."""
    which, side = SIDES[kind]
    s = sights[which]
    return (s.rim < 0) & (s.behind * side > 0)


def _measure(kind: str, moon: int, jd: np.ndarray, source: th.Theory) -> np.ndarray:
    """Below 0 while it goes on, 0 when the moon's centre stands on the edge."""
    which, side = SIDES[kind]
    s = views.moon_and_shadow("jupiter", moon, jd, None, source)[which]
    return np.where(s.behind * side > 0, s.rim, np.maximum(np.abs(s.rim), 1.0))


def _edges(kind: str, moon: int, a: np.ndarray, b: np.ndarray, source: th.Theory) -> np.ndarray:
    """The moments between a and b at which it begins or ends."""
    fa, fb = _measure(kind, moon, a, source), _measure(kind, moon, b, source)
    m = (a + b) / 2
    for _ in range(4):  # the edge is crossed at an almost even pace, so a straight line between the two finds it at once
        m = a - fa * (b - a) / (fb - fa)
        fm = _measure(kind, moon, m, source)
        same = (fm < 0) == (fa < 0)
        a, fa = np.where(same, m, a), np.where(same, fm, fa)
        b, fb = np.where(same, b, m), np.where(same, fb, fm)
    return m


def source_for(start: float, end: float) -> th.Smooth:
    """Positions over the span and as far around it as the events need, quick to ask again and again."""
    return th.Smooth("jupiter", start - LONGEST - 0.1, end + LONGEST + 0.1)


def moon_events(start: float, end: float, wanted: Callable[[], bool] = lambda: True, source: th.Theory | None = None) -> list[Event]:
    """Every one that touches the span."""
    t = np.arange(start - LONGEST, end + LONGEST, STEP)
    source = source or source_for(start, end)
    seen = views.look("jupiter", t, source)
    out: list[Event] = []
    for moon in range(4):
        if not wanted():
            return []
        sights = views.moon_and_shadow("jupiter", moon, t, seen, source)
        for kind in SIDES:
            on = going_on(kind, sights)
            i = np.flatnonzero(on[:-1] != on[1:])
            if not len(i):
                continue
            edge, opens = _edges(kind, moon, t[i], t[i + 1], source), ~on[i]
            for k in np.flatnonzero(opens[:-1]):
                x, y = float(edge[k]), float(edge[k + 1])
                if y > start and x < end:
                    out.append(Event(kind, moon, x, y, (x + y) / 2))
    _hide(out)
    out.sort(key=lambda e: e.begin)
    return out


def _hide(events: list[Event]) -> None:
    """A moon already in the shadow cannot be seen to vanish behind the disc, and the other way round."""
    for e in events:
        if e.kind not in (ECLIPSE, OCCULTATION):
            continue
        other = OCCULTATION if e.kind == ECLIPSE else ECLIPSE
        for o in events:
            if o.kind == other and o.moon == e.moon:
                e.hidden_begin |= o.begin < e.begin < o.end
                e.hidden_end |= o.begin < e.end < o.end


def middle_longitude(jd: np.ndarray, system_iii: bool = False) -> np.ndarray:
    """Degrees west of the line down the middle of the disc, System II unless said otherwise."""
    s = views.look("jupiter", jd)
    lon, _ = views.facing("jupiter", -s.from_earth, s.at_tt, views.SYSTEM_III if system_iii else None)
    return (360 - lon) % 360


def spot_events(start: float, end: float, spot: Spot) -> list[Event]:
    rate = views.BODIES["jupiter"][3][1]
    out = []
    t = start - SPOT_SHOWS
    t += float(((spot.at(t) - middle_longitude(np.array([t]))[0]) % 360) / rate)
    while t < end + 1:
        for _ in range(3):  # Jupiter's distance and the drift change the pace a little
            t += float(((spot.at(t) - middle_longitude(np.array([t]))[0] + 180) % 360 - 180) / rate)
        if t - SPOT_SHOWS < end and t + SPOT_SHOWS > start:
            out.append(Event(RED_SPOT, -1, t - SPOT_SHOWS, t + SPOT_SHOWS, t))
        t += 360 / rate
    return out


def events(start: float, end: float, spot: Spot, wanted: Callable[[], bool] = lambda: True, source: th.Theory | None = None) -> list[Event]:
    return sorted(moon_events(start, end, wanted, source) + spot_events(start, end, spot), key=lambda e: e.begin)


MOON_KM = (1821.5, 1560.8, 2631.2, 2410.3)  # radii
SUN_KM = 695700.0


@dataclass(slots=True)
class MoonNow:
    """One moon at one moment. Lengths in radii of Jupiter; (west, north, nearer) with Jupiter's north pole up."""

    name: str
    west: float
    north: float
    radius: float
    doing: frozenset[str]  # which of the four are going on, by the same rule as in the list of events
    in_front: bool  # nearer to us than Jupiter
    light: float  # share of sunlight that reaches it: 0 deep in Jupiter's shadow, 0.5 at the moment the list gives
    axis: tuple[float, float, float]  # a point on the line from the Sun through the moon
    dark: float  # radius of the full shadow where it meets Jupiter; the soft edge ends at ``soft``
    soft: float
    shadow: tuple[float, float] | None  # the middle of its shadow on the disc
    casts: bool  # it is on the sunny side, so its shadow can fall on Jupiter

    @property
    def why(self) -> str:
        """Why it cannot be seen."""
        if OCCULTATION in self.doing:
            return "behind Jupiter"
        return "in Jupiter's shadow" if ECLIPSE in self.doing else ""


@dataclass(slots=True)
class Now:
    moons: list[MoonNow]
    tilt: float  # degrees, above 0 the north pole leans towards us
    sun: tuple[float, float, float]  # its direction
    middle: float  # System II longitude west in the middle of the disc


def now(jd: float, source: th.Theory = th.THEORY) -> Now:
    t = np.array([jd])
    s = views.look("jupiter", t, source)
    far = float(np.linalg.norm(s.from_sun[0])) * th.AU_KM
    spread = SUN_KM / far  # half the Sun's width as seen from there
    out = []
    for i, name in enumerate(th.JUPITER_MOONS):
        sights = views.moon_and_shadow("jupiter", i, t, s, source)
        seen, sunlit, shadow = sights
        r = MOON_KM[i] / views.BODIES["jupiter"][0]
        away = abs(float(shadow.behind[0]))
        fade = r + abs(float(sunlit.behind[0])) * spread
        light = 1.0
        if sunlit.behind[0] > 0:
            k = min(max((float(sunlit.rim[0]) + fade) / (2 * fade), 0.0), 1.0)
            light = k * k * (3 - 2 * k)
        spot = None
        if going_on(SHADOW, sights)[0]:
            x, y = views.shadow_on_disc("jupiter", t, shadow, s)
            spot = float(x[0]), float(y[0])
        axis = views.shadow_axis("jupiter", s, shadow)[0]
        out.append(MoonNow(name, float(seen.west[0]), float(seen.north[0]), r, frozenset(k for k in SIDES if going_on(k, sights)[0]),
                           bool(seen.behind[0] < 0), light, (float(axis[0]), float(axis[1]), float(axis[2])),
                           max(r - away * spread, 0.0), r + away * spread, spot, bool(shadow.behind[0] < 0)))  # fmt: skip
    lon, tilt = views.facing("jupiter", -s.from_earth, s.at_tt)
    sun = views.sunlight("jupiter", s)[0]
    return Now(out, float(tilt[0]), (float(sun[0]), float(sun[1]), float(sun[2])), float(360 - lon[0]) % 360)
