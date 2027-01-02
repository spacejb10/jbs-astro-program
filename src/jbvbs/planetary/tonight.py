"""When the planets are up at one place, how high they get, and whether they are worth a look. For either hemisphere."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import erfa
import numpy as np

from . import theory as th
from . import views

Site = tuple[float, float]  # latitude, longitude east, degrees

HORIZON = -0.5667  # degrees: the air lifts what is just below the horizon into view
SUNSET = -0.8333  # the same, for the upper edge of the Sun
LOW, GOOD = 15.0, 30.0  # degrees: below the first the air spoils everything, above the second it is steady enough
DARK_FOR = {"venus": -3.0, "mercury": -6.0, "jupiter": -6.0, "mars": -6.0, "saturn": -6.0, "uranus": -12.0, "neptune": -12.0}  # height of the Sun
STEP = 2 / 1440
YES, MAYBE, NO = "yes", "maybe", "no"


def height(name: str, jd: np.ndarray, site: Site) -> np.ndarray:
    """Degrees above the horizon of the centre of "sun", "moon" or a planet, without the lift by the air."""
    jd = np.atleast_1d(np.asarray(jd, float))
    return height_of(views.direction(name, jd), jd, site)


def to_date(jd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(matrices from the equator J2000 to that of the date, sidereal time at Greenwich). The slow wobble is taken once a day."""
    day, which = np.unique(np.floor(jd), return_inverse=True)
    tt = day + th.TT_MINUS_UTC
    wobble = erfa.gst06a(day, 0.0, tt, 0.0) - erfa.gmst06(day, 0.0, tt, 0.0)
    return erfa.pnm06a(tt, 0.0)[which], erfa.gmst06(jd, 0.0, jd + th.TT_MINUS_UTC, 0.0) + wobble[which]


def height_of(towards: np.ndarray, jd: np.ndarray, site: Site) -> np.ndarray:
    matrix, turn = to_date(jd)
    v = np.einsum("nij,nj->ni", matrix, towards)
    turn = turn + math.radians(site[1])
    lat = math.radians(site[0])
    up = np.stack([math.cos(lat) * np.cos(turn), math.cos(lat) * np.sin(turn), np.full(len(jd), math.sin(lat))], axis=1)
    here = erfa.gd2gc(1, math.radians(site[1]), lat, 0.0) / 1000 / th.AU_KM  # from the centre of the Earth to this place
    out = math.hypot(here[0], here[1])
    v = v - np.stack([out * np.cos(turn), out * np.sin(turn), np.full(len(jd), here[2])], axis=1)
    return np.degrees(np.arcsin(np.clip(views.dot(views.unit(v), up), -1, 1)))


def lift(altitude: np.ndarray) -> np.ndarray:
    """Degrees by which the air raises something at this true height (Saemundsson 1986)."""
    h = np.maximum(altitude, -1.0)
    return 1.02 / np.tan(np.radians(h + 10.3 / (h + 5.11))) / 60


@dataclass(slots=True)
class Night:
    """From one local noon to the next."""

    jd: np.ndarray
    sun: np.ndarray
    sunset: float | None
    sunrise: float | None

    @property
    def down(self) -> np.ndarray:
        return self.sun < SUNSET

    @property
    def dark_all_day(self) -> bool:
        return bool(self.down.all())

    @property
    def light_all_night(self) -> bool:
        return not self.down.any()


def crossings(jd: np.ndarray, value: np.ndarray, level: float) -> list[tuple[float, bool]]:
    """(moment, going up) of each passage through the level."""
    v = value - level
    at = np.flatnonzero((v[:-1] < 0) != (v[1:] < 0))
    return [(float(jd[i] + (jd[i + 1] - jd[i]) * v[i] / (v[i] - v[i + 1])), bool(v[i] < 0)) for i in at]


def noon_before(jd: float, lon: float) -> float:
    return math.floor(jd + lon / 360) - lon / 360


def night_of(jd: float, site: Site) -> Night:
    """The night going on at this moment, or else the next one."""
    start = noon_before(jd, site[1])
    for shift in (0, 1):
        t = start + shift + np.arange(0, 1 + STEP / 2, STEP)
        sun = height("sun", t, site)
        found = crossings(t, sun, SUNSET)
        n = Night(t, sun, next((x for x, up in found if not up), None), next((x for x, up in found if up), None))
        if n.sunrise is None or n.sunrise > jd:
            break
    return n


def worth_planning(jd: float, site: Site, least: float = 1.0) -> float:
    """The moment to plan from: ``jd``, or the sunrise after it once fewer than ``least`` hours of this night's darkness are left.

    Shortly before dawn "tonight" means the evening to come. A bright summer night is not skipped before its middle.
    """
    n = night_of(jd, site)
    dark = n.sun < -12.0
    if not dark.any() or jd < n.jd[int(np.argmin(n.sun))] or float((dark & (n.jd >= jd)).sum()) * STEP * 24 >= least:
        return jd
    return (n.sunrise if n.sunrise is not None else float(n.jd[-1])) + STEP


@dataclass(slots=True)
class Tonight:
    name: str
    night: Night
    altitude: np.ndarray
    up: list[tuple[float, float]]  # while the Sun is down
    rises: float | None
    sets: float | None
    best: float | None  # when it is highest while the sky is dark enough for it
    best_altitude: float  # there; -90 without one
    highest: float | None  # highest while the Sun is down, dark enough or not
    look: views.Look = field(repr=False)
    verdict: str = NO
    reason: str = ""

    @property
    def visible(self) -> bool:
        return self.best is not None and self.best_altitude >= 5


def spans(jd: np.ndarray, on: np.ndarray) -> list[tuple[float, float]]:
    edge = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(int)))
    return [(float(jd[a]), float(jd[b - 1])) for a, b in zip(edge[::2], edge[1::2], strict=True)]


def planet_tonight(name: str, night: Night, site: Site) -> Tonight:
    t = night.jd
    # a planet hardly moves in a day: its direction every three hours is enough
    few = np.linspace(t[0], t[-1], 9)
    d = views.direction(name, few)
    alt = height_of(np.stack([np.interp(t, few, d[:, k]) for k in range(3)], axis=1), t, site)
    found = crossings(t, alt, HORIZON)
    dark = night.sun < DARK_FOR[name]
    best, top = None, -90.0
    if dark.any():
        i = int(np.where(dark, alt, -91).argmax())
        top = float(alt[i])
        best = float(t[i]) if top > 0 else None
    down = night.down
    j = int(np.where(down, alt, -91).argmax()) if down.any() else None
    look = views.appearance(name, np.array([best or float(t[len(t) // 2])]))
    p = Tonight(name, night, alt, spans(t, down & (alt > HORIZON)), next((x for x, up in found if up), None),
                next((x for x, up in found if not up), None), best, top, float(t[j]) if j is not None and alt[j] > 0 else None, look)  # fmt: skip
    p.verdict, p.reason = judge(p)
    return p


def judge(p: Tonight) -> tuple[str, str]:
    """(verdict, the reason in plain words)."""
    size, away, tall = float(p.look.size[0]), float(p.look.elongation[0]), p.best_altitude
    if p.night.light_all_night:
        return NO, "The Sun does not set tonight."
    if p.best is None or tall < 5:
        if away < 15:
            return NO, "Too close to the Sun."
        if p.highest is not None and p.best is None:
            return NO, "Only up while the sky is too bright."
        return NO, "Not up while it is dark." if p.best is None else f"Only {tall:.0f}° high, lost in the haze at the horizon."
    if p.name == "mercury":
        if tall >= 10:
            return YES, f"One of its rare good showings, {tall:.0f}° high in the twilight."
        return MAYBE, f"Low in the twilight, {tall:.0f}° high. Needs a clear horizon."
    if p.name == "venus":
        shape = f"{p.look.lit[0] * 100:.0f} % lit"
        return (YES, f"Bright and easy, {shape}.") if tall >= LOW else (MAYBE, f"Bright but low, {tall:.0f}° high. {shape}.")
    if tall < LOW:
        return NO, f"Never higher than {tall:.0f}° in the dark, where the air blurs it."
    if p.name in ("uranus", "neptune"):
        return MAYBE, "Only a tiny blue-green dot, even in a telescope." if p.name == "uranus" else "Very faint and tiny. Needs a telescope and a chart."
    if p.name == "mars" and size < 6:
        return MAYBE, f"Small now, {size:.1f}″ across. Little detail to see."
    if tall < GOOD:
        return MAYBE, f"Rather low, {tall:.0f}° at best, so the view will shake."
    if p.name == "mars":
        return YES, f"High and {size:.0f}″ across, big enough for dark markings." if size >= 10 else f"High, but only {size:.0f}″ across. Try high power."
    if p.name == "saturn":
        tilt = abs(float(p.look.tilt[0]))
        return YES, f"High, with the rings tilted {tilt:.0f}°." if tilt >= 3 else "High, with the rings almost edge-on."
    return YES, f"High and {size:.0f}″ across. Moons and belts to see."


def tonight(jd: float, site: Site, names: Sequence[str] = th.PLANETS) -> tuple[Night, list[Tonight]]:
    n = night_of(jd, site)
    return n, [planet_tonight(p, n, site) for p in names]


def coming_nights(name: str, jd: float, site: Site, days: int) -> list[Tonight]:
    """The same planet on each of the next nights."""
    first = night_of(jd, site)
    out = [planet_tonight(name, first, site)]
    for k in range(1, days):
        out.append(planet_tonight(name, night_of(float(first.jd[len(first.jd) // 2]) + k, site), site))
    return out


def in_view(name: str, begin: float, end: float, site: Site, least: float = 10.0) -> bool:
    """Whether the planet stands at least so high in a dark sky at any moment between the two."""
    t = np.linspace(begin, end, max(2, int((end - begin) * 1440 / 10) + 2))
    return bool(((height(name, t, site) >= least) & (height("sun", t, site) <= DARK_FOR.get(name, -6.0))).any())


def best_nights(jd: float, site: Site, days: int, names: Sequence[str] = th.PLANETS) -> list[Tonight]:
    """For each planet the best of the coming nights. Of a month every third night is looked at: more changes little."""
    first = night_of(jd, site)
    best: dict[str, Tonight] = {}
    rank = {NO: 0, MAYBE: 1, YES: 2}
    for k in range(0, days, 3 if days > 10 else 1):
        n = night_of(float(first.jd[len(first.jd) // 2]) + k, site) if k else first
        for name in names:
            p = planet_tonight(name, n, site)
            old = best.get(name)
            if old is None or (rank[p.verdict], round(p.best_altitude / 3)) > (rank[old.verdict], round(old.best_altitude / 3)):
                best[name] = p
    return [best[n] for n in names]
