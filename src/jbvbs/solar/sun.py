"""How the Sun stands: the lean of its axis, its rotation, its day at one place, and where sunspots have turned to."""

from __future__ import annotations

import math
from dataclasses import dataclass

import erfa
import numpy as np

from ..planetary import theory as th
from ..planetary import tonight, views

Site = tuple[float, float]
KM = views.BODIES["sun"][0]
POLE = views.BODIES["sun"][2][::2]  # right ascension and declination, IAU
TURN = views.BODIES["sun"][3]  # its meridian at J2000 and degrees a day: Carrington's rotation
EARTH_DISCS = 1e-6 * 2 * KM**2 / 6371.0**2  # one millionth of the Sun's visible half, counted in discs of the Earth
EDGE_ON = 75.0  # degrees from the middle: from here on a group is so foreshortened that little can be seen
MORNING = 25.0  # degrees: high enough to be out of the worst air


@dataclass(frozen=True, slots=True)
class Stand:
    """The Sun seen from the centre of the Earth."""

    axis: float  # P: degrees from the sky's north towards the east, direction of its north pole
    tilt: float  # B0: above 0 its north pole leans towards us
    lon: float  # L0: Carrington longitude in the middle of the disc
    size: float  # arcseconds across


def stand(jd: float) -> Stand:
    tt = jd + th.TT_MINUS_UTC
    far = np.linalg.norm(th.earth(np.array([tt]))[0][0])
    there = -th.earth(np.array([tt]))[0][0]
    u = there / far
    a, d = np.radians(POLE)
    up = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    node = np.array([-np.sin(a), np.cos(a), 0.0])
    w = TURN[0] + TURN[1] * (tt - far / th.LIGHT - th.J2000)
    lon = math.degrees(math.atan2(-u @ np.cross(up, node), -u @ node)) - w
    # position angles count from the pole of the date, which has moved a little since 2000
    north = erfa.pnm06a(tt, 0.0)[2]
    y = north - (north @ u) * u
    axis = math.degrees(math.atan2(up @ np.cross(y, u), up @ y))
    return Stand(axis, math.degrees(math.asin(-u @ up)), lon % 360, math.degrees(2 * math.asin(KM / th.AU_KM / far)) * 3600)


# ---- sunspot groups ----------------------------------------------------------------------------------------
def moved(lat: float, carrington: float, days: float) -> float:
    """Carrington longitude after some days: spots near the equator go round faster (Howard, Gilman and Gilman 1984)."""
    return carrington + (14.522 - 2.84 * math.sin(math.radians(lat)) ** 2 - TURN[1]) * days


def lead(lat: float, carrington: float, valid: float, jd: float) -> float:
    """Degrees west of the middle of the disc at ``jd``, for a group whose longitude held at ``valid``."""
    return (moved(lat, carrington, jd - valid) - stand(jd).lon + 180) % 360 - 180


def gone(lat: float, carrington: float, valid: float, jd: float, limit: float = 90.0) -> float:
    """When it passes ``limit`` degrees west of the middle; 90 is the edge."""
    t = jd
    for _ in range(5):
        t += (limit - lead(lat, carrington, valid, t)) / 13.2
    return t


# ---- the day at one place ----------------------------------------------------------------------------------
@dataclass(slots=True)
class Day:
    """From one midnight by the Sun to the next."""

    jd: np.ndarray
    height: np.ndarray  # as seen, lifted by the air
    rise: float | None
    set: float | None
    noon: float
    highest: float
    best: tuple[float, float] | None
    why: str

    @property
    def never_up(self) -> bool:
        return self.rise is None and self.set is None and self.highest < 0

    @property
    def never_down(self) -> bool:
        return self.rise is None and self.set is None and self.highest > 0


def day_of(jd: float, site: Site) -> Day:
    start = math.floor(jd + 0.5 + site[1] / 360) - 0.5 - site[1] / 360
    t = start + np.arange(0, 1 + 0.5 / 1440, 1 / 1440)
    few = np.linspace(t[0], t[-1], 9)
    d = views.direction("sun", few)
    true = tonight.height_of(np.stack([np.interp(t, few, d[:, k]) for k in range(3)], axis=1), t, site)
    found = tonight.crossings(t, true, tonight.SUNSET)
    rise, down = next((x for x, up in found if up), None), next((x for x, up in found if not up), None)
    i = int(true.argmax())
    noon = float(t[i])
    if 0 < i < len(t) - 1:
        a, b, c = true[i - 1 : i + 2]
        noon += float((a - c) / (a - 2 * b + c) / 2) / 1440 if a - 2 * b + c else 0
    seen = true + np.where(true > -1, tonight.lift(true), 0)
    top = float(seen[i])
    best, why = _best(t, seen, noon, top)
    return Day(t, seen, rise, down, noon, top, best, why)


def _best(t: np.ndarray, seen: np.ndarray, noon: float, top: float) -> tuple[tuple[float, float] | None, str]:
    """The usual advice of solar observers: the morning, once the Sun is out of the haze and before the ground has warmed up."""
    if top < 5:
        return None, "The Sun is not up." if top < 0 else "The Sun stays too low, in the haze at the horizon."
    if top < MORNING + 5:
        return (noon - 1 / 24, noon + 1 / 24), f"The Sun stays low, {top:.0f}° at most, so around its highest point is best."
    begin = float(t[np.flatnonzero(seen >= MORNING)[0]])
    return (begin, min(begin + 2.5 / 24, noon)), "High enough to be out of the haze, and the ground is not yet warm enough to make the air shimmer much."


def zenith_angle(jd: float, site: Site) -> float:
    """Degrees from the sky's north towards the east, seen at the Sun, of the direction straight up."""
    v, up = from_place("sun", np.array([jd]), site)
    u, z = v[0] / np.linalg.norm(v[0]), np.array([0.0, 0.0, 1.0])
    y = z - (z @ u) * u
    return math.degrees(math.atan2(up[0] @ np.cross(y, u), up[0] @ y))


def from_place(name: str, jd: np.ndarray, site: Site, metres: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(apparent place of the Sun or Moon in km, straight up) seen from a place, both in axes of the date that do not turn with the Earth."""
    jd = np.atleast_1d(np.asarray(jd, float))
    matrix, turn = tonight.to_date(jd)
    v = np.einsum("nij,nj->ni", matrix, apparent(name, jd))
    lat, lon = math.radians(site[0]), math.radians(site[1])
    here = erfa.gd2gc(1, lon, lat, metres) / 1000
    out, along = math.hypot(here[0], here[1]), turn + lon
    v = v - np.stack([out * np.cos(along), out * np.sin(along), np.full(len(jd), here[2])], axis=1)
    return v, np.stack([math.cos(lat) * np.cos(along), math.cos(lat) * np.sin(along), np.full(len(jd), math.sin(lat))], axis=1)


def apparent(name: str, jd: np.ndarray) -> np.ndarray:
    """Seen from the centre of the Earth, km, axes J2000. The Moon as it was when its light left, 1.3 seconds earlier."""
    if name == "sun":
        return views.direction("sun", jd) * th.AU_KM
    tt = np.atleast_1d(np.asarray(jd, float)) + th.TT_MINUS_UTC
    return th.moon(tt - 1.282 / 86400) * th.AU_KM
