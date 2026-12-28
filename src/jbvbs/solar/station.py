"""The International Space Station in front of the Sun or the Moon, near one place.

The orbit (two lines of numbers, the same for everybody) is carried forward with SGP4. The shadow that the station throws in the light
of the Sun or Moon crosses the ground at some 8 km a second; whoever stands in it sees the station cross the disc in about a second.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import erfa
import numpy as np

from ..planetary import tonight, views
from . import sun

RADIUS_KM = {"sun": sun.KM, "moon": views.MOON_KM}
STATION_M = 109.0  # from end to end
LOWEST = 10.0  # degrees: below that the haze hides it
TRUSTED_DAYS = 5.0  # an orbit older than this at the moment of the transit is not used, see ``Transit.seconds_off``
FAR = 1200.0  # km: how far the shadow may pass at one of the coarse steps and still be looked at closely
STEP = 10 / 86400
A, F = 6378.137, 1 / 298.257223563


@dataclass(frozen=True, slots=True)
class Orbit:
    line1: str
    line2: str

    @property
    def epoch(self) -> float:
        """The moment for which the orbit was measured."""
        year = int(self.line1[18:20])
        return float(erfa.cal2jd(2000 + year if year < 57 else 1900 + year, 1, 1)[1]) + 2400000.5 + float(self.line1[20:32]) - 1

    def places(self, jd: np.ndarray) -> np.ndarray:
        """In km, on axes that turn with the Earth."""
        from sgp4.api import Satrec

        jd = np.asarray(jd, float)
        whole = np.floor(jd)
        error, place, _ = Satrec.twoline2rv(self.line1, self.line2).sgp4_array(whole, jd - whole)
        place[error != 0] = np.nan
        return _turned(place, erfa.gmst82(whole, jd - whole))


def read(text: str) -> Orbit:
    """Raises ValueError unless it is the orbit of the station, with both check digits right."""
    lines = [x.rstrip() for x in text.splitlines() if x.strip()]
    for a, b in zip(lines, lines[1:], strict=False):
        if a.startswith("1 25544") and b.startswith("2 25544") and len(a) == len(b) == 69:
            if any(sum(int(c) if c.isdigit() else c == "-" for c in x[:68]) % 10 != int(x[68]) for x in (a, b)):
                raise ValueError("the orbit data are damaged")
            return Orbit(a, b)
    raise ValueError("no orbit of the space station in it")


def _turned(v: np.ndarray, angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], axis=1)


@dataclass(frozen=True, slots=True)
class Transit:
    body: str  # "sun" or "moon"
    jd: float  # when the middle of the shadow is nearest to the place
    away: float  # km from the place to the middle of the shadow's path
    bearing: float  # degrees from north towards the east, in which direction
    lat: float  # that point
    lon: float
    half_width: float  # km to each side in which it still crosses the disc
    seconds: float  # how long it takes there across the middle of the disc
    height: float  # of the Sun or Moon there
    distance: float  # km to the station
    size: float  # of the station, arcseconds
    age: float  # days from the measured orbit to the transit
    lit: float  # of the Moon

    @property
    def here(self) -> bool:
        return self.away < self.half_width

    @property
    def seconds_off(self) -> float:
        return seconds_off(self.age)

    @property
    def km_off(self) -> float:
        """How far the path may lie to the side: the Earth turns on while the station is early or late, and the orbit itself is a little off."""
        return math.hypot(1.0, 0.465 * math.cos(math.radians(self.lat)) * self.seconds_off)


def seconds_off(age: float) -> float:
    return 0.5 + 0.1 * age**2


def _directions(body: str, jd: np.ndarray) -> np.ndarray:
    """Places of the body in km on axes that turn with the Earth, from a smooth curve through one point every two hours."""
    from scipy.interpolate import CubicSpline

    few = np.arange(jd[0] - 0.2, jd[-1] + 0.3, 1 / 12)
    v = CubicSpline(few, sun.apparent(body, few))(jd)
    matrix, turn = tonight.to_date(jd)
    return _turned(np.einsum("nij,nj->ni", matrix, v), turn)


def _shadow(station: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Where the line from the body through the station meets the ground; not a number where it misses the Earth."""
    d = views.unit(station - body)
    k = np.array([1, 1, 1 / (1 - F)])
    p, q = station * k, d * k
    aa, ab, bb = views.dot(q, q), views.dot(p, q), views.dot(p, p) - A * A
    root = ab * ab - aa * bb
    with np.errstate(invalid="ignore"):
        far = (-ab - np.sqrt(np.where(root > 0, root, np.nan))) / aa
    return station + np.where(far > 0, far, np.nan)[:, None] * d


def _frame(lat: float, lon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = math.radians(lat), math.radians(lon)
    return (np.array([-math.sin(b), math.cos(b), 0.0]), np.array([-math.sin(a) * math.cos(b), -math.sin(a) * math.sin(b), math.cos(a)]),
            np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)]))  # fmt: skip


def transits(orbit: Orbit, site: sun.Site, start: float, within: float = 100.0, days: float = TRUSTED_DAYS,
             wanted: Callable[[], bool] = lambda: True) -> list[Transit]:  # fmt: skip
    """All whose path comes within so many km, up to the day from which the orbit cannot be trusted any more."""
    end = min(start + days, orbit.epoch + TRUSTED_DAYS)
    out: list[Transit] = []
    if end <= start:
        return out
    home = erfa.gd2gc(1, math.radians(site[1]), math.radians(site[0]), 0.0) / 1000
    for first in np.arange(start, end, 0.5):
        t = np.arange(first - STEP, min(first + 0.5, end) + 2 * STEP, STEP)
        if len(t) < 3 or not wanted():
            continue
        station = orbit.places(t)
        # most of the time the station is below the horizon, and then no shadow of it falls anywhere near
        near = np.linalg.norm(station - home, axis=1) < 3500
        for body in RADIUS_KM:
            off = np.full(len(t), np.inf)
            off[near] = np.linalg.norm(_shadow(station[near], _directions(body, t)[near]) - home, axis=1)
            off[np.isnan(off)] = np.inf
            low = np.flatnonzero((off[1:-1] < FAR) & (off[1:-1] <= off[:-2]) & (off[1:-1] < off[2:])) + 1
            for i in low:
                found = _close(orbit, body, float(t[i]), home)
                if found and found.away <= within and found.height >= LOWEST and first <= found.jd < min(first + 0.5, end):
                    out.append(found)
    return sorted(out, key=lambda x: x.jd)


def _close(orbit: Orbit, body: str, about: float, home: np.ndarray) -> Transit | None:
    at, wide = about, 12 / 86400
    for _ in range(3):
        t = at + np.linspace(-wide, wide, 121)
        ground = _shadow(orbit.places(t), _directions(body, t))
        off = np.linalg.norm(ground - home, axis=1)
        if np.isnan(off).all():
            return None
        at, wide = float(t[int(np.nanargmin(off))]), wide / 30
    t = at + np.array([-0.2, 0.0, 0.2]) / 86400
    station, light = orbit.places(t), _directions(body, t)
    ground = _shadow(station, light)
    if np.isnan(ground).any():
        return None
    spot = ground[1]
    lon, lat, _ = erfa.gc2gd(1, spot * 1000)
    lat, lon = math.degrees(lat), math.degrees(lon)
    east, north, up = _frame(lat, lon)
    to_body, to_station = light[1] - spot, station[1] - spot
    radius = math.asin(RADIUS_KM[body] / np.linalg.norm(to_body))
    # how fast the station moves against the body, seen from this point
    seen = views.unit(station - spot) - views.unit(light - spot)
    rate = float(np.linalg.norm(seen[2] - seen[0])) / 0.4
    along = views.unit(ground[2] - ground[0])
    side = np.cross(up, along)  # one km across the path, how far does the station move off the middle of the disc?
    aside = spot + side
    shift = np.cross(views.unit(station[1] - aside), views.unit(light[1] - aside))
    moving = views.unit(seen[2] - seen[0])
    miss = np.cross(shift, views.unit(to_body))
    off_middle = float(np.linalg.norm(miss - (miss @ moving) * moving))
    v = spot - home
    look = views.aspect("moon", at) if body == "moon" else None
    return Transit(body, at, float(np.linalg.norm(v)), math.degrees(math.atan2(v @ east, v @ north)) % 360, lat, lon, radius / off_middle, 2 * radius / rate,
                   math.degrees(math.asin(views.unit(to_body) @ up)), float(np.linalg.norm(to_station)),
                   math.degrees(STATION_M / 1000 / np.linalg.norm(to_station)) * 3600, at - orbit.epoch, look.lit if look else 1.0)  # fmt: skip


def apart(orbit: Orbit, body: str, jd: np.ndarray, lat: float, lon: float) -> np.ndarray:
    """Degrees between the station and the middle of the body, from one place: the check on everything above."""
    home = erfa.gd2gc(1, math.radians(lon), math.radians(lat), 0.0) / 1000
    return views.separation(orbit.places(jd) - home, _directions(body, jd) - home)
