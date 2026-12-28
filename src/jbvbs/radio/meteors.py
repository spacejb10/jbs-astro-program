"""Meteor showers for radio: when each is strongest, and how high its radiant stands at one place.

Dates, radiants, speeds and rates are from the working lists of the International Meteor Organization's 2027 calendar (tables 5 and 7,
edited by J. Rendtel). A peak belongs to a place on the Earth's orbit, the Sun's longitude for the equinox 2000, so it is worked out here
for any year. Radio also hears showers whose radiant stands beside the Sun, which nobody can see.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import erfa
import numpy as np

from ..planetary import theory as th
from ..planetary import tonight, views
from . import sky

Site = tuple[float, float]
YEAR = 365.2564
LOW = 15.0  # degrees: with the radiant lower than this few of its meteors arrive


@dataclass(frozen=True, slots=True)
class Shower:
    code: str
    name: str
    begin: tuple[int, int]  # month, day
    end: tuple[int, int]
    longitude: float  # of the Sun at the peak, equinox 2000
    ra: float  # of the radiant at the peak
    dec: float
    speed: float | None  # km/s
    rate: int | None  # meteors an hour at best, for the eye: radiant overhead, perfect sky; None: not known or not visible
    daytime: bool = False
    varies: bool = False
    sharp: bool = True  # the calendar gives the peak to better than a day


def _s(code: str, name: str, begin: str, end: str, lon: float, ra: float, dec: float, speed: float | None, rate: int | None, flags: str = "") -> Shower:
    def md(t: str) -> tuple[int, int]:
        m, d = t.split("-")
        return int(m), int(d)

    return Shower(code, name, md(begin), md(end), lon, ra, dec, speed, rate, "d" in flags, "v" in flags, "~" not in flags)


SHOWERS = (
    _s("QUA", "Quadrantids", "12-28", "1-12", 283.15, 230, 49, 41, 80),
    _s("ACE", "Alpha Centaurids", "1-31", "2-20", 319.4, 211, -58, 58, 6),
    _s("LYR", "Lyrids", "4-14", "4-30", 32.32, 271, 34, 49, 18),
    _s("APS", "Daytime April Piscids", "4-20", "4-25", 32.6, 5, 5, None, None, "d"),
    _s("PPU", "Pi Puppids", "4-15", "4-28", 33.5, 110, -45, 18, None, "v"),
    _s("ETA", "Eta Aquariids", "4-19", "5-28", 45.5, 338, -1, 66, 50),
    _s("NOC", "Daytime northern omega Cetids", "5-1", "5-17", 45.5, 9, 17, None, None, "d~"),
    _s("OCE", "Daytime southern omega Cetids", "5-1", "5-17", 45.5, 20, -6, None, None, "d~"),
    _s("SMA", "Daytime southern May Arietids", "5-1", "5-17", 47.1, 28, 8, None, None, "d~"),
    _s("ELY", "Eta Lyrids", "5-5", "5-14", 50.0, 291, 43, 43, 3),
    _s("ARI", "Daytime Arietids", "5-14", "6-24", 76.7, 43, 24, 38, 30, "d"),
    _s("ZPE", "Daytime zeta Perseids", "5-30", "6-20", 78.6, 67, 23, None, None, "d~"),
    _s("JBO", "June Bootids", "6-22", "7-2", 90.3, 221, 48, 18, None, "v"),
    _s("BTA", "Daytime beta Taurids", "6-15", "7-5", 94.0, 82, 20, None, None, "d~"),
    _s("GDR", "July gamma Draconids", "7-25", "7-31", 125.13, 280, 51, 27, 5),
    _s("CAP", "Alpha Capricornids", "7-3", "8-15", 128.0, 307, -10, 23, 5, "~"),
    _s("SDA", "Southern delta Aquariids", "7-12", "8-23", 128.0, 340, -16, 41, 25, "~"),
    _s("PER", "Perseids", "7-17", "8-24", 140.0, 48, 58, 59, 110),
    _s("AUR", "Aurigids", "8-28", "9-5", 158.6, 91, 39, 66, 6),
    _s("SPE", "September epsilon Perseids", "9-5", "9-21", 166.7, 48, 40, 64, 8),
    _s("KLE", "Daytime kappa Leonids", "9-20", "9-30", 183.0, 162, 15, None, None, "d~"),
    _s("DSX", "Daytime Sextantids", "9-20", "10-6", 188.0, 156, -2, 32, 5, "d~"),
    _s("OCT", "October Camelopardalids", "10-5", "10-6", 192.58, 164, 79, 47, 5),
    _s("DRA", "Draconids", "10-6", "10-10", 195.4, 263, 56, 20, 5, "v"),
    _s("ORI", "Orionids", "10-2", "11-7", 208.0, 95, 16, 66, 20, "~"),
    _s("STA", "Southern Taurids", "9-20", "11-20", 223.0, 52, 15, 27, 7, "~"),
    _s("NTA", "Northern Taurids", "10-20", "12-10", 230.0, 58, 22, 29, 5, "~"),
    _s("LEO", "Leonids", "11-6", "11-30", 235.27, 152, 22, 71, 15),
    _s("AMO", "Alpha Monocerotids", "11-15", "11-25", 239.32, 117, 1, 65, None, "v"),
    _s("PHO", "Phoenicids", "11-20", "12-5", 249.5, 8, -27, 15, None, "v"),
    _s("PUP", "Puppid-Velids", "12-1", "12-15", 255.0, 123, -45, 44, 10, "~"),
    _s("HYD", "Sigma Hydrids", "12-3", "12-20", 257.0, 125, 2, 58, 7, "~"),
    _s("GEM", "Geminids", "12-4", "12-20", 262.2, 112, 33, 35, 150),
    _s("URS", "Ursids", "12-17", "12-26", 270.7, 217, 76, 33, 10),
)

_TO_ECLIPTIC = erfa.ecm06(th.J2000, 0.0)


def sun_longitude(jd: np.ndarray | float) -> np.ndarray:
    """Of the Sun, degrees, equinox 2000: the way meteor showers are dated."""
    v = views.direction("sun", np.atleast_1d(np.asarray(jd, float))) @ _TO_ECLIPTIC.T
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360


def moment_of(longitude: float, near: float) -> float:
    """When the Sun stands there, the time closest to ``near``."""
    t = near
    for _ in range(6):
        t += ((longitude - float(sun_longitude(t)[0]) + 180) % 360 - 180) / 360 * YEAR
    return t


def radiant(s: Shower, longitude: float) -> tuple[float, float]:
    """Right ascension and declination when the Sun is there: a radiant moves along with the Sun, about a degree a day."""
    v = _TO_ECLIPTIC @ sky.unit(s.ra, s.dec)
    a = math.radians((longitude - s.longitude + 180) % 360 - 180)
    x, y = v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)
    w = _TO_ECLIPTIC.T @ np.array([x, y, v[2]])
    return math.degrees(math.atan2(w[1], w[0])) % 360, math.degrees(math.asin(w[2]))


@dataclass(slots=True)
class Coming:
    shower: Shower
    peak: float
    begin: float
    end: float
    height: float  # of the radiant at the very moment of the peak
    top: float  # the highest it gets in the 24 hours around it
    top_at: float
    spans: list[tuple[float, float]]  # high enough, in those 24 hours

    def active(self, jd: float) -> bool:
        return self.begin <= jd < self.end + 1

    @property
    def reaches(self) -> bool:
        return bool(self.spans)


def _jd(year: int, month_day: tuple[int, int]) -> float:
    return date(year, *month_day).toordinal() + 1721424.5


def at_place(s: Shower, peak: float, site: Site) -> Coming:
    year = date.fromordinal(int(peak - 1721424.5)).year
    begin = max((_jd(y, s.begin) for y in (year - 1, year, year + 1) if _jd(y, s.begin) <= peak + 2), default=peak)
    end = min((_jd(y, s.end) for y in (year - 1, year, year + 1) if _jd(y, s.end) >= peak - 2), default=peak)
    t = peak + np.arange(-0.5, 0.5 + 1e-9, 5 / 1440)
    h = sky.height_at(s.ra, s.dec, t, site)
    i = int(h.argmax())
    return Coming(s, peak, begin, end, float(np.interp(peak, t, h)), float(h[i]), float(t[i]), sky.spans_above(t, h, LOW))


def coming(now: float, site: Site, days: float = YEAR, wanted: Callable[[], bool] = lambda: True) -> list[Coming]:
    """The next return of every shower, also of one that is still going on after its peak."""
    out = []
    here = float(sun_longitude(now)[0])
    for s in SHOWERS:
        if not wanted():
            return []
        ahead = (s.longitude - here) % 360 / 360 * YEAR
        c = at_place(s, moment_of(s.longitude, now + ahead - YEAR), site)
        if not c.active(now):
            c = at_place(s, moment_of(s.longitude, now + ahead), site)
        if c.begin <= now + days:
            out.append(c)
    return sorted(out, key=lambda c: c.peak)


def height_now(s: Shower, jd: float, site: Site) -> float:
    return float(sky.height_at(*radiant(s, float(sun_longitude(jd)[0])), np.array([jd]), site)[0])


def sun_height(jd: float, site: Site) -> float:
    return float(tonight.height("sun", np.array([jd]), site)[0])
