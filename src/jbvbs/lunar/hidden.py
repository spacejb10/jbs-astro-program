"""Bright stars and planets that the Moon passes in front of, for one place.

The edge of the Moon is taken as a smooth circle. Mountains there, and the small error of the Moon's place, can shift a time by some
20 seconds, and more where the star only just touches the edge. Such close calls are marked.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..planetary import theory as th
from ..planetary import tonight, views
from . import moon

EDGE_KM = 0.2725076 * 6378.137
CLOSE = 15 / 3600  # degrees: a graze as near as this cannot be told from a miss
PLANETS = {"mercury": 2440.0, "venus": 6052.0, "mars": 3396.0, "jupiter": 71492.0, "saturn": 60268.0, "uranus": 25559.0, "neptune": 24764.0}


@dataclass(frozen=True, slots=True)
class Star:
    name: str
    other: str
    mag: float
    ra: float
    dec: float
    pm: tuple[float, float]  # milliarcseconds a year

    def towards(self, jd: float) -> np.ndarray:
        """Apparent direction in axes J2000."""
        years = (jd - 2451545.0) / 365.25
        d = math.radians(self.dec)
        dec = d + math.radians(self.pm[1] * years / 3.6e6)
        ra = math.radians(self.ra) + math.radians(self.pm[0] * years / 3.6e6) / math.cos(d)
        v = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
        _, speed = th.earth(np.array([jd]))
        v = v + speed[0] / th.LIGHT
        return v / np.linalg.norm(v)


@lru_cache(maxsize=1)
def stars() -> tuple[Star, ...]:
    rows = json.loads((Path(__file__).with_name("data") / "stars.json").read_text("utf8"))
    return tuple(Star(n, o, m, ra, de, (a, b)) for n, o, m, ra, de, a, b in rows)


@dataclass(slots=True)
class Hidden:
    name: str  # of the star, or the planet in small letters
    mag: float | None  # None for a planet
    begin: float
    end: float
    in_dark: tuple[bool, bool]  # whether it vanishes, and comes back, at the edge that is not sunlit
    height: tuple[float, float]  # of the Moon at those times
    sun: tuple[float, float]
    close: bool  # only just touches the edge: may be missed altogether
    lit: float

    def worth(self, end: int) -> bool:
        """Whether that end can be watched: up, dark enough, and for a star not drowned by the sunlit edge."""
        dark = tonight.DARK_FOR.get(self.name, -6.0 if (self.mag or 0) < 2.5 else -9.0)
        fine = self.name in PLANETS or self.in_dark[end] or (self.mag or 0) < 1.6
        return self.height[end] > 5 and self.sun[end] < dark and fine

    @property
    def seen(self) -> bool:
        return self.worth(0) or self.worth(1)


def _events(name: str, mag: float | None, towards: Callable[[np.ndarray], np.ndarray], middle: float, site: moon.Site) -> Hidden | None:
    def gap(x: np.ndarray) -> np.ndarray:
        v = moon.from_place(x, site)
        return views.separation(v, _from(towards, x, site)) - np.degrees(np.arcsin(EDGE_KM / np.linalg.norm(v, axis=1)))

    t = middle + np.arange(-240, 241, 5) / 1440
    g = gap(t)
    i = int(g.argmin())
    fine = t[i] + np.linspace(-5, 5, 61) / 1440
    f = gap(fine)
    least = float(f.min())
    if least > 0 or g[0] < 0 or g[-1] < 0:
        return None
    deep = fine[int(f.argmin())]
    ends = np.array([float(moon.when(gap, t[:1], np.array([deep]))[0]), float(moon.when(gap, np.array([deep]), t[-1:])[0])])
    v, there = moon.from_place(ends, site), _from(towards, ends, site)
    out = views.unit(there) - views.unit(v)
    light = views.unit(views.direction("sun", ends) * th.AU_KM - v)
    s = moon.stand(ends[:1], site)
    dark = views.dot(out, light) < 0
    h, sun = moon.height(ends, site), tonight.height("sun", ends, site)
    return Hidden(name, mag, float(ends[0]), float(ends[1]), (bool(dark[0]), bool(dark[1])), (float(h[0]), float(h[1])), (float(sun[0]), float(sun[1])),
                  least > -CLOSE, float(s.lit[0]))  # fmt: skip


def _from(towards: Callable[[np.ndarray], np.ndarray], jd: np.ndarray, site: moon.Site) -> np.ndarray:
    """The star or planet in km as the place sees it."""
    return towards(jd) - moon.here(jd, site)


def hidden(start: float, days: float, site: moon.Site, wanted: Callable[[], bool] = lambda: True) -> list[Hidden]:
    t = np.arange(start - 0.1, start + days + 0.1, 1 / 24)
    if len(t) < 3:
        return []
    v = views.unit(views.direction("moon", t))
    out = []

    def near(there: np.ndarray) -> list[float]:
        """When the Moon comes by, seen from the centre of the Earth; from the ground it can stand a degree away."""
        cosine = (v * there).sum(1)
        i = np.flatnonzero((cosine[1:-1] >= cosine[:-2]) & (cosine[1:-1] > cosine[2:])) + 1
        return [float(t[k]) for k in i if cosine[k] > math.cos(math.radians(1.75))]

    for s in stars():
        for at in near(s.towards(start + days / 2)):
            there = s.towards(at) * 1e14
            if wanted() and (h := _events(s.name, s.mag, lambda x, there=there: np.broadcast_to(there, (len(x), 3)), at, site)):
                out.append(h)
    few = np.append(np.arange(t[0], t[-1], 1.0), t[-1])
    for p in th.PLANETS:
        d = views.direction(p, few)
        for at in near(views.unit(np.stack([np.interp(t, few, d[:, k]) for k in range(3)], axis=1))):
            ends = np.array([at - 0.15, at + 0.15])
            q = views.direction(p, ends) * th.AU_KM
            path = lambda x, ends=ends, q=q: q[0] + (q[1] - q[0]) * ((x - ends[0]) / (ends[1] - ends[0]))[:, None]  # noqa: E731
            if wanted() and (h := _events(p, None, path, at, site)):
                out.append(h)
    return sorted((h for h in out if h.end > start and h.begin < start + days), key=lambda h: h.begin)


__all__ = ["Hidden", "Star", "hidden", "stars"]
