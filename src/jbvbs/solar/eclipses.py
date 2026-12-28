"""Solar eclipses, calculated here: which there are, and what one place sees of them.

Sizes as in NASA's eclipse tables: the Moon's radius is 0.2725076 of the Earth's for the partial phase and 0.272281 for totality,
where the light still shines through the valleys at its edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..planetary import tonight
from . import sun

EARTH_KM = 6378.137
MOON_KM, MOON_INNER_KM = 0.2725076 * EARTH_KM, 0.272281 * EARTH_KM
SUN_KM = 696000.0
FLAT = 1 / 298.257
TOTAL, ANNULAR, HYBRID, PARTIAL = "total", "annular", "hybrid", "partial"
CLOSE = math.degrees(10 / 370000)  # what 10 km on the ground change in the sky


@dataclass(frozen=True, slots=True)
class Eclipse:
    greatest: float  # when the axis of the shadow passes closest to the centre of the Earth
    kind: str
    gamma: float  # how close, in radii of the Earth; below 0 to the south
    magnitude: float  # share of the Sun's width that is covered where it is greatest; for a central one Moon over Sun


@dataclass(frozen=True, slots=True)
class Local:
    """What one place sees. Only the part with the Sun above the horizon counts."""

    eclipse: Eclipse
    begin: float
    end: float
    best: float  # when most is covered while the Sun is up
    covered: float  # share of the Sun's surface, then
    magnitude: float  # share of its width, then
    height: float  # of the Sun, then
    kind: str  # total or annular only if it is so here
    edge: bool  # within some 10 km of the edge of the path of totality or of the ring: too close to call
    inner: tuple[float, float] | None  # totality or the ring
    rises: bool  # already eclipsed when it rises
    sets: bool


def new_moons(start: float, days: float) -> np.ndarray:
    """Roughly, to about half a day (Meeus)."""
    k = np.arange(math.floor((start - 2451550.1) / 29.530588861) - 1, math.ceil((start + days - 2451550.1) / 29.530588861) + 2)
    return 2451550.1 + 29.530588861 * k


def _axis(jd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The Moon, the way from the Sun to it, the foot of the shadow's axis nearest to the Earth's centre, and how far that is."""
    s, m = sun.apparent("sun", jd), sun.apparent("moon", jd)
    way = m - s
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    foot = m - (m * way).sum(1, keepdims=True) * way
    return s, way, foot, np.linalg.norm(foot, axis=1)


def _classify(jd: float) -> Eclipse | None:
    t = np.array([jd])
    s, way, foot, far = _axis(t)
    m = sun.apparent("moon", t)
    s, way, foot = s[0], way[0], foot[0]
    beyond = float(-(m[0] @ way))  # from the Moon to the plane through the Earth's centre
    apart = float(np.linalg.norm(m[0] - s))
    # radii of the two cones in that plane; the inner one below 0 when its tip lies beyond: total there
    outer = MOON_KM + beyond * (SUN_KM + MOON_KM) / apart
    inner = lambda at: -MOON_INNER_KM + at * (SUN_KM - MOON_INNER_KM) / apart  # noqa: E731
    matrix, _ = tonight.to_date(t)
    pole = matrix[0, 2]
    # the Earth's outline across the shadow, a little flattened
    y = foot / np.linalg.norm(foot)
    lean = float(y @ pole)
    edge = EARTH_KM * (1 - FLAT * lean**2)
    gamma = math.copysign(float(far[0]) / EARTH_KM, float(foot @ pole))
    if far[0] > edge + outer:
        return None
    if far[0] < edge:
        depth = math.sqrt(max(edge**2 - far[0] ** 2, 0))
        near, limb = inner(beyond - depth), inner(beyond)
        kind = ANNULAR if near > 0 else TOTAL if limb < 0 else HYBRID
        moon = math.asin(MOON_INNER_KM / (beyond - depth))
        size = math.asin(SUN_KM / (apart + beyond - depth))
        return Eclipse(jd, _hybrid(jd) if kind != ANNULAR else kind, gamma, moon / size)
    r = inner(beyond)
    if far[0] < edge + abs(r):  # only the rim of the inner shadow touches the Earth
        return Eclipse(jd, ANNULAR if r > 0 else TOTAL, gamma, float((outer - max(far[0] - edge, 0)) / (outer + r)))
    return Eclipse(jd, PARTIAL, gamma, float((outer - (far[0] - edge)) / (outer + r)))


def _hybrid(jd: float) -> str:
    """Whether a total eclipse is only a ring near the ends of its path, where the ground is further from the Moon."""
    t = jd + np.linspace(-0.13, 0.13, 625)
    s, way, foot, far = _axis(t)
    m = sun.apparent("moon", t)
    beyond, apart = -(m * way).sum(1), np.linalg.norm(m - s, axis=1)
    on = far < EARTH_KM * (1 - FLAT / 2)
    if not on.any():
        return TOTAL
    depth = np.sqrt(np.maximum(EARTH_KM**2 - far[on] ** 2, 0))
    r = -MOON_INNER_KM + (beyond[on] - depth) * (SUN_KM - MOON_INNER_KM) / apart[on]
    return HYBRID if (r > 0).any() and (r < 0).any() else TOTAL


@lru_cache(maxsize=4)
def eclipses(start: float, days: float) -> tuple[Eclipse, ...]:
    """All solar eclipses on Earth in this time."""
    about = new_moons(start, days)
    out = []
    steps = np.linspace(-0.9, 0.9, 13)
    far = _axis((about[:, None] + steps).ravel())
    sides = (sun.apparent("sun", (about[:, None] + steps).ravel()) * sun.apparent("moon", (about[:, None] + steps).ravel())).sum(1)
    distance = np.where(sides > 0, far[3], 1e9).reshape(len(about), -1)
    for i in np.flatnonzero(distance.min(1) < 4 * EARTH_KM):
        middle, wide = about[i] + steps[int(distance[i].argmin())], 0.15
        for _ in range(4):
            t = middle + np.linspace(-wide, wide, 21)
            d = _axis(t)[3]
            k = min(max(int(d.argmin()), 1), 19)
            a, b, c = d[k - 1 : k + 2] ** 2
            middle = t[k] + (a - c) / (a - 2 * b + c) / 2 * (t[1] - t[0])
            wide /= 8
        if start <= middle <= start + days and (e := _classify(float(middle))):
            out.append(e)
    return tuple(out)


# ---- one place ---------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Sight:
    """The two discs at some moments, seen from one place. Degrees."""

    apart: np.ndarray
    sun: np.ndarray  # radius
    moon: np.ndarray
    inner: np.ndarray  # the Moon's radius for totality
    height: np.ndarray  # of the Sun, true
    west: np.ndarray  # of the Moon from the Sun, in radii of the Sun
    north: np.ndarray


def sight(jd: np.ndarray, site: sun.Site, metres: float = 0.0) -> Sight:
    s, up = sun.from_place("sun", jd, site, metres)
    m, _ = sun.from_place("moon", jd, site, metres)
    ds, dm = np.linalg.norm(s, axis=1), np.linalg.norm(m, axis=1)
    u, v = s / ds[:, None], m / dm[:, None]
    apart = np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1)))
    radius = np.degrees(np.arcsin(SUN_KM / ds))
    north = np.array([0.0, 0.0, 1.0]) - u[:, 2:] * u
    north /= np.linalg.norm(north, axis=1, keepdims=True)
    return Sight(apart, radius, np.degrees(np.arcsin(MOON_KM / dm)), np.degrees(np.arcsin(MOON_INNER_KM / dm)), np.degrees(np.arcsin((u * up).sum(1))),
                 np.degrees((v * np.cross(u, north)).sum(1)) / radius, np.degrees((v * north).sum(1)) / radius)  # fmt: skip


def covered(apart: np.ndarray, big: np.ndarray, moon: np.ndarray) -> np.ndarray:
    """Share of the Sun's surface behind the Moon."""
    d, r, s = np.asarray(apart, float), np.asarray(big, float), np.asarray(moon, float)
    safe = np.maximum(d, 1e-9)
    a = np.arccos(np.clip((safe**2 + r**2 - s**2) / (2 * safe * r), -1, 1))
    b = np.arccos(np.clip((safe**2 + s**2 - r**2) / (2 * safe * s), -1, 1))
    k = np.sqrt(np.maximum((-safe + r + s) * (safe + r - s) * (safe - r + s) * (safe + r + s), 0)) / 2
    share = (r**2 * a + s**2 * b - k) / (np.pi * r**2)
    return np.where(d >= r + s, 0.0, np.where(d <= np.abs(r - s), np.minimum(s / r, 1) ** 2, share))


def _roots(t: np.ndarray, value: np.ndarray, f) -> list[float]:
    """Where the value passes 0, to a few hundredths of a second."""
    out = []
    for i in np.flatnonzero((value[:-1] < 0) != (value[1:] < 0)):
        a, b = t[i], t[i + 1]
        for _ in range(3):
            fine = np.linspace(a, b, 9)
            v = f(fine)
            k = int(np.flatnonzero((v[:-1] < 0) != (v[1:] < 0))[0]) if ((v[:-1] < 0) != (v[1:] < 0)).any() else 0
            a, b = fine[k], fine[k + 1]
        out.append(float((a + b) / 2))
    return out


def local(e: Eclipse, site: sun.Site, metres: float = 0.0) -> Local | None:
    """What the place sees of it, or None when the Moon misses the Sun there or the Sun is down."""
    t = e.greatest + np.arange(-240, 241) / 1440
    s = sight(t, site, metres)
    edge = _roots(t, s.apart - s.sun - s.moon, lambda x: (lambda q: q.apart - q.sun - q.moon)(sight(x, site, metres)))
    if len(edge) != 2:
        return None
    begin, end = edge
    fine = np.linspace(begin, end, max(int((end - begin) * 1440 * 6), 20))  # every ten seconds
    q = sight(fine, site, metres)
    up = q.height > tonight.SUNSET
    if not up.any():
        return None
    k = int(np.where(up, q.apart, 99).argmin())
    best = float(fine[k])
    if 0 < k < len(fine) - 1 and up[k - 1] and up[k + 1]:
        near = np.linspace(fine[k - 1], fine[k + 1], 201)  # a tenth of a second
        best = float(near[int(sight(near, site, metres).apart.argmin())])
    b = sight(np.array([best]), site, metres)
    apart, r, m, inner = float(b.apart[0]), float(b.sun[0]), float(b.moon[0]), float(b.inner[0])
    kind, span = PARTIAL, None
    if apart < abs(inner - r):
        kind = TOTAL if inner > r else ANNULAR
        near = np.linspace(best - 8 / 1440, best + 8 / 1440, 193)
        miss = lambda x: (lambda q: q.apart - abs(q.inner - q.sun))(sight(x, site, metres))  # noqa: E731
        ends = _roots(near, miss(near), miss)
        span = (ends[0], ends[-1]) if len(ends) >= 2 else None
    size = (r + m - apart) / (2 * r)
    share = 1.0 if kind == TOTAL else float(covered(b.apart, b.sun, b.moon)[0])
    return Local(e, begin, end, best, share, size, float(b.height[0]), kind, abs(apart - abs(inner - r)) < CLOSE, span, not bool(up[0]) and bool(up.any()), not bool(up[-1]) and bool(up.any()))
