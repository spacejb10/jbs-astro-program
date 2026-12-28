"""Where the Moon is, which side of it faces a place on the Earth, and where the Sun shines on it.

The place of the Moon comes from ERFA's ``moon98`` (Meeus), good to about 10 arcseconds: it covers that in 20 seconds of time.
Its axis and rotation follow the IAU report of 2009. Longitudes on the Moon grow to the east, the side of Mare Crisium.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import erfa
import numpy as np

from ..planetary import theory as th
from ..planetary import tonight, views
from ..solar.sun import apparent

Site = tuple[float, float]
KM = views.MOON_KM
NEW, FIRST, FULL, LAST = "new", "first", "full", "last"
QUARTERS = (NEW, FIRST, FULL, LAST)
MONTH = 29.530588861
AIR = 34 / 60  # degrees by which the horizon seems lower, as almanacs take it


def here(jd: np.ndarray, site: Site) -> np.ndarray:
    """The place on the ground seen from the centre of the Earth, km, axes J2000."""
    lon, lat = math.radians(site[1]), math.radians(site[0])
    p = erfa.gd2gc(1, lon, lat, 0.0) / 1000
    matrix, turn = tonight.to_date(jd)
    turn, out = turn + lon, math.hypot(p[0], p[1])
    return np.einsum("nji,nj->ni", matrix, np.stack([out * np.cos(turn), out * np.sin(turn), np.full(len(jd), p[2])], axis=1))


def from_place(jd: np.ndarray, site: Site | None) -> np.ndarray:
    """The Moon in km as the place sees it, or the centre of the Earth without one; axes J2000."""
    v = apparent("moon", jd)
    return v if site is None else v - here(jd, site)


def axes(tt: np.ndarray) -> np.ndarray:
    """For each moment three directions in space: longitude 0, longitude 90 east and the north pole of the Moon."""
    d = np.asarray(tt, float) - th.J2000
    e, century = np.radians(views._E[:, 0] + views._E[:, 1] * d[:, None]), d / 36525
    ra = np.radians(269.9949 + 0.0031 * century + np.sin(e) @ views._MOON_RA)
    dec = np.radians(66.5392 + 0.0130 * century + np.cos(e) @ views._MOON_DEC)
    w = np.radians(38.3213 + 13.17635815 * d - 1.4e-12 * d * d + np.sin(e) @ views._MOON_TURN)[:, None]
    up = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)
    node = np.stack([-np.sin(ra), np.cos(ra), np.zeros(len(d))], axis=1)
    x = np.cos(w) * node + np.sin(w) * np.cross(up, node)
    return np.stack([x, np.cross(up, x), up], axis=1)


def _lonlat(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])), np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))


@dataclass(slots=True)
class Stand:
    """The Moon at some moments. Degrees and km; ``lon`` and ``lat`` are the point in the middle of the disc."""

    jd: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    sun_lon: np.ndarray  # where the Sun is overhead
    sun_lat: np.ndarray
    distance: np.ndarray
    lit: np.ndarray  # share of the disc

    @property
    def size(self) -> np.ndarray:
        """Arcminutes across."""
        return np.degrees(2 * np.arcsin(KM / self.distance)) * 60

    @property
    def colongitude(self) -> np.ndarray:
        """Where the Sun is rising, as a longitude to the west: about 0 at first quarter, 90 at full Moon."""
        return (90 - self.sun_lon) % 360

    def sun_on(self, lat: float, lon: float) -> np.ndarray:
        """Height of the Sun over a place on the Moon."""
        a, b = math.radians(lat), np.radians(self.sun_lat)
        s = math.sin(a) * np.sin(b) + math.cos(a) * np.cos(b) * np.cos(np.radians(lon - self.sun_lon))
        return np.degrees(np.arcsin(np.clip(s, -1, 1)))

    def facing(self, lat: float, lon: float) -> np.ndarray:
        """1 for a place in the middle of the disc, 0 at its edge, below 0 on the far side."""
        a, b = math.radians(lat), np.radians(self.lat)
        return math.sin(a) * np.sin(b) + math.cos(a) * np.cos(b) * np.cos(np.radians(lon - self.lon))


def stand(jd: np.ndarray | float, site: Site | None = None) -> Stand:
    jd = np.atleast_1d(np.asarray(jd, float))
    v = from_place(jd, site)
    far = np.linalg.norm(v, axis=1)
    frame = axes(jd + th.TT_MINUS_UTC - 1.28 / 86400)
    light = views.unit(apparent("sun", jd) - apparent("moon", jd))
    lon, lat = _lonlat(np.einsum("nij,nj->ni", frame, -v / far[:, None]))
    sun_lon, sun_lat = _lonlat(np.einsum("nij,nj->ni", frame, light))
    return Stand(jd, lon, lat, sun_lon, sun_lat, far, (1 - views.dot(light, v / far[:, None])) / 2)


def lean(jd: float, site: Site) -> float:
    """Degrees by which the Moon's north pole stands to the left of straight up, for somebody who looks at it from the site."""
    t = np.array([jd])
    v, pole = from_place(t, site)[0], axes(t + th.TT_MINUS_UTC)[0, 2]
    u = v / np.linalg.norm(v)
    matrix, turn = tonight.to_date(t)
    lat, along = math.radians(site[0]), float(turn[0]) + math.radians(site[1])
    up = matrix[0].T @ np.array([math.cos(lat) * math.cos(along), math.cos(lat) * math.sin(along), math.sin(lat)])
    left = np.cross(up, u)  # looking along u with up at the top, this points to the left
    left /= np.linalg.norm(left)
    top = np.cross(u, left)
    return math.degrees(math.atan2(pole @ left, pole @ top))


def height(jd: np.ndarray, site: Site) -> np.ndarray:
    """Of the middle of the Moon above the horizon, without the lift by the air."""
    return tonight.height_of(apparent("moon", jd) / th.AU_KM, np.atleast_1d(np.asarray(jd, float)), site)


# ---- phases ----------------------------------------------------------------------------------------------------
def ahead(jd: np.ndarray) -> np.ndarray:
    """Degrees by which the Moon is ahead of the Sun along the ecliptic: 0 at new Moon, 180 at full."""
    jd = np.atleast_1d(np.asarray(jd, float))
    m = erfa.ecm06(jd + th.TT_MINUS_UTC, 0.0)
    a, b = (np.einsum("nij,nj->ni", m, apparent(n, jd)) for n in ("moon", "sun"))
    return np.degrees(np.arctan2(a[:, 1], a[:, 0]) - np.arctan2(b[:, 1], b[:, 0])) % 360


def when(f: Callable[[np.ndarray], np.ndarray], low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Where f passes 0 between each pair of moments, to well below a second."""
    a, b = np.array(low, float), np.array(high, float)
    side = f(a) < 0
    for _ in range(26):
        m = (a + b) / 2
        same = (f(m) < 0) == side
        a, b = np.where(same, m, a), np.where(same, b, m)
    return (a + b) / 2


def phases(start: float, days: float) -> list[tuple[str, float]]:
    """Every new, half and full Moon in this time."""
    t = np.arange(start - 0.5, start + days + 1, 0.5)
    a = np.unwrap(ahead(t), period=360)
    out = []
    for k in range(math.ceil(a[0] / 90), math.floor(a[-1] / 90) + 1):
        i = int(np.searchsorted(a, k * 90)) - 1
        at = float(when(lambda x, k=k: (ahead(x) - k * 90 + 180) % 360 - 180, t[i : i + 1], t[i + 1 : i + 2])[0])
        if start <= at < start + days:
            out.append((QUARTERS[k % 4], at))
    return out


def age(jd: float) -> float:
    """Days since the last new Moon."""
    return jd - max(t for q, t in phases(jd - 31, 31.0001) if q == NEW and t <= jd)


def name_of_phase(jd: float) -> str:
    a = float(ahead(np.array([jd]))[0])
    for middle, word in ((0, "New Moon"), (90, "First quarter"), (180, "Full Moon"), (270, "Last quarter")):
        if abs((a - middle + 180) % 360 - 180) < 6:
            return word
    return ("Growing crescent", "Growing, more than half", "Shrinking, more than half", "Shrinking crescent")[int(a // 90)]


# ---- up and down -----------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Pass:
    """From one rising to the next setting. An end is None where the Moon stays up or the time looked at is over."""

    rise: float | None
    top: float
    highest: float  # degrees, as seen
    set: float | None


def passes(start: float, days: float, site: Site) -> list[Pass]:
    """Rising and setting are for the upper edge on a flat horizon, as in almanacs."""
    t = np.arange(start - 1.1, start + days + 1.1, 3 / 1440)
    alt = height(t, site)
    level = lambda x: height(x, site) + AIR + np.degrees(np.arcsin(KM / np.linalg.norm(from_place(x, site), axis=1)))  # noqa: E731
    v = level(t)
    at = np.flatnonzero((v[:-1] < 0) != (v[1:] < 0))
    exact = when(level, t[at], t[at + 1]) if len(at) else np.empty(0)
    edges: list[float | None] = [float(x) for x in exact]
    out = []
    first_up = v[0] >= 0
    if first_up:
        edges.insert(0, None)
    if len(edges) % 2:
        edges.append(None)
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if (b or t[-1]) < start or (a or t[0]) > start + days:
            continue
        on = np.flatnonzero((t >= (a or t[0])) & (t <= (b or t[-1])))
        if len(on) == 0:
            continue
        # up all day long it has a highest point every day: take the one nearest the middle of what is asked
        peaks = [i for i in on[1:-1] if alt[i] >= alt[i - 1] and alt[i] > alt[i + 1]] or [on[int(alt[on].argmax())]]
        for i in peaks if a is None or b is None or b - a > 1.2 else [max(peaks, key=lambda i: alt[i])]:
            top = float(t[i])
            if 0 < i < len(t) - 1:
                p, q, r = alt[i - 1 : i + 2]
                top += float((p - r) / (p - 2 * q + r) / 2) * 3 / 1440 if p - 2 * q + r else 0
            out.append(Pass(a, top, float(alt[i] + tonight.lift(alt[i : i + 1])[0]), b))
    return out


def pass_of_night(night: tonight.Night, site: Site) -> Pass | None:
    """The passage that belongs to this night: the one that is up longest while the Sun is down, or else the next one."""
    found = passes(float(night.jd[0]), 1.0, site)
    down = [(night.sunset or float(night.jd[0]), night.sunrise or float(night.jd[-1]))]

    def together(p: Pass) -> float:
        return max(0.0, *(min(p.set or b, b) - max(p.rise or a, a) for a, b in down)) - 0.001 * abs(p.top - float(night.jd[len(night.jd) // 2]))

    return max(found, key=together, default=None)
