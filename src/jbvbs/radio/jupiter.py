"""When Jupiter's radio storms are likely. They depend on which side of it faces us and on where its moon Io stands.

The limits of the three classes are those that Radio-Jupiter Pro uses after the University of Florida Radio Observatory: they were read off
the start and end of the storms that Radio JOVE lists for 2027, and are tested against the list for 2028. A window says when storms were
heard more often than otherwise. Many windows stay silent, and storms also come outside them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..planetary import theory as th
from ..planetary import tonight, views

Site = tuple[float, float]
STEP = 4 / 1440
LEAST = 10.0  # degrees above the horizon
GOOD_HEIGHT = 25.0
NEAR_SUN = 25.0  # degrees: closer than this the Sun's own noise drowns it


@dataclass(frozen=True, slots=True)
class Kind:
    name: str
    longitude: tuple[float, float]  # System III, of the middle of the disc
    io: tuple[float, float]  # phase of Io: 0 behind Jupiter, 90 to the east, 180 in front


KINDS = (Kind("Io-A", (194.8, 286.2), (194.2, 265.4)), Kind("Io-B", (84.8, 196.1), (74.0, 105.4)), Kind("Io-C", (284.8, 356.2), (224.0, 250.2)))
GOOD, FAIR, POOR = "good", "fair", "poor"


def state(jd: np.ndarray, source: th.Theory = th.THEORY) -> tuple[np.ndarray, np.ndarray]:
    """(System III longitude in the middle of the disc, phase of Io), degrees."""
    s = views.look("jupiter", jd, source)
    lon, _ = views.facing("jupiter", -s.from_earth, s.at_tt, views.SYSTEM_III)
    io = views.moon_and_shadow("jupiter", 0, jd, s, source)[0]
    return (360 - lon) % 360, np.degrees(np.arctan2(-io.west, io.behind)) % 360


@dataclass(slots=True)
class Storm:
    kind: Kind
    begin: float
    end: float
    height: float = -90.0  # of Jupiter at the best moment
    sun: float = 90.0  # height of the Sun at that moment
    away: float = 180.0  # degrees from the Sun in the sky
    best: float = 0.0

    @property
    def visible(self) -> bool:
        return self.height >= LEAST

    @property
    def chance(self) -> str:
        if not self.visible or self.away < NEAR_SUN:
            return POOR
        return GOOD if self.height >= GOOD_HEIGHT and self.sun < -6 else FAIR if self.sun < 0 or self.height >= GOOD_HEIGHT else POOR

    @property
    def why(self) -> str:
        if not self.visible:
            return "Jupiter is below or near the horizon"
        if self.away < NEAR_SUN:
            return "Jupiter stands too close to the Sun"
        light = "at night" if self.sun < -6 else "around dusk or dawn" if self.sun < 0 else "by day, when the upper air lets less through and there is more noise"
        return f"Jupiter is {self.height:.0f}° high, {light}"


def _inside(v: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    return (v >= limits[0]) & (v <= limits[1])


def windows(start: float, end: float, wanted: Callable[[], bool] = lambda: True) -> list[Storm]:
    """For the whole Earth."""
    out: list[Storm] = []
    source = th.Smooth("jupiter", start - 0.3, end + 0.3)
    t = np.arange(start - 0.2, end + 0.2, STEP)
    lon, io = state(t, source)
    for k in KINDS:
        if not wanted():
            return []
        for a, b in tonight.spans(t, _inside(lon, k.longitude) & _inside(io, k.io)):
            a, b = _edge(k, a - STEP, a, source), _edge(k, b + STEP, b, source)
            if b > start and a < end and b - a > 2 / 1440:
                out.append(Storm(k, a, b))
    return sorted(out, key=lambda s: s.begin)


def _edge(k: Kind, outside: float, inside: float, source: th.Theory) -> float:
    for _ in range(4):
        m = (outside + inside) / 2
        lon, io = state(np.array([m]), source)
        if (_inside(lon, k.longitude) & _inside(io, k.io))[0]:
            inside = m
        else:
            outside = m
    return inside


def storms(start: float, days: float, site: Site, wanted: Callable[[], bool] = lambda: True) -> list[Storm]:
    out = windows(start, start + days, wanted)
    for s in out:
        if not wanted():
            return []
        t = np.linspace(s.begin, s.end, 9)
        j, sun = views.direction("jupiter", t), views.direction("sun", t)
        h, low = tonight.height_of(j, t, site), tonight.height_of(sun, t, site)
        i = int((h - np.maximum(low + 6, 0) * 0.5).argmax())
        s.height, s.sun, s.best, s.away = float(h[i]), float(low[i]), float(t[i]), float(views.separation(j[i], sun[i]))
    return out
