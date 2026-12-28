"""How the Sun and the Moon share out the nights at one place, and how many hours are dark and free of the Moon."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..planetary import tonight, views
from . import moon

DARK = -18.0  # height of the Sun: from here down it adds no light to the sky
MOON_GONE = -0.83  # height of the Moon's middle at which its upper edge has set


@dataclass(slots=True)
class Grid:
    """Heights of the Sun and the Moon in even steps, from one noon at the place to another."""

    site: moon.Site
    jd: np.ndarray
    sun: np.ndarray
    moon: np.ndarray
    a_day: int


def grid(start: float, days: int, site: moon.Site, minutes: int = 5) -> Grid:
    """From the noon before ``start``."""
    first = tonight.noon_before(start, site[1])
    n = 1440 // minutes
    t = first + np.arange(days * n + 1) / n
    # directions from points an hour or a day apart: they change smoothly, and that is much quicker
    day = first + np.arange(-1, days + 2.0)
    sun = views.direction("sun", day)
    s = np.stack([np.interp(t, day, sun[:, k]) for k in range(3)], axis=1)
    hour = first + np.arange(-1, days * 24 + 2.0) / 24
    m = views.direction("moon", hour)
    v = np.stack([np.interp(t, hour, m[:, k]) for k in range(3)], axis=1)
    return Grid(site, t, tonight.height_of(s, t, site), tonight.height_of(v, t, site), n)


@dataclass(slots=True)
class DarkNight:
    noon: float  # before it
    middle: float  # when the Sun is lowest
    dark: float  # hours without any light of the Sun
    free: list[tuple[float, float]]  # and without the Moon
    lit: float  # share of the Moon's disc, in the middle of the night

    @property
    def hours(self) -> float:
        return sum(b - a for a, b in self.free) * 24


def _spans(t: np.ndarray, v: np.ndarray) -> list[tuple[float, float]]:
    """Where v is below 0, with the ends between two steps where the straight line puts them."""
    if v[0] < 0 and v[-1] < 0 and not (v >= 0).any():
        return [(float(t[0]), float(t[-1]))]
    marks = tonight.crossings(t, v, 0.0)
    if not marks:
        return []
    out, begin = [], float(t[0]) if v[0] < 0 else None
    for at, up in marks:
        if up and begin is not None:
            out.append((begin, at))
            begin = None
        elif not up:
            begin = at
    if begin is not None:
        out.append((begin, float(t[-1])))
    return out


def nights(start: float, days: int, site: moon.Site, wanted: Callable[[], bool] = lambda: True) -> list[DarkNight]:
    g = grid(start, days, site, 4)
    out = []
    for k in range(days):
        if not wanted():
            break
        on = slice(k * g.a_day, (k + 1) * g.a_day + 1)
        t, sun, m = g.jd[on], g.sun[on], g.moon[on]
        dark = sum(b - a for a, b in _spans(t, sun - DARK)) * 24
        free = [s for s in _spans(t, np.maximum(sun - DARK, m - MOON_GONE)) if s[1] - s[0] > 1 / 1440]
        middle = float(t[int(sun.argmin())])
        out.append(DarkNight(float(t[0]), middle, dark, free, 0.0))
    if out:
        for n, lit in zip(out, moon.stand(np.array([n.middle for n in out])).lit, strict=True):
            n.lit = float(lit)
    return out


def best_between(site: moon.Site, begin: float, end: float, sun_below: float = -6.0, least: float = 5.0) -> tuple[float, float] | None:
    """(moment, height) at which the Moon stands highest in a dark enough sky between the two, or None if never above ``least``."""
    t = np.linspace(begin, end, max(3, math.ceil((end - begin) * 1440 / 6)))
    h = np.where(tonight.height("sun", t, site) < sun_below, moon.height(t, site), -90)
    i = int(h.argmax())
    return (float(t[i]), float(h[i])) if h[i] >= least else None
