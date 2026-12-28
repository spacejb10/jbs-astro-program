"""Oppositions, conjunctions with the Sun, greatest elongations, and planets close to each other or to the Moon."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import erfa
import numpy as np

from . import theory as th
from . import tonight, views

OPPOSITION, CONJUNCTION, INFERIOR, SUPERIOR = "opposition", "conjunction", "inferior", "superior"
ELONGATION, PAIR, MOON_PAIR = "elongation", "pair", "moon pair"
CLOSE, MOON_CLOSE = 5.0, 5.0  # degrees


@dataclass(slots=True)
class Coming:
    kind: str
    names: tuple[str, ...]
    jd: float
    degrees: float | None = None  # apart, or from the Sun
    evening: bool = False


def _narrow(f: Callable[[np.ndarray], np.ndarray], at: float, step: float) -> float:
    """Where f is least, known to lie within one step."""
    while step > 20 / 86400:
        t = at + np.linspace(-step, step, 13)
        at, step = float(t[int(f(t).argmin())]), step / 6
    return at


def _lowest(t: np.ndarray, v: np.ndarray) -> np.ndarray:
    return 1 + np.flatnonzero((v[1:-1] < v[:-2]) & (v[1:-1] <= v[2:]))


def with_sun(start: float, days: float) -> list[Coming]:
    """Oppositions, conjunctions and greatest elongations."""
    t = np.arange(start - 2, start + days + 2.5, 1.0)
    sun_lon, sun = views.longitude("sun", t), views.direction("sun", t)
    out = []
    for p in th.PLANETS:
        lead = (views.longitude(p, t) - sun_lon + 180) % 360 - 180
        inner = p in ("mercury", "venus")
        for i in np.flatnonzero((lead[:-1] < 0) != (lead[1:] < 0)):
            opposite = abs(lead[i]) > 90

            def off(x: np.ndarray, p: str = p, turn: float = 0.0 if opposite else 180.0) -> np.ndarray:
                return np.abs((views.longitude(p, x) - views.longitude("sun", x) + turn) % 360 - 180)

            at = _narrow(off, float(t[i]) + 0.5, 0.6)
            kind = OPPOSITION if opposite else CONJUNCTION
            if inner:
                kind = INFERIOR if views.look(p, np.array([at])).distance[0] < 1 else SUPERIOR
            out.append(Coming(kind, (p,), at))
        if inner:
            away = views.separation(views.direction(p, t), sun)
            for i in _lowest(t, -away):
                at = _narrow(lambda x, p=p: -views.separation(views.direction(p, x), views.direction("sun", x)), float(t[i]), 1.0)
                out.append(Coming(ELONGATION, (p,), at, float(views.separation(views.direction(p, at), views.direction("sun", at))[0]), bool(lead[i] > 0)))
    return sorted((c for c in out if start <= c.jd <= start + days), key=lambda c: c.jd)


def pairs(start: float, days: float) -> list[Coming]:
    """Two planets less than 5 degrees apart, at their closest."""
    t = np.arange(start - 1, start + days + 1.5, 0.5)
    where = {p: views.direction(p, t) for p in th.PLANETS}
    out = []
    for a, b in combinations(th.PLANETS, 2):
        gap = views.separation(where[a], where[b])
        for i in _lowest(t, gap):
            if gap[i] < CLOSE + 1:
                apart = lambda x, a=a, b=b: views.separation(views.direction(a, x), views.direction(b, x))  # noqa: E731
                at = _narrow(apart, float(t[i]), 0.5)
                if (least := float(apart(np.array([at]))[0])) < CLOSE and start <= at <= start + days:
                    out.append(Coming(PAIR, (a, b), at, least))
    return sorted(out, key=lambda c: c.jd)


def _moon_from(site: tonight.Site | None, jd: np.ndarray) -> np.ndarray:
    v = views.direction("moon", jd)
    if site is None:
        return v
    lon, lat = np.radians(site[1]), np.radians(site[0])
    here = erfa.gd2gc(1, lon, lat, 0.0) / 1000 / th.AU_KM
    matrix, turn = tonight.to_date(jd)
    turn, out = turn + lon, np.hypot(here[0], here[1])
    of_date = np.stack([out * np.cos(turn), out * np.sin(turn), np.full(len(jd), here[2])], axis=1)
    return v - np.einsum("nji,nj->ni", matrix, of_date)


def moon_pairs(start: float, days: float, site: tonight.Site | None = None) -> list[Coming]:
    """The Moon less than 5 degrees from a planet, at its closest as seen from the site (or from the centre of the Earth)."""
    t = np.arange(start - 0.25, start + days + 0.3, 1 / 24)
    moon = _moon_from(site, t)
    out = []
    for p in th.PLANETS:
        few = np.append(t[::24], t[-1])
        d = views.direction(p, few)
        gap = views.separation(moon, np.stack([np.interp(t, few, d[:, k]) for k in range(3)], axis=1))
        for i in _lowest(t, gap):
            if gap[i] < MOON_CLOSE + 1:
                apart = lambda x, p=p: views.separation(_moon_from(site, x), views.direction(p, x))  # noqa: E731
                at = _narrow(apart, float(t[i]), 1 / 24)
                if (least := float(apart(np.array([at]))[0])) < MOON_CLOSE and start <= at <= start + days:
                    # parallax can make several close approaches in one passage: keep the closest
                    if out and out[-1].names[1] == p and at - out[-1].jd < 2:
                        if least < (out[-1].degrees or 0):
                            out[-1] = Coming(MOON_PAIR, ("moon", p), at, least)
                        continue
                    out.append(Coming(MOON_PAIR, ("moon", p), at, least))
    return sorted(out, key=lambda c: c.jd)


def coming(start: float, days: float, site: tonight.Site | None = None) -> list[Coming]:
    return sorted(with_sun(start, days) + pairs(start, days) + moon_pairs(start, days, site), key=lambda c: c.jd)


def next_best(start: float) -> list[Coming]:
    """For each planet the next time it is best placed: opposition, or greatest elongation for Mercury and Venus."""
    found = [c for c in with_sun(start, 800) if c.kind in (OPPOSITION, ELONGATION)]
    first: dict[str, Coming] = {}
    for c in found:
        first.setdefault(c.names[0], c)
    return sorted(first.values(), key=lambda c: c.jd)


def good_time(c: Coming, site: tonight.Site) -> tuple[float, float] | None:
    """(moment, height) at which both stand highest in the dark, within half a day of the event. None if never above 5 degrees."""
    t = c.jd + np.arange(-0.5, 0.5, 5 / 1440)
    names = [n for n in c.names if n != "moon"]
    dark = tonight.height("sun", t, site) <= min(tonight.DARK_FOR[n] for n in names)
    low = np.min([tonight.height(n, t, site) for n in c.names], axis=0)
    low = np.where(dark, low, -90.0)
    i = int(low.argmax())
    return (float(t[i]), float(low[i])) if low[i] >= 5 else None
