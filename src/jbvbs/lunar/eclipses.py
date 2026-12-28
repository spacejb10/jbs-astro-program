"""Lunar eclipses, calculated here.

The Earth's shadow is taken as in NASA's catalogue (Danjon): the Moon's parallax made 1 % larger for the air. The edge of the real
shadow is soft and changes a little with the dust in the air, so no calculation of the contacts can be better than about a minute.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..planetary import tonight, views
from ..planetary.theory import TT_MINUS_UTC as TT
from ..solar.sun import apparent
from . import moon

EARTH_KM, SUN_KM = 6378.137, 696000.0
MOON_K = 0.2724880  # the Moon's radius in radii of the Earth, as in NASA's tables
TOTAL, PARTIAL, PENUMBRAL = "total", "partial", "penumbral"


@dataclass(frozen=True, slots=True)
class Eclipse:
    kind: str
    greatest: float
    depth: float  # umbral magnitude: share of the Moon's width inside the dark shadow
    faint: float  # penumbral magnitude
    begin: float  # in the half shadow
    end: float
    partial: tuple[float, float] | None  # some of it in the dark shadow
    total: tuple[float, float] | None

    @property
    def shown(self) -> tuple[float, float]:
        """The part that can be noticed: the half shadow alone hardly can."""
        return self.partial or (self.begin, self.end)


def shadow(jd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Degrees: the Moon from the middle of the shadow, radii of the dark and the half shadow, radius of the Moon."""
    jd = np.atleast_1d(np.asarray(jd, float))
    m, s = apparent("moon", jd), apparent("sun", jd)
    dm, ds = np.linalg.norm(m, axis=1), np.linalg.norm(s, axis=1)
    reach, sun, back = (np.degrees(np.arcsin(x)) for x in (EARTH_KM / dm, SUN_KM / ds, EARTH_KM / ds))
    return views.separation(m, -s), 1.01 * reach + back - sun, 1.01 * reach + back + sun, np.degrees(np.arcsin(MOON_K * EARTH_KM / dm))


def eclipse_at(full: float) -> Eclipse | None:
    t = full + np.arange(-300, 301, 2) / 1440
    apart, umbra, penumbra, size = shadow(t)
    i = int(apart.argmin())
    if apart[i] > penumbra[i] + size[i] or not 0 < i < len(t) - 1:
        return None
    a, b, c = apart[i - 1 : i + 2] ** 2
    middle = float(t[i] + (a - c) / (a - 2 * b + c) / 2 * (t[1] - t[0]))

    def span(k: int, sign: float) -> tuple[float, float] | None:
        """While the Moon touches (1) or lies wholly inside (-1) the dark (1) or the half (2) shadow."""
        f = lambda x: (lambda q: q[0] - q[k] - sign * q[3])(shadow(x))  # noqa: E731
        if f(np.array([middle]))[0] >= 0:
            return None
        far = 0.3
        return float(moon.when(f, np.array([middle - far]), np.array([middle]))[0]), float(moon.when(f, np.array([middle]), np.array([middle + far]))[0])

    whole = span(2, 1)
    if whole is None:
        return None
    apart, umbra, penumbra, size = (float(x[0]) for x in shadow(np.array([middle])))
    partial, total = span(1, 1), span(1, -1)
    return Eclipse(TOTAL if total else PARTIAL if partial else PENUMBRAL, middle, (umbra + size - apart) / (2 * size), (penumbra + size - apart) / (2 * size),
                   *whole, partial, total)  # fmt: skip


def eclipses(start: float, days: float) -> list[Eclipse]:
    """Those that are not over at the start."""
    out = []
    for quarter, at in moon.phases(start - 1, days + 1):
        if quarter == moon.FULL:
            v = apparent("moon", np.array([at]))[0]
            s = apparent("sun", np.array([at]))[0]
            if views.separation(v, -s) < 1.8 and (e := eclipse_at(at)) and e.end > start:
                out.append(e)
    return out


@dataclass(slots=True)
class Sight:
    """What a place sees of an eclipse."""

    best: float
    height: float  # of the Moon, then
    whole: bool  # the Moon is up all the time that matters
    rises: float | None  # already eclipsed
    sets: float | None


def sight(e: Eclipse, site: moon.Site) -> Sight | None:
    begin, end = e.shown
    t = np.linspace(begin, end, max(30, int((end - begin) * 1440)))
    h = moon.height(t, site)
    up = h > tonight.HORIZON
    if not up.any():
        return None
    near = np.where(up, np.abs(t - e.greatest), 9)
    i = int(near.argmin())
    changes = tonight.crossings(t, h, tonight.HORIZON)
    return Sight(float(t[i]), float(h[i]), bool(up.all()), next((x for x, rising in changes if rising), None), next((x for x, rising in changes if not rising), None))


def on_disc(jd: float) -> tuple[float, float, float, float] | None:
    """For the drawing: the middle of the shadow as (right, up) from the middle of the Moon, and its dark and half radii, all in radii
    of the Moon with its north up. None while it is clear of the Moon."""
    t = np.array([jd])
    apart, umbra, penumbra, size = (float(x[0]) for x in shadow(t))
    if apart > penumbra + size:
        return None
    u, away = views.unit(apparent("moon", t))[0], views.unit(-apparent("sun", t))[0]
    pole = moon.axes(t + TT)[0, 2]
    up = views.unit(pole - (pole @ u) * u)
    step = np.degrees(away - (away @ u) * u) / size
    return float(step @ np.cross(u, up)), float(step @ up), umbra / size, penumbra / size


__all__ = ["Eclipse", "Sight", "eclipse_at", "eclipses", "on_disc", "shadow", "sight"]
