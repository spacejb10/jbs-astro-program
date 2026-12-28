"""Positions of the planets, the Moon and the moons of Jupiter and Saturn, from published theories.

Planets: VSOP87 (Bretagnon and Francou 1988), terms below about 0.1" left out. Earth and Moon: ERFA. Jupiter's moons: L1.2
(Lainey, Duriez and Vienne 2006). Saturn's: TASS 1.7 (Vienne and Duriez 1995). The numbers are in data/theory.npz, made by
tools/pack_planet_theory.py from the files of IMCCE, Paris Observatory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import erfa
import numpy as np

AU_KM = 149597870.7
LIGHT = 173.1446326846693  # au in a day
TT_MINUS_UTC = 69.184 / 86400  # days; 37 leap seconds, unchanged since 2017
J2000 = 2451545.0

PLANETS = ("mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune")
JUPITER_MOONS = ("Io", "Europa", "Ganymede", "Callisto")
SATURN_MOONS = {"Mimas": 0, "Enceladus": 1, "Tethys": 2, "Dione": 3, "Rhea": 4, "Titan": 5, "Iapetus": 7}  # number in TASS

# VSOP87's own axes to the equator J2000, from the notes that come with the theory
_TO_EQUATOR = np.array([[1.0, 0.000000440360, -0.000000190919], [-0.000000479966, 0.917482137087, -0.397776982902], [0.0, 0.397776982902, 0.917482137087]])
_CHUNK = 2000  # moments at a time, so that a month of them does not fill the memory


@lru_cache(maxsize=1)
def _data() -> dict[str, np.ndarray]:
    with np.load(Path(__file__).with_name("data") / "theory.npz") as f:
        return {k: f[k] for k in f.files}


def planet(name: str, tt: np.ndarray) -> np.ndarray:
    """Seen from the Sun."""
    tt = np.atleast_1d(np.asarray(tt, float))
    if len(tt) > _CHUNK:
        return np.concatenate([planet(name, tt[i : i + _CHUNK]) for i in range(0, len(tt), _CHUNK)])
    axis, power, a, b, c = _data()[f"vsop_{name}"].T
    t = ((tt - J2000) / 365250.0)[:, None]
    parts = a * np.cos(b + c * t) * t**power
    return np.stack([parts[:, axis == k].sum(1) for k in range(3)], axis=1) @ _TO_EQUATOR.T


def earth(tt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(position seen from the Sun, velocity in au a day)."""
    helio, bary = erfa.epv00(np.atleast_1d(np.asarray(tt, float)), 0.0)
    return helio["p"], bary["v"]


def moon(tt: np.ndarray) -> np.ndarray:
    """The Earth's Moon, seen from the centre of the Earth."""
    return erfa.moon98(np.atleast_1d(np.asarray(tt, float)), 0.0)["p"]


def _orbit(size: np.ndarray, lon: np.ndarray, k: np.ndarray, h: np.ndarray, q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Place in an orbit from elements without singularities: k + ih = e exp(i peri), q + ip = sin(i/2) exp(i node)."""
    f = lon + k * np.sin(lon) - h * np.cos(lon)
    for _ in range(8):  # Kepler's equation
        f = f + (lon - f + k * np.sin(f) - h * np.cos(f)) / (1 - k * np.cos(f) - h * np.sin(f))
    c, s = np.cos(f), np.sin(f)
    lag = h * c - k * s
    psi = 1 / (1 + np.sqrt(1 - k * k - h * h))
    x, y = size * (c - k - psi * h * lag), size * (s - h + psi * k * lag)
    return np.stack([x * (1 - 2 * p * p) + y * 2 * p * q, x * 2 * p * q + y * (1 - 2 * q * q), 2 * np.sqrt(1 - q * q - p * p) * (q * y - p * x)], axis=1)


def _tilted(v: np.ndarray, node: float, incl: float) -> np.ndarray:
    co, so, ci, si = np.cos(node), np.sin(node), np.cos(incl), np.sin(incl)
    return v @ np.array([[co, -so * ci, so * si], [so, co * ci, -co * si], [0.0, si, ci]]).T


def jupiter_moon(number: int, tt: np.ndarray) -> np.ndarray:
    """0 Io to 3 Callisto, seen from the centre of Jupiter."""
    tt = np.atleast_1d(np.asarray(tt, float))
    if len(tt) > _CHUNK:
        return np.concatenate([jupiter_moon(number, tt[i : i + _CHUNK]) for i in range(0, len(tt), _CHUNK)])
    d = _data()
    t = tt - 2433282.5
    rows = d["jup_terms"][d["jup_terms"][:, 0] == number]
    turn = rows[:, 3] + rows[:, 4] * t[:, None]
    even, odd = rows[:, 2] * np.cos(turn), rows[:, 2] * np.sin(turn)
    of = [rows[:, 1] == i for i in range(4)]
    first, last = d["jup_span"]
    c = d["jup_slow"][number].copy()
    c[0] /= 2
    slow = np.polynomial.chebyshev.chebval((t / 365.25 - (first + last) / 2) / ((last - first) / 2), c)
    rate = d["jup_rates"][number]
    v = _orbit(even[:, of[0]].sum(1), rate[0] + rate[1] * t + odd[:, of[1]].sum(1) + slow[0], even[:, of[2]].sum(1) + slow[1],
               odd[:, of[2]].sum(1) + slow[2], even[:, of[3]].sum(1) + slow[3], odd[:, of[3]].sum(1) + slow[4])  # fmt: skip
    return _tilted(v, *d["jup_angles"])


class Theory:
    """Planets seen from the Sun and moons seen from their planet, worked out anew for every moment."""

    planet = staticmethod(planet)

    @staticmethod
    def moon(name: str, number: int, tt: np.ndarray) -> np.ndarray:
        return jupiter_moon(number, tt) if name == "jupiter" else saturn_moon(number, tt)


class Smooth(Theory):
    """The same for one planet and a span of time, from smooth curves through few points: much faster, less than 1 km off."""

    def __init__(self, name: str, first_tt: float, last_tt: float):
        from scipy.interpolate import CubicSpline

        self._spline, self._span = CubicSpline, (first_tt, last_tt)
        days = np.arange(first_tt - 1, last_tt + 1.5, 0.5)
        self._planet = CubicSpline(days, planet(name, days))
        self._moons: dict[int, object] = {}

    def planet(self, name: str, tt: np.ndarray) -> np.ndarray:  # type: ignore[override]
        return self._planet(tt)

    def moon(self, name: str, number: int, tt: np.ndarray) -> np.ndarray:  # type: ignore[override]
        if number not in self._moons:
            t = np.arange(self._span[0] - 0.2, self._span[1] + 0.2, 0.5 / 24)
            self._moons[number] = self._spline(t, Theory.moon(name, number, t))
        return self._moons[number](tt)  # type: ignore[operator]


THEORY = Theory()


def saturn_moon(number: int, tt: np.ndarray) -> np.ndarray:
    """Numbered as in SATURN_MOONS, seen from the centre of Saturn."""
    d = _data()
    tt = np.atleast_1d(np.asarray(tt, float))
    t = ((tt - 2444240.0) / 365.25)[:, None]
    terms, rates = d["sat_terms"], d["sat_rates"]
    slow = np.zeros((len(tt), 8))  # the slow part of every moon's longitude, which the others feel
    for m in range(8):
        r = terms[(terms[:, 0] == m) & (terms[:, 13] == 1)]
        slow[:, m] = (r[:, 2] * np.sin(r[:, 3] + r[:, 4] * t)).sum(1)

    def series(eq: int) -> tuple[np.ndarray, np.ndarray]:
        r = terms[(terms[:, 0] == number) & (terms[:, 1] == eq) & (terms[:, 13] == 0)]
        turn = r[:, 3] + r[:, 4] * t + slow @ r[:, 5:13].T
        return (r[:, 2] * np.cos(turn)).sum(1), (r[:, 2] * np.sin(turn)).sum(1)

    lon = slow[:, number] + rates[number, 0] + rates[number, 1] * t[:, 0] + series(1)[1]
    motion = d["sat_motion"][number] * 365.25 * (1 + series(0)[0])
    gauss, saturn_mass, incl, node = d["sat_const"]
    pull = (gauss * 365.25) ** 2 / saturn_mass * (1 + 1 / d["sat_mass"][number])
    v = _orbit((pull / motion**2) ** (1 / 3), lon, *series(2), *series(3))
    return _tilted(v, np.radians(node), np.radians(incl)) @ _TO_EQUATOR.T
