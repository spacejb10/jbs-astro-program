"""When bright radio sources are above the horizon at one place. Radio needs no dark sky, so day and night count alike."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..planetary import tonight, views

Site = tuple[float, float]
STEP = 4 / 1440
MARGIN = 0.0  # degrees above the horizon from which something counts as up


@dataclass(frozen=True, slots=True)
class Source:
    key: str
    name: str
    about: str
    ra: float | None = None  # degrees, J2000; None: it moves, and "key" is what planetary.views calls it
    dec: float = 0.0


# places from SIMBAD; the Milky Way counts by its centre, and by its bright stretch in Cygnus for the northern sky
SOURCES = (
    Source("sun", "The Sun", "The strongest of all. Bursts can be heard with a wire antenna."),
    Source("jupiter", "Jupiter", "Bursts between about 10 and 40 MHz, on some nights only."),
    Source("centre", "Milky Way centre", "Strongest part of the Milky Way's radio glow, and much hydrogen.", 266.4168, -29.0078),
    Source("cygnus", "Milky Way in Cygnus", "Strong hydrogen from several spiral arms, high in the north.", 308.0, 41.3),
    Source("casa", "Cassiopeia A", "Remains of an exploded star. The brightest source outside the solar system at many frequencies.", 350.85, 58.815),
    Source("cyga", "Cygnus A", "A galaxy with a very active black hole, about 750 million light years away.", 299.8682, 40.7339),
    Source("taua", "Taurus A (Crab)", "Remains of the supernova of 1054, with a pulsar in it.", 83.6331, 22.0145),
    Source("vira", "Virgo A (M 87)", "The galaxy whose black hole was the first to be pictured.", 187.7059, 12.3911),
    Source("cena", "Centaurus A", "The nearest bright radio galaxy. For the southern sky.", 201.3651, -43.0191),
)
SOURCE = {s.key: s for s in SOURCES}


def unit(ra: float, dec: float) -> np.ndarray:
    a, d = np.radians(ra), np.radians(dec)
    return np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])


def height_at(ra: float, dec: float, jd: np.ndarray, site: Site) -> np.ndarray:
    """Degrees above the horizon of a place among the stars."""
    jd = np.atleast_1d(np.asarray(jd, float))
    return tonight.height_of(np.broadcast_to(unit(ra, dec), (len(jd), 3)), jd, site)


def height(s: Source, jd: np.ndarray, site: Site) -> np.ndarray:
    jd = np.atleast_1d(np.asarray(jd, float))
    if s.ra is not None:
        return height_at(s.ra, s.dec, jd, site)
    few = np.linspace(jd[0], jd[-1] + 1e-6, max(2, int((jd[-1] - jd[0]) * 8) + 2))
    d = views.direction(s.key, few)
    return tonight.height_of(np.stack([np.interp(jd, few, d[:, k]) for k in range(3)], axis=1), jd, site)


@dataclass(slots=True)
class Up:
    source: Source
    now: float
    spans: list[tuple[float, float]]  # while it is up, within the time looked at
    top: float  # degrees at its highest
    top_at: float
    start: float
    end: float

    @property
    def always(self) -> bool:
        return len(self.spans) == 1 and self.spans[0][0] <= self.start and self.spans[0][1] >= self.end

    @property
    def never(self) -> bool:
        return not self.spans


def spans_above(t: np.ndarray, h: np.ndarray, level: float = MARGIN) -> list[tuple[float, float]]:
    """Where h is above the level, with the ends between two steps where a straight line puts them."""
    marks = [x for x, _ in tonight.crossings(t, h, level)]
    edges = [float(t[0]), *marks, float(t[-1])]
    middle = np.interp([(a + b) / 2 for a, b in zip(edges, edges[1:], strict=False)], t, h)
    return [(a, b) for a, b, m in zip(edges, edges[1:], middle, strict=False) if m > level and b > a]


def day(start: float, site: Site, days: float = 1.0) -> list[Up]:
    """Every source over the coming day."""
    t = start + np.arange(0, days + STEP / 2, STEP)
    out = []
    for s in SOURCES:
        h = height(s, t, site)
        i = int(h.argmax())
        out.append(Up(s, float(h[0]), spans_above(t, h), float(h[i]), float(t[i]), float(t[0]), float(t[-1])))
    return out
