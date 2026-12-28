"""How the brightness of a known star or planet system usually changes around a predicted event.

Real measurements by a space telescope, laid over each other with the catalogue's period: TESS (a month without breaks) for
what repeats within days, Gaia (some dozen moments from 2014 to 2017) for the slower stars and as the second choice.
Planets also have the dip that the published depth and duration lead to. That one is calculated, and whoever shows it
has to say so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import tess
from .client import CatalogueError, Client
from .events import ECLIPSE, TRANSIT, Known
from .services import GAIA_VIZIER, parse_vizier_tsv

RADIUS_ARCSEC = 5
GAIA_JD0 = 2455197.5
GAIA_LATE_S = 88.0  # Gaia dates in barycentric coordinate time, which was this much ahead of UTC in 2014 to 2017
MIN_POINTS = 8
TESS_LATE_S = 69.2  # TESS dates in TDB, the star list in UTC
TESS_PERIOD = 13.0  # days; two rounds must fit into the month of measurements
TESS_ECLIPSE_PERIOD = 60.0  # an eclipse is worth showing when a single one was caught
REPEATS = 0.5  # share of the changes that must follow the period, or the graph would only show drifts and noise


@dataclass(slots=True)
class Measured:
    """Real measurements, by distance from the predicted event nearest to each."""

    days: np.ndarray  # from the predicted moment
    jd: np.ndarray
    value: np.ndarray  # Gaia: G magnitude. TESS: brightness, with 1 = the median
    err: np.ndarray | None = None
    sector: int = 0  # of TESS; 0 for Gaia

    def near(self, days: float) -> int:
        return int((np.abs(self.days) < days).sum())


def _read(text: str) -> list[list[float]]:
    """[JD, magnitude, error] of the brightest source. An empty list is a valid answer: Gaia published nothing."""
    found: dict[str, list[list[float]]] = {}
    for r in parse_vizier_tsv(text):
        try:
            t, mag, ratio = float(r["TimeG"] or ""), float(r["Gmag"] or ""), float(r["RFG"] or "")
        except ValueError:
            continue  # a pass without a usable measurement
        if ratio > 0 and all(map(math.isfinite, (t, mag, ratio))):
            found.setdefault(r["Source"] or "", []).append([GAIA_JD0 + t - GAIA_LATE_S / 86400, mag, 1.0857 / ratio])
    if not found:
        return []
    return min(found.values(), key=lambda rows: float(np.median([m for _, m, _ in rows])))


def _folded(jd: np.ndarray, e: Known) -> np.ndarray:
    turns = (jd - e.t0) / e.period
    return (turns - np.round(turns)) * e.period


def repeats(days: np.ndarray, value: np.ndarray, period: float, bins: int = 40) -> float:
    """Share of the changes in brightness that comes back every period: 1 = all, about 0 = noise or drifts."""
    total = float(np.var(value))
    if total == 0:
        return 0.0
    slot = np.clip(((days / period + 0.5) * bins).astype(int), 0, bins - 1)
    rest = np.concatenate([value[slot == b] - np.median(value[slot == b]) for b in np.unique(slot)])
    return 1 - float(np.mean(rest**2)) / total


def from_tess(client: Client, e: Known) -> Measured | None:
    """The first sector that shows the event. For a star only when the changes really follow its period."""
    spare = None
    for sector, rows in tess.curves(client, e.ra, e.dec):
        jd = rows[:, 0] - (0 if e.kind == TRANSIT else TESS_LATE_S / 86400)
        days = _folded(jd, e)
        if e.kind == TRANSIT:
            found = Measured(days, jd, rows[:, 2], sector=sector)
            if found.near((e.duration or 0.1) / 2) >= 3:
                return found
            continue
        for column in (1, 2):  # with drifts removed only as the second choice: that also removes slow changes of the star
            if repeats(days, rows[:, column], e.period) >= REPEATS:
                found = Measured(days, jd, rows[:, column], sector=sector)
                if found.near(0.03 * e.period) >= 3:
                    return found
                spare = spare or found
                break
    return spare if e.kind != ECLIPSE or e.period <= TESS_PERIOD else None


def measurements(client: Client, e: Known) -> Measured | None:
    """Real measurements of the star, from the better suited telescope. None when neither has any that show something."""
    ways = [from_gaia]
    if e.kind == TRANSIT:
        ways = [from_tess]  # Gaia's few moments almost never hit a transit
    elif e.period <= TESS_PERIOD:
        ways = [from_tess, from_gaia]
    elif e.kind == ECLIPSE and e.period <= TESS_ECLIPSE_PERIOD:
        ways = [from_gaia, from_tess]
    spare, problem = None, None
    for way in ways:
        try:
            found = way(client, e)
        except CatalogueError as exc:
            problem = problem or exc
            continue
        if found is not None:
            if e.kind != ECLIPSE or found.near(0.03 * e.period) >= 2:
                return found
            spare = spare or found
    if spare is None and problem is not None:
        raise problem
    return spare


def from_gaia(client: Client, e: Known) -> Measured | None:
    """Asks VizieR for the Gaia measurements at the star's position. None when there are too few."""
    params = {"-source": "I/355/epphot", "-out": "Source,TimeG,Gmag,RFG", "-out.max": "2000",
              "-c": f"{e.ra:.5f} {e.dec:+.5f}", "-c.rs": str(RADIUS_ARCSEC)}  # fmt: skip
    rows = np.array(client.fetch(GAIA_VIZIER, params, _read).payload, float).reshape(-1, 3)
    if len(rows) < MIN_POINTS:
        return None
    return Measured(_folded(rows[:, 0], e), rows[:, 0], rows[:, 1], rows[:, 2])


def covered(distance: np.ndarray, ratio: float) -> np.ndarray:
    """Share of an evenly bright disc of radius 1 that a dark disc of radius ``ratio`` < 1 hides at this distance."""
    z = np.abs(np.asarray(distance, float))
    out = np.where(z <= 1 - ratio, ratio**2, 0.0)
    edge = (z > 1 - ratio) & (z < 1 + ratio)
    x = z[edge]
    a = np.arccos(np.clip((x**2 + ratio**2 - 1) / (2 * x * ratio), -1, 1))
    b = np.arccos(np.clip((x**2 + 1 - ratio**2) / (2 * x), -1, 1))
    corner = 0.5 * np.sqrt(np.clip((-x + ratio + 1) * (x + ratio - 1) * (x - ratio + 1) * (x + ratio + 1), 0, None))
    out[edge] = (ratio**2 * a + b - corner) / np.pi
    return out


def expected_dip(e: Known, points: int = 401) -> tuple[np.ndarray, np.ndarray] | None:
    """(days from the middle, brightness with 1 outside) for a transit, or None when depth or duration are not published."""
    if e.kind != TRANSIT or not e.duration or not e.change or not 0 < e.change < 0.9:
        return None
    ratio = e.ratio if e.ratio and 0 < e.ratio < 0.95 else math.sqrt(e.change)
    miss = abs(e.impact) if e.impact is not None and abs(e.impact) < 1 + ratio - 0.01 else 0.0
    t = np.linspace(-1.0, 1.0, points) * e.duration
    path = (2 * t / e.duration) ** 2 * ((1 + ratio) ** 2 - miss**2)
    hidden = covered(np.sqrt(miss**2 + path), ratio)
    return t, 1 - e.change * hidden / hidden.max()
