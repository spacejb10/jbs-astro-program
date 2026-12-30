"""The bright stars that come with the application, for finding out where a picture points. Made by ``tools/pack_stars.py`` from Gaia DR3."""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

import numpy as np

from ..imaging.platematch import Known, vector

FILE = Path(__file__).parent / "data" / "stars.npz"
STEP = 65535.0  # each place is stored as a share of its cell, to 0.06 arcsec
MAG0, MAG_STEP = -2.0, 16.0


def cells() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cells in each band of one degree of declination, number of the first one, and the total last; both per band)."""
    middle = np.radians(np.arange(180) - 89.5)
    across = np.maximum(1, np.round(360 * np.cos(middle))).astype(np.int64)
    return across, np.concatenate([[0], np.cumsum(across)]), np.repeat(np.arange(180), across)


@cache
def _stored() -> tuple[np.ndarray, ...]:
    with np.load(FILE) as z:
        first, ra, dec, mag = z["first"], z["ra"], z["dec"], z["mag"]
    across, start, band = cells()
    wide = 360.0 / across[band]
    left = (np.arange(len(band)) - start[band]) * wide
    return first, ra, dec, mag, band - 90.0, left, wide, vector(left + wide / 2, band - 89.5)


def near(ra: float | None, dec: float | None, degrees: float) -> Known:
    """The stars within ``degrees`` of a place, or of the whole sky without one. Brightest first."""
    first, a, d, mag, low, left, wide, middle = _stored()
    use = np.arange(len(low)) if ra is None or dec is None else np.flatnonzero(middle @ vector(ra, dec) > math.cos(math.radians(min(180.0, degrees + 0.8))))
    if not len(use):
        return Known(np.empty((0, 3)), np.empty(0))
    n = (first[use + 1] - first[use]).astype(np.int64)
    rows = np.repeat(first[use].astype(np.int64) - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
    cell = np.repeat(use, n)
    place = vector(left[cell] + a[rows] / STEP * wide[cell], low[cell] + d[rows] / STEP)
    g = mag[rows] / MAG_STEP + MAG0
    order = np.argsort(g, kind="stable")
    found = Known(place[order], g[order])
    return found if ra is None or dec is None else found.near(vector(ra, dec), degrees)
