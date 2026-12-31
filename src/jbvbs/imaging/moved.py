"""Stars that stand somewhere else on the old plate than in the user's picture.

Gaia says which stars of the field move, and how fast. A star is reported only if it was found in both pictures, near the places
that follow from this, and if the step between the two places found is the expected one. The step is measured, the speed is Gaia's.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..catalogues.matching import move
from ..catalogues.survey import GAIA_EPOCH, Mover
from .visible import Lights

LEAST = 3.0  # arcsec: smaller steps are lost in the blur of the plate
TIMES_MISS = 4.0  # and at least so many times the scatter of the stars that did not move
NEAR = 2.5  # arcsec around the expected place
WIDE = 0.25  # of its width: the middle of a bright star is less certain, it is burnt into the plate
AGREE = 0.3  # the measured step may differ from the expected one by this share of it, or by ``SLACK``
SLACK = 1.5  # arcsec
ENOUGH = 5  # stars to say how far the picture's written position is off


@dataclass(frozen=True, slots=True)
class Moved:
    star: Mover
    old: tuple[float, float]  # where it was found on the plate, in pixels of the user's picture
    now: tuple[float, float]  # where it was found in the user's picture
    arcsec: float  # between the two, measured
    expected: float  # from Gaia's speed and the two dates


def year(d: date) -> float:
    return d.year + (d.timetuple().tm_yday - 0.5) / 365.25


def shortest(miss: float) -> float:
    """The smallest step that can be told from the scatter, arcsec."""
    return max(LEAST, TIMES_MISS * miss)


def find(p: Any, lights: Lights, theirs: Lights, wcs: Any, fix: np.ndarray, miss: float, movers: Sequence[Mover], then: date, now: date) -> list[Moved]:
    """``p``: the user's picture with ``lights`` in it. ``theirs``: those of the plate, ``wcs`` and ``fix`` as in thennow.Pair.plates. Largest step first."""
    years = year(now) - year(then)
    movers = [m for m in movers if m.speed * abs(years) >= shortest(miss)]
    if not movers or not len(lights.x) or not len(theirs.x):
        return []
    k = p.scale
    ours = np.column_stack([lights.x, lights.y])
    back = np.linalg.inv(fix[:, :2])
    at = (np.column_stack([theirs.x, theirs.y]) - fix[:, 2]) @ back.T
    old = np.column_stack(p.to_pixels(*wcs.all_pix2world(at[:, 0], at[:, 1], 0)))
    inside = np.isfinite(old).all(axis=1)
    old, old_width = old[inside], theirs.width[inside] * math.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600 / k
    if not len(old):
        return []
    new_tree, old_tree = cKDTree(ours), cKDTree(old)

    def places(d: date) -> np.ndarray:
        return np.column_stack(p.to_pixels(*np.transpose([move(m.ra, m.dec, m.pm_ra, m.pm_dec, year(d) - GAIA_EPOCH) for m in movers])))

    ends, starts = places(now), places(then)
    known = np.isfinite(ends).all(axis=1) & np.isfinite(starts).all(axis=1)
    movers = [m for m, ok in zip(movers, known, strict=True) if ok]
    ends, starts = ends[known], starts[known]
    if not movers:
        return []
    off = np.zeros(2)  # the picture's position may be a little wrong everywhere
    d, i = new_tree.query(ends, distance_upper_bound=2 * NEAR / k)
    if np.isfinite(d).sum() >= ENOUGH:
        off = np.median(ours[i[np.isfinite(d)]] - ends[np.isfinite(d)], axis=0)
    reach = max(NEAR / k, 1.5)
    out = []
    for m, end, start in zip(movers, ends + off, starts + off, strict=True):
        a, i_new = new_tree.query(end)
        b, i_old = old_tree.query(start)
        if a > max(reach, WIDE * lights.width[i_new]) or b > max(reach, WIDE * old_width[i_old]):
            continue
        here, there, want = ours[i_new], old[i_old], end - start
        expected = float(np.hypot(*want))
        if np.hypot(*(here - there - want)) > max(AGREE * expected, min(SLACK / k, 0.5 * expected)):
            continue
        # A star that stands still at either place would look the same.
        still = min(0.4 * expected, reach)
        if old_tree.query(here)[0] < still or new_tree.query(there)[0] < still:
            continue
        out.append(Moved(m, (float(there[0]), float(there[1])), (float(here[0]), float(here[1])), float(np.hypot(*(here - there))) * k, expected * k))
    return sorted(out, key=lambda s: -s.arcsec)
