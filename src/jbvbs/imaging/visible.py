"""Is a catalogued object really visible in this picture, or only listed there? For the Deep Sky page.

Everything that stands out from the sky is detected once. A galaxy counts as seen if something was detected at its place
that is not a known star. Nothing here measures brightness: the answer is only yes, no or unsure.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import background
from .sources import _extract

SEEN, NOT_SEEN, UNSURE = "seen", "not seen", "unsure"
WORDS = {
    SEEN: "Visible in this image",
    NOT_SEEN: "Not visible in this image",
    UNSURE: "Cannot tell: a star or nebula is in the way",
    "": "Not checked",
}
PLACE_ARCSEC = 3.0  # catalogue places of small galaxies are good to about this
MAX_ARCSEC = 12.0
WIDER = 1.3  # times the width of the stars: spread out like a galaxy


@dataclass(slots=True)
class Lights:
    """Everything detected, in full pixels of the picture."""

    x: np.ndarray
    y: np.ndarray
    width: np.ndarray  # FWHM in pixels
    typical: float  # width of an ordinary star, NaN if there are too few


def detect(plane: np.ndarray, scale: int = 1) -> Lights:
    """``plane``: float32, may be changed. ``scale``: full pixels per pixel of the plane."""
    missing = ~np.isfinite(plane)
    missing |= plane == 0  # stacks have empty borders
    mask = missing if missing.any() else None
    if mask is not None:
        if mask.mean() > 0.9:
            return Lights(*(np.empty(0) for _ in range(3)), float("nan"))
        plane = np.where(mask, np.float32(np.median(plane[~mask][::97])), plane)
    data = np.ascontiguousarray(plane, dtype=np.float32)
    bkg = background.fit(data, mask)
    data = data - bkg.back(dtype=np.float32)
    rms = bkg.rms(dtype=np.float32)
    floor = float(np.median(rms)) * 0.1 or 1e-12  # parts without any noise, for example cut-off black
    found = _extract(data, np.maximum(rms, floor), mask, [])
    width = 2 * np.sqrt(np.log(2) * (found["a"] ** 2 + found["b"] ** 2))
    found, width = found[width > 1.0], width[width > 1.0]  # single hot pixels
    k = (scale - 1) / 2
    typical = float(np.median(width)) * scale if len(width) >= 10 else float("nan")
    return Lights(found["x"] * scale + k, found["y"] * scale + k, width * scale, typical)


@dataclass(slots=True)
class Place:
    """An object to look for, or one that may be in the way. All in pixels."""

    x: float
    y: float
    size: float = 0.0  # longer side
    star: bool = False  # surely a star, not only a point listed by Gaia


def judge(lights: Lights, places: Sequence[Place], arcsec_per_px: float, points: Sequence[Place], clouds: Sequence[Place]) -> list[str]:
    """One answer per place. ``points`` are the entries of the star catalogue, ``clouds`` the nebulae in the field."""
    if not len(lights.x):
        return [NOT_SEEN] * len(places)
    tree = cKDTree(np.column_stack([lights.x, lights.y]))
    stars = cKDTree([(p.x, p.y) for p in points]) if points else None
    out = []
    for p in places:
        least = max(PLACE_ARCSEC / arcsec_per_px, 1.5)
        reach = min(max(least, 0.15 * p.size), max(least, MAX_ARCSEC / arcsec_per_px))
        gap, i = tree.query((p.x, p.y), distance_upper_bound=reach)
        if not math.isfinite(gap):
            out.append(NOT_SEEN)
        elif any(math.hypot(p.x - c.x, p.y - c.y) < c.size / 2 for c in clouds):
            out.append(UNSURE)  # a knot of the nebula looks the same
        else:
            out.append(_who(lights, int(i), stars, points, arcsec_per_px))
    return out


def _who(lights: Lights, i: int, stars: cKDTree | None, points: Sequence[Place], arcsec_per_px: float) -> str:
    if stars is None:  # without a list of stars nothing excludes one
        return SEEN if lights.width[i] > WIDER * lights.typical else UNSURE
    near = stars.query_ball_point((lights.x[i], lights.y[i]), max(1.5, 2.0 / arcsec_per_px))
    if not near:
        return SEEN
    if any(points[j].star for j in near):
        return UNSURE
    return SEEN if lights.width[i] > WIDER * lights.typical else UNSURE
