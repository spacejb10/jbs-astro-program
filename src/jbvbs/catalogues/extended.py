"""Does a place on the sky lie inside a large galaxy, nebula or cluster? From the list inside the program, so nothing is sent.

The list is the one Plan Tonight uses (OpenNGC, see docs/CREDITS.md): all Messier and Caldwell objects and the brighter or larger others.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..planning.tonight import Target, targets
from .matching import separation_arcsec

MARGIN = 1.2  # catalogued sizes end where the light gets faint, not where it stops
SAME_WAY = 20.0  # degrees between two directions that count as the same
CLEARLY_LONG = 0.6  # shorter over longer side, below which an object has a direction
STARS_ONLY = ("Open cluster", "Globular cluster")  # made of stars: nothing long or wide to take for something else


@dataclass(frozen=True, slots=True)
class Inside:
    target: Target
    same_way: bool | None  # the structure runs along the object. None if either has no direction

    @property
    def what(self) -> str:
        """For example "NGC 891 (galaxy, 13 arcmin long)"."""
        t = self.target
        return f"{t.title} ({t.kind.lower()}, {t.size:.0f} arcmin long)"


def _offset(t: Target, ra: float, dec: float) -> tuple[float, float]:
    """Arcminutes to the east and to the north of the object's centre."""
    turn = (ra - t.ra + 180) % 360 - 180
    return turn * 60 * math.cos(math.radians((dec + t.dec) / 2)), (dec - t.dec) * 60


def inside(ra: float, dec: float, direction: float | None = None) -> Inside | None:
    """The smallest listed object whose outline covers this place (degrees, J2000). ``direction``: of a long structure there,
    degrees from north towards east."""
    best: Target | None = None
    for t in targets():
        if not t.size or t.kind in STARS_ONLY or abs(t.dec - dec) * 60 > t.size * MARGIN:
            continue
        if separation_arcsec(ra, dec, t.ra, t.dec) > 60 * MARGIN * t.size / 2:
            continue
        east, north = _offset(t, ra, dec)
        if t.angle is not None and t.width:
            a = math.radians(t.angle)
            along, across = east * math.sin(a) + north * math.cos(a), east * math.cos(a) - north * math.sin(a)
            if math.hypot(along / t.size, across / t.width) > MARGIN / 2:
                continue
        if best is None or t.size < (best.size or math.inf):
            best = t
    if best is None:
        return None
    long = best.angle is not None and best.width and best.size and best.width / best.size < CLEARLY_LONG
    if direction is None or not long:
        return Inside(best, None)
    return Inside(best, abs((direction - (best.angle or 0.0) + 90) % 180 - 90) <= SAME_WAY)
