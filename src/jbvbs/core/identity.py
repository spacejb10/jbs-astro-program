"""Is a finding the same thing as one that is already stored? Plain geometry on the original exposures.

Raw pixel positions in shared exposures do not depend on the reference frame, which changes when exposures are added.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .models import Candidate, Category

SAME_PX = 8.0  # raw px: about one star width, so two things closer than this could not have been told apart
SAME_ARCSEC = 3.0  # with no exposure in common; plate solutions of one field agree far better than this
_FIXED_SKY = {Category.VARIABLE_STAR, Category.TRANSIT, Category.TRANSIENT}


def distance_px(a: Candidate, b: Candidate) -> float | None:
    """Median RAW-pixel separation over the exposures both were seen in; None if not comparable."""
    for c in (a, b):
        ids = [s.exposure_id for s in c.sightings]
        if len(set(ids)) < len(ids):
            return None  # a map of many places in one frame is not one thing with a position
    pos = {s.exposure_id: (s.x, s.y) for s in a.sightings if s.x is not None and s.y is not None}
    d = []
    for s in b.sightings:
        if s.exposure_id in pos and s.x is not None and s.y is not None:
            x, y = pos[s.exposure_id]
            d.append(math.hypot(x - s.x, y - s.y))  # type: ignore[operator]
    if not d:
        return None
    d.sort()
    return d[len(d) // 2]


def same_line(a: Candidate, b: Candidate, tolerance_px: float, tolerance_deg: float = 5.0) -> bool | None:
    """True if, in a shared exposure, the middle of the shorter line lies on the longer one with the same direction.

    A piece of a trail has its centre far from the middle of the whole trail, so centres cannot be compared.
    None if no shared exposure holds a line of both.
    """
    compared = False
    lines = {s.exposure_id: s.shape for s in a.sightings if (s.shape or {}).get("type") == "line"}
    for s in b.sightings:
        if s.exposure_id not in lines or (s.shape or {}).get("type") != "line":
            continue
        ends = [[float(q[k]) for k in ("x1", "y1", "x2", "y2")] for q in (lines[s.exposure_id], s.shape) if q]
        short, long = sorted(ends, key=lambda v: math.hypot(v[2] - v[0], v[3] - v[1]))
        dx, dy = long[2] - long[0], long[3] - long[1]
        ex, ey = short[2] - short[0], short[3] - short[1]
        length, other = math.hypot(dx, dy), math.hypot(ex, ey)
        if length == 0 or other == 0:
            continue
        compared = True
        mx, my = (short[0] + short[2]) / 2 - long[0], (short[1] + short[3]) / 2 - long[1]
        along, across = (mx * dx + my * dy) / length, abs(mx * dy - my * dx) / length
        turned = abs(dx * ey - dy * ex) / (length * other)
        if 0 <= along <= length and across <= tolerance_px and turned <= math.sin(math.radians(tolerance_deg)):
            return True
    return False if compared else None


def _kind(c: Candidate) -> str:
    """The first part of the key names what sort of finding it is; "#2" marks a second one with the same key."""
    return c.dedupe_key.split("#")[0].split(":")[0]


def _sky_arcsec(a: Candidate, b: Candidate) -> float | None:
    if a.ra_deg is None or a.dec_deg is None or b.ra_deg is None or b.dec_deg is None:
        return None
    turn = (a.ra_deg - b.ra_deg + 180) % 360 - 180
    return 3600 * math.hypot(turn * math.cos(math.radians(a.dec_deg)), a.dec_deg - b.dec_deg)


def separation(new: Candidate, old: Candidate) -> float | None:
    """How far apart two findings of one module are: a small number if they are the same thing, infinity if they are
    not, None if nothing can be compared (findings about whole frames, or no exposure in common and no sky position).
    """
    if new.category != old.category or _kind(new) != _kind(old):
        return math.inf
    if new.category == Category.IMAGE_QUALITY:
        return None
    distance = distance_px(new, old)
    on_line = same_line(new, old, SAME_PX)
    if on_line is not None:
        return (distance or 0.0) if on_line else math.inf
    if distance is not None:
        if distance > SAME_PX:
            return math.inf
        shared = len(set(new.exposure_ids) & set(old.exposure_ids))
        # Two moving things can cross in one exposure, so most of the shorter list has to agree.
        return distance if shared >= 0.5 * min(len(new.sightings), len(old.sightings)) else None
    if new.category in _FIXED_SKY:
        sky = _sky_arcsec(new, old)
        if sky is not None:
            return sky if sky <= SAME_ARCSEC else math.inf
    return None


def recognise(new: Sequence[Candidate], old: Sequence[Candidate]) -> dict[int, int]:
    """Index of the stored finding for every new one that is already known. Each stored finding is used once.

    Positions decide. The key, which can hold a position in the reference frame, is used only where they cannot.
    """
    found: dict[int, int] = {}
    apart = {(i, j): separation(n, o) for i, n in enumerate(new) for j, o in enumerate(old)}
    pairs = [(d, new[i].dedupe_key != old[j].dedupe_key, i, j) for (i, j), d in apart.items() if d is not None and d < math.inf]
    taken: set[int] = set()
    for _d, _other_key, i, j in sorted(pairs):
        if i not in found and j not in taken:
            found[i] = j
            taken.add(j)
    for i, n in enumerate(new):
        for j, o in enumerate(old):
            if i not in found and j not in taken and apart[i, j] is None and o.dedupe_key.split("#")[0] == n.dedupe_key:
                found[i] = j
                taken.add(j)
    return found
