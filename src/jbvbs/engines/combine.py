"""Merge findings that several modules made about the same thing."""

from __future__ import annotations

import math

from ..core.identity import distance_px, same_line
from ..core.models import Candidate, Category, Quality, Status
from ..core.store import Store

# Which report is kept when two describe the same thing: the most specific one.
_PRIORITY = [
    Category.TRANSIT,
    Category.VARIABLE_STAR,
    Category.MOVING_OBJECT,
    Category.SATELLITE,
    Category.TRANSIENT,
    Category.SENSOR_DEFECT,
    Category.COSMIC_RAY,
    Category.IMAGE_QUALITY,
    Category.ANOMALY,
]
_STRENGTH = {Quality.HIGH: 0, Quality.MEDIUM: 1, Quality.LOW: 2}
MOTION_DAYS = 0.5  # further apart in time, the path of an asteroid near the Earth is no straight line any more
SAME_MOTION = 0.1  # share of the speed by which two tracks of one object may differ
MOTION_ARCSEC = 10.0  # the sky positions of two pointings may be off by this
MOTION_DRIFT = 0.05  # and the place by this share of the way between them
STAR_ARCSEC = 4.0  # one star in exposures through two filters
# Categories that describe one star's brightness over many frames.
_STELLAR = {Category.TRANSIT, Category.VARIABLE_STAR}


def _rank(c: Candidate) -> tuple[int, int, int, int]:
    # Discovery only points towards specialists, so it never outranks one of them.
    order = _PRIORITY.index(Category(c.category)) if c.category in _PRIORITY else len(_PRIORITY)
    return (int(c.engine == "discovery"), order, _STRENGTH.get(Quality(c.quality), 3), -len(c.sightings) if c.category == Category.MOVING_OBJECT else 0)


def on_path(moving: Candidate, other: Candidate, tolerance_px: float) -> bool:
    """Whether a finding of a few exposures is a moving object that happened to be there: it lies on it in every one of them.

    Something that moves looks like a source that comes and goes at each place it passes. The other way round proves nothing, so only
    what cannot tell motion itself is asked.
    """
    if moving.category != Category.MOVING_OBJECT or other.category not in (Category.TRANSIENT, Category.ANOMALY) or not other.sightings:
        return False
    if "added_up" in moving.extra:  # too faint for single exposures: its places are calculated, so nothing seen in one exposure is it
        return False
    track = {s.exposure_id: s for s in moving.sightings if s.x is not None and s.y is not None}
    wide = next((m.value for m in moving.measurements if m.name == "Width relative to the stars"), None)
    reach = tolerance_px * min(max(1.0, wide if isinstance(wide, (int, float)) else 1.0), 4.0)
    for s in other.sightings:
        at = track.get(s.exposure_id)
        if at is None or s.x is None or s.y is None or math.hypot(at.x - s.x, at.y - s.y) > reach:  # type: ignore[operator]
            return False
    return True


def _sky_path(c: Candidate) -> tuple[float, float, float, float, float] | None:
    """(time, RA, Dec, motion in RA times cos(Dec), motion in Dec) in days and degrees: a straight line through the first and last half."""
    if c.category != Category.MOVING_OBJECT:
        return None
    at = sorted((s.jd_utc_mid, s.values["ra_deg"], s.values["dec_deg"]) for s in c.sightings
                if s.jd_utc_mid is not None and s.values.get("ra_deg") is not None and s.values.get("dec_deg") is not None)  # fmt: skip
    if len(at) < 4 or at[-1][0] <= at[0][0]:
        return None
    ra0, half = at[0][1], len(at) // 2
    parts = []
    for part in (at[:half], at[-half:]):
        parts.append([sum(v) / half for v in zip(*((t, (ra - ra0 + 180) % 360 - 180, dec) for t, ra, dec in part), strict=True)])
    (t1, x1, y1), (t2, x2, y2) = parts
    if t2 <= t1:
        return None
    shrink = math.cos(math.radians((y1 + y2) / 2))
    return (t1 + t2) / 2, ra0 + (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / (t2 - t1) * shrink, (y2 - y1) / (t2 - t1)


def same_motion(a: Candidate, b: Candidate) -> bool:
    """Whether two tracks at different times, as after the telescope was pointed anew, are one object going on along its path in the sky.

    Both must move alike, to within a tenth, and each must lead to the place of the other.
    """
    p, q = _sky_path(a), _sky_path(b)
    if p is None or q is None or {s.exposure_id for s in a.sightings} & {s.exposure_id for s in b.sightings}:
        return False
    speed, other, dt = math.hypot(p[3], p[4]), math.hypot(q[3], q[4]), q[0] - p[0]
    if abs(dt) > MOTION_DAYS or math.hypot(p[3] - q[3], p[4] - q[4]) > SAME_MOTION * max(speed, other):
        return False
    east = ((q[1] - p[1] + 180) % 360 - 180) * math.cos(math.radians((p[2] + q[2]) / 2))
    north = q[2] - p[2]
    room = MOTION_ARCSEC / 3600 + MOTION_DRIFT * speed * abs(dt)
    return all(math.hypot(east - v[3] * dt, north - v[4] * dt) <= room for v in (p, q))


def arcsec_between(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Small distances only."""
    return 3600 * math.hypot(((ra2 - ra1 + 180) % 360 - 180) * math.cos(math.radians((dec1 + dec2) / 2)), dec2 - dec1)


def same_dip(a: Candidate, b: Candidate) -> bool:
    """One dip of one star, seen through two filters at the same time."""
    if a.category != Category.TRANSIT or b.category != Category.TRANSIT or a.extra.get("group") == b.extra.get("group"):
        return False
    p, q = a.extra.get("box"), b.extra.get("box")
    if not p or not q or a.ra_deg is None or a.dec_deg is None or b.ra_deg is None or b.dec_deg is None:
        return False
    return arcsec_between(a.ra_deg, a.dec_deg, b.ra_deg, b.dec_deg) <= STAR_ARCSEC and abs(p["mid"] - q["mid"]) <= min(p["duration"], q["duration"]) / 2


def same_thing(a: Candidate, b: Candidate, tolerance_px: float = 6.0) -> bool:
    if a.category == Category.IMAGE_QUALITY or b.category == Category.IMAGE_QUALITY:
        # Frame-wide findings have no position: duplicates only when they name the same condition.
        return a.category == b.category and a.dedupe_key == b.dedupe_key
    if same_line(a, b, tolerance_px):
        return True
    if on_path(a, b, tolerance_px) or on_path(b, a, tolerance_px):
        return True
    distance = distance_px(a, b)
    if distance is None or distance > tolerance_px:
        return False
    if a.category in _STELLAR and b.category in _STELLAR:
        return True
    # Require most of the smaller sighting list to be shared, so a cosmic ray that happens to land
    # near a variable star in one frame is not swallowed by it.
    sa, sb = set(a.exposure_ids), set(b.exposure_ids)
    return len(sa & sb) >= 0.5 * max(len(sa), len(sb))


def merge_duplicates(store: Store, dataset_id: int, parent_run_id: int) -> int:
    """Link duplicates to the most specific finding. Nothing is deleted and user decisions are kept."""
    found = sorted(store.candidates(dataset_id, run_id=parent_run_id, include_merged=True), key=_rank)
    by_id = {c.id: c for c in found}
    kept: list[Candidate] = []
    merged = 0
    for c in found:
        if c.merged_into is not None and c.id is not None:
            # Merged by an earlier run. If the finding it was merged into did not come up again, it must reappear.
            earlier = by_id.get(c.merged_into)
            if earlier is not None and (same_thing(earlier, c) or same_motion(earlier, c) or same_dip(earlier, c)):
                continue
            store.unmerge_candidate(c.id, "The finding it was merged into was not found at this place in the latest run")
        primary = next((k for k in kept if (same_thing(k, c) if k.engine != c.engine else same_motion(k, c) or same_dip(k, c))), None)
        if primary is None or primary.id is None or c.id is None or c.status != Status.NEW:
            kept.append(c)
            continue
        why = f"{c.uid} ({c.engine}) describes the same source as {primary.uid} ({primary.engine})"
        store.merge_candidate(c.id, primary.id, why)
        merged += 1
    return merged
