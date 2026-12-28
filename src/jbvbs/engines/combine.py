"""Merge findings that several modules made about the same thing."""

from __future__ import annotations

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
# Categories that describe one star's brightness over many frames.
_STELLAR = {Category.TRANSIT, Category.VARIABLE_STAR}


def _rank(c: Candidate) -> tuple[int, int, int]:
    # Discovery only points towards specialists, so it never outranks one of them.
    order = _PRIORITY.index(Category(c.category)) if c.category in _PRIORITY else len(_PRIORITY)
    return (int(c.engine == "discovery"), order, _STRENGTH.get(Quality(c.quality), 3))


def same_thing(a: Candidate, b: Candidate, tolerance_px: float = 6.0) -> bool:
    if a.category == Category.IMAGE_QUALITY or b.category == Category.IMAGE_QUALITY:
        # Frame-wide findings have no position: duplicates only when they name the same condition.
        return a.category == b.category and a.dedupe_key == b.dedupe_key
    if same_line(a, b, tolerance_px):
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
            if earlier is not None and same_thing(earlier, c):
                continue
            store.unmerge_candidate(c.id, "The finding it was merged into was not found at this place in the latest run")
        primary = next((k for k in kept if k.engine != c.engine and same_thing(k, c)), None)
        if primary is None or primary.id is None or c.id is None or c.status != Status.NEW:
            kept.append(c)
            continue
        why = f"{c.uid} ({c.engine}) describes the same source as {primary.uid} ({primary.engine})"
        store.merge_candidate(c.id, primary.id, why)
        merged += 1
    return merged
