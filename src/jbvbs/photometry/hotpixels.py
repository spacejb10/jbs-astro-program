"""Which brightness measurements hold light of a hot pixel.

Stars drift over the sensor, hot pixels do not. A hot pixel that enters or leaves a star's aperture looks like a
real change of brightness, so those measurements are flagged. Nothing is subtracted or replaced.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from ..core.errors import JbvbsError
from ..core.models import Exposure
from ..imaging import detector as det
from ..imaging.types import FrameProducts
from ..ingest.reader import default_plane

if TYPE_CHECKING:
    from ..imaging.products import ProductStore

MAX_FRAMES = 24  # hot pixels last, so frames spread over the run are enough
MIN_FRAMES = 5  # with fewer, a pixel hit twice by chance is not told from a hot one
SHARE = 0.5  # raised in at least this share of the frames, as in the cosmic-ray module
NEAREST = 6  # hot pixels considered per star
EDGE_PX = 0.5  # a pixel counts when its centre is this far outside the aperture: part of it is still inside


@dataclass(slots=True)
class HotPixels:
    """Analysis-plane positions, and the typical extra signal of each in that plane (ADU)."""

    x: np.ndarray
    y: np.ndarray
    excess: np.ndarray


def in_plane(
    index: np.ndarray, excess: np.ndarray, width: int, height: int, pattern: str | None, plane: str
) -> HotPixels:
    """Convert raw pixels to the analysis plane. Pixels of other colours do not contribute and are dropped."""
    y, x = np.divmod(index.astype(np.int64), width)
    if not pattern:
        return HotPixels(x.astype(float), y.astype(float), excess.astype(float))
    colour = np.array(list(pattern))[(y % 2) * 2 + x % 2]
    keep = (colour == plane) & (x < width // 2 * 2) & (y < height // 2 * 2)
    # A superpixel is the mean of the real pixels of its colour, so each adds only its share.
    share = pattern.count(plane)
    return HotPixels((x[keep] // 2).astype(float), (y[keep] // 2).astype(float), excess[keep] / share)


def light_in_apertures(hot: HotPixels, x: np.ndarray, y: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """[K,M] extra signal inside each aperture. x, y [M] may hold NaN, which gives 0."""
    out = np.zeros((len(radii), len(x)))
    ok = np.isfinite(x) & np.isfinite(y)
    if len(hot.x) == 0 or not ok.any():
        return out
    reach = float(np.max(radii)) + EDGE_PX
    k = min(NEAREST, len(hot.x))
    distance, which = cKDTree(np.column_stack([hot.x, hot.y])).query(
        np.column_stack([x[ok], y[ok]]), k=np.arange(1, k + 1), distance_upper_bound=reach
    )
    signal = np.append(hot.excess, 0.0)[which]  # a missing neighbour has index len(hot.x)
    for i, r in enumerate(radii):
        out[i, ok] = np.where(distance <= r + EDGE_PX, signal, 0.0).sum(axis=1)
    return out


def typical_excess(index: np.ndarray, lists: Sequence[np.ndarray], needed: int) -> tuple[np.ndarray, np.ndarray]:
    """(raw index, median excess) of the pixels in ``index`` that at least ``needed`` lists hold."""
    rows = [r[np.isin(r["index"], index)] for r in lists]
    every = np.concatenate([r["index"] for r in rows]) if rows else np.empty(0, np.int64)
    if len(every) == 0:
        return np.empty(0, np.int64), np.empty(0)
    excess = np.concatenate([r["excess"] for r in rows]).astype(float)
    order = np.lexsort((excess, every))
    every, excess = every[order], excess[order]
    pixel, start, count = np.unique(every, return_index=True, return_counts=True)
    middle = (excess[start + (count - 1) // 2] + excess[start + count // 2]) / 2
    keep = count >= needed
    return pixel[keep].astype(np.int64), middle[keep]


def find(
    exposures: Sequence[Exposure], frames: dict[int, FrameProducts], reference: Exposure, products: ProductStore,
    progress: Callable[[float, str], None],
) -> tuple[HotPixels | None, str, bool]:  # fmt: skip
    """(hot pixels or None, a note for the user, whether trying again later could give more)."""
    key = det.sensor_key(reference)
    same = [
        e for e in exposures
        if e.id in frames and e.channels == 1 and not e.is_stack and det.sensor_key(e) == key
    ]  # fmt: skip
    unknown = "Hot pixels were not looked for, so one drifting through a star could look like a change: "
    if len(same) < MIN_FRAMES:
        return None, f"{unknown}at least {MIN_FRAMES} single raw exposures are needed.", False
    if len(same) > MAX_FRAMES:
        same = [same[i] for i in np.linspace(0, len(same) - 1, MAX_FRAMES).round().astype(int)]
    library = products.pixel_library()
    try:
        survey = library.survey(same, frames, progress, products.check_cancelled)
        usable = survey.usable
        if len(usable) < MIN_FRAMES:
            return None, f"{unknown}too few exposures showed stars clearly enough to tell the two apart.", False
        needed = max(3, int(np.ceil(SHARE * len(usable))))
        often = np.flatnonzero(survey.bright >= needed)
        lists = [library.lists(survey, e, frames[e.id], products.check_cancelled).bright for e in usable if e.id is not None]
    except (JbvbsError, MemoryError) as exc:
        products.check_cancelled()  # Cancelled is a JbvbsError too
        return None, f"{unknown}{str(exc) or 'not enough free memory.'}", True
    pixel, excess = typical_excess(often, lists, needed)
    hot = in_plane(pixel, excess, reference.width, reference.height, reference.bayer_pattern, default_plane(reference))
    return hot, "", False
