"""Pictures of a found moving object, one after the other, with the stars held still. The exposures are only read.

The pictures show measured pixels. Where a single exposure is too faint to show the object, neighbouring exposures are
averaged, and every picture says how many. Nothing is drawn into the pixels here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from ..core.errors import InsufficientData, JbvbsError
from ..core.models import Exposure, Sighting
from ..ingest.reader import plane_scale, read_raw
from .registration import apply_transform, invert

SIDE = 420  # pixels along each side of a picture
MOST = 40  # pictures in one clip
FEWEST = 3
CLEAR = 5.0  # signal-to-noise at which an object is easy to see
ENOUGH = 4  # exposures from which on a hot pixel can be told in an average
SMALLEST = 120  # raw pixels: the least sky to show, so that there are stars around the object


@dataclass(slots=True)
class Clip:
    pictures: list[np.ndarray]  # uint8 (SIDE, SIDE)
    places: list[tuple[float, float]]  # of the object in each picture, from its straight path
    times: list[float]  # JD (UTC), the middle of each picture
    added: int  # exposures averaged into each picture
    raw_px: float  # raw pixels along one side
    left_out: int = 0  # exposures that could not be read or lined up


def share_out(n: int, snr: float | None) -> tuple[int, list[int]]:
    """(exposures per picture, first exposure of each picture). Pictures of several exposures may overlap by half or more."""
    each = 1
    if snr is not None and 0 < snr < CLEAR:
        each = max(ENOUGH, math.ceil((CLEAR / snr) ** 2))
    each = min(max(each, math.ceil(n / MOST)), max(1, n // 2))
    wanted = n if each == 1 else min(MOST, max(2 * n // each - 1, 6))
    return each, sorted({round(v) for v in np.linspace(0, n - each, wanted)})


def path(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Straight motion at constant speed through the places: the coefficients (speed, place at t = 0) of x and of y."""
    return np.polyfit(t, x, 1), np.polyfit(t, y, 1)


def _smoothed(piece: np.ndarray, k: int) -> np.ndarray:
    h, w = piece.shape[0] // k, piece.shape[1] // k
    return piece[: h * k, : w * k].reshape(h, k, w, k).mean(axis=(1, 3), dtype=np.float32)


def without_lone(piece: np.ndarray, apart: int) -> np.ndarray:
    """Hot pixels and cosmic rays filled in from their neighbours, ``apart`` pixels away (2 in a colour mosaic).

    A pixel counts as one if it stands far above the noise, and four times higher above the sky than the brightest of its eight neighbours.
    The light of a star always reaches the neighbours as well.
    """
    v = piece.astype(np.float32)
    ring = np.pad(v, apart, mode="reflect")
    h, w = v.shape
    near = np.stack([ring[apart + dy : apart + dy + h, apart + dx : apart + dx + w] for dy in (-apart, 0, apart) for dx in (-apart, 0, apart) if dx or dy])
    middle, top = np.median(near, axis=0), near.max(axis=0)
    noise = 1.4826 * float(np.median(np.abs(v - middle)))
    sky = np.empty_like(v)
    for j in range(apart):
        for i in range(apart):  # each colour of a mosaic has its own
            sky[j::apart, i::apart] = np.median(v[j::apart, i::apart])
    return np.where((v - middle > 8 * noise) & (v - sky > 4 * (top - sky)), middle, v)


def cut(raw: np.ndarray, bayer: bool, to_raw: np.ndarray, x0: float, y0: float, step: float, side: int = SIDE) -> np.ndarray:
    """The window that begins at (x0, y0) of the reference, ``step`` raw pixels per picture pixel. NaN outside the exposure."""
    if raw.ndim == 3:
        raw, bayer = raw.mean(axis=0, dtype=np.float32), False
    v = x0 + step * (np.arange(side) + 0.5)
    u = y0 + step * (np.arange(side) + 0.5)
    gx, gy = np.meshgrid(v, u)
    rx, ry = apply_transform(to_raw, gx, gy)
    k = max(1, int(step))
    if bayer:
        k = max(2, k + k % 2)  # whole cells of the colour pattern
    left, top = (max(0, int(a.min()) // k * k - 2 * k) for a in (rx, ry))
    right, low = min(raw.shape[1], int(rx.max()) + 3 * k), min(raw.shape[0], int(ry.max()) + 3 * k)
    if right - left < 3 * k or low - top < 3 * k:
        return np.full((side, side), np.nan, np.float32)
    piece = _smoothed(without_lone(raw[top:low, left:right], 2 if bayer else 1), k)
    half = (k - 1) / 2
    return map_coordinates(piece, [(ry - top - half) / k, (rx - left - half) / k], order=1, cval=np.nan).astype(np.float32)


def make(
    exposures: Sequence[Exposure], sightings: Sequence[Sighting], aligned: dict[int, np.ndarray],
    wanted: Callable[[], bool], progress: Callable[[int, int], None] = lambda _i, _n: None,
) -> Clip | None:  # fmt: skip
    """``aligned``: see products.saved_alignment. None when nobody waits for the result any more."""
    seen = [s for s in sightings if s.exposure_id in aligned and None not in (s.x, s.y, s.jd_utc_mid)]
    if len({s.jd_utc_mid for s in seen}) < FEWEST:
        raise InsufficientData(
            "How these exposures lie on each other is no longer stored, so the stars cannot be held still. Run Asteroids and comets again to get it back."
        )
    jd = np.array([s.jd_utc_mid for s in seen], float)
    begin, end = float(jd.min()), float(jd.max())
    placed = np.array([apply_transform(aligned[s.exposure_id], float(s.x), float(s.y)) for s in seen], float)  # type: ignore[arg-type]
    px, py = path(jd - begin, placed[:, 0], placed[:, 1])
    # Exposures between the first and the last sighting are shown too, also those in which the object was not detected.
    use = sorted(
        (e for e in exposures if e.id in aligned and not e.excluded and e.jd_utc_mid is not None and begin - 1e-6 <= e.jd_utc_mid <= end + 1e-6),
        key=lambda e: e.jd_utc_mid or 0.0,
    )
    ends = [(float(np.polyval(px, t)), float(np.polyval(py, t))) for t in (0.0, end - begin)]
    travelled = max(abs(ends[1][0] - ends[0][0]), abs(ends[1][1] - ends[0][1]))
    size = max(SMALLEST * (plane_scale(use[0]) if use else 1), 1.8 * travelled)
    x0, y0 = ((a + b) / 2 - size / 2 for a, b in zip(*ends, strict=True))
    cuts, times, lost = [], [], 0
    for i, e in enumerate(use):
        if not wanted():
            return None
        progress(i, len(use))
        try:
            raw = read_raw(e)
            piece = cut(raw, bool(e.bayer_pattern) and raw.ndim == 2, invert(aligned[e.id]), x0, y0, size / SIDE)  # type: ignore[index]
            del raw
        except (JbvbsError, OSError):
            lost += 1
            continue
        if np.isfinite(piece).mean() < 0.3:
            lost += 1
            continue
        cuts.append(piece - np.nanmedian(piece))
        times.append(float(e.jd_utc_mid or 0))
    if len(cuts) < FEWEST:
        raise InsufficientData("Fewer than three of the exposures could be read, so there is no motion to show.")
    snr = [float(v) for s in seen if isinstance(v := s.values.get("snr"), (int, float)) and math.isfinite(v)]
    each, starts = share_out(len(cuts), float(np.median(snr)) if snr else None)
    pictures, places, middles = [], [], []
    for a in starts:
        pictures.append(average(cuts[a : a + each]))
        middles.append(float(np.mean(times[a : a + each])))
        t = middles[-1] - begin
        places.append(tuple((float(np.polyval(p, t)) - o) * SIDE / size - 0.5 for p, o in ((px, x0), (py, y0))))
    return Clip([*shaded(pictures, places)], places, middles, each, size, lost)


def average(cuts: Sequence[np.ndarray]) -> np.ndarray:
    """The mean of the exposures at each place. From four on, a value far above all others there is left out: with the
    stars held still, a hot pixel or a cosmic ray is at one place in one exposure only. The object is seen in several."""
    if len(cuts) == 1:
        return cuts[0]
    known, total = np.zeros(cuts[0].shape, np.float32), np.zeros(cuts[0].shape, np.float32)
    first, second = (np.full(cuts[0].shape, -np.inf, np.float32) for _ in range(2))
    for c in cuts:
        there = np.isfinite(c)
        known += there
        total += np.where(there, c, 0)
        v = np.where(there, c, -np.inf)
        second = np.maximum(second, np.minimum(first, v))
        first = np.maximum(first, v)
    if len(cuts) >= ENOUGH:
        noise = float(np.median([1.4826 * np.nanmedian(np.abs(c - np.nanmedian(c))) for c in cuts]))
        lone = (known >= ENOUGH) & (first > 5 * noise) & (first - second > np.maximum(5 * noise, 0.5 * first))
        total[lone] -= first[lone]
        known[lone] -= 1
    return np.where(known > 0, total / np.maximum(known, 1), np.nan)


def shaded(pictures: Sequence[np.ndarray], places: Sequence[tuple[float, float]]) -> list[np.ndarray]:
    """8-bit, linear, the same levels for all. White is set by the object, so bright stars may be plain white."""
    noise, peaks = [], []
    for p, (x, y) in zip(pictures, places, strict=True):
        noise.append(1.4826 * float(np.nanmedian(np.abs(p - np.nanmedian(p)))))
        near = p[max(0, round(y) - 5) : max(0, round(y) + 6), max(0, round(x) - 5) : max(0, round(x) + 6)]
        if np.isfinite(near).any():
            peaks.append(float(np.nanmax(near)))
    sigma = float(np.median(noise)) or 1.0
    white = max(8 * sigma, 1.2 * float(np.median(peaks)) if peaks else 0.0)
    black = -2 * sigma
    return [np.rint(np.clip(np.nan_to_num((p - black) / (white - black)), 0, 1) * 255).astype(np.uint8) for p in pictures]
