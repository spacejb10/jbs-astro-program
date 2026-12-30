"""Single raw pixels: which are sharper than starlight can be, which are dark, and how often each one is.

Shared by the cosmic-ray and forensics modules. Everything here is in RAW sensor pixels; for a colour camera every
pixel is compared with the sky level of its own colour, so the Bayer pattern itself never looks like a signal.

Method for bright pixels, in the spirit of L.A.Cosmic (van Dokkum 2001, PASP 113, 1420). Starlight is blurred by the
air and the optics before it reaches the pixels, so for any pixel of any star the mean of two OPPOSITE neighbours is
at least a fraction r of the pixel itself. (For a Gaussian image of a given FWHM w, r = exp(-4 ln2 d^2 / w^2) at
distance d, reached when the star is centred on the pixel; off-centre, wider and overlapping stars all give more.)
A cosmic-ray hit or a hot pixel was never blurred and has no such floor. L.A.Cosmic uses one Laplacian plus a "fine
structure" ratio with fixed limits that are known to need changing for undersampled images. Here the second
derivative is taken separately along four directions, so that thin tracks count as sharp too, and the limit r is
measured on the stars of the same frame, per direction and per position in the colour cell. That does the job of the
fine-structure test without assuming a star profile, a sampling or star colours.

A saturated star breaks the assumption: its core is cut off flat, and unequally in each colour, so its pixels can look
sharper than starlight. ``saturated_stars`` therefore finds the clipped stars on the raw pixels and measures how far
each one reaches. A clipped particle hit is told from a star by its surroundings: a star is wrapped in its own light.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import binom, norm

from ..core import hardware, threads
from ..core.errors import Cancelled, FitsReadError, JbvbsError
from ..core.models import Exposure
from ..ingest.headers import separation_deg
from ..ingest.reader import read_raw
from . import sources as src
from .cache import DiskCache
from .grouping import short_side_deg
from .products import PRODUCTS_VERSION
from .types import FrameGroup, FrameProducts

OTHER_FIELD = 0.3  # share of the short side beyond which two pointings are different fields, as in grouping

Progress = Callable[[float, str], None]
Check = Callable[[], None]  # raises Cancelled

PIXELS_VERSION = 3  # raise when anything below changes the result: older cache files are then ignored

BLOCK = 64  # raw px. 1024 pixels of one colour are sampled per block: level good to 0.04 sigma, noise to 2 %
STRIP = 64  # rows handled at a time; must be even so that the colour pattern starts afresh in each strip
HALF = 5  # half-width of the 11 x 11 window used for the local level: 24 to 36 pixels of each colour
EDGE = HALF + 1  # pixels this close to the border have no full window and are not tested
MIN_SIDE = 2 * BLOCK

LOW_SIGMA = 4.0  # a pixel this significant counts as "raised" (or "dark") when frames are compared
_PRE_SIGMA = 3.0  # cheap first look, deliberately looser than the real test
SHARP_MARGIN = 0.6  # neighbours must be below this share of what the sharpest stars show. Guards against stars
# that are somewhat sharper than the calibration percentile, and against noise in that percentile
STAR_PERCENTILE = 5.0  # "sharpest stars": not the minimum, which one hot pixel in the star list would decide
MIN_CAL_STARS = 20  # a 5th percentile of fewer values is meaningless
_CAL_SNR = 50.0  # the ratio of a calibration star then carries only a few per cent of noise
_CAL_PIXEL_SIGMA = 20.0
_CAL_OFFSET = 0.75  # raw px between star centre and pixel centre: only well-centred stars show the lowest ratio
HALO_SHARE = 0.03  # of the clipped height: a star shows more than this about half a star width from its centre
STAR_EDGE = 0.02  # a saturated star ends where its light has fallen to this share of the clipped height
MAX_STAR_RADIUS = 250  # raw px
MAX_CLIPPED = 2_000_000  # more clipped pixels than this are an overexposed frame, not stars
MIN_RATIO = 0.10  # if even the sharpest stars leave less than this in the neighbours, stars look like hits

# Extra variance because the local level is a median of n pixels: (pi/2)/n, with n = 24 and 30.
_K_CENTRE = 1.0 + (math.pi / 2) / 24
_K_PAIR = 0.5 + (math.pi / 2) / 30

_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))  # (dy, dx): along the row, along the column, two diagonals
_LEVEL_OF = (1, 2, 3, 3)  # which colour group of the window the neighbours in that direction belong to
_CHUNK = 20_000  # windows of 11 x 11 float32 held at once: about 10 MB

PIXEL_DTYPE = np.dtype(
    [
        ("index", "u4"),  # y * width + x in the raw image
        ("snr", "f4"),  # strength of the sharpness (bright list) or of the deficit (dark list)
        ("excess", "f4"),  # ADU above (dark list: below) the local level of the same colour
        ("sigma", "f4"),  # noise of one pixel here, ADU
        ("value", "f4"),  # the stored value, ADU
    ]
)


# ---- statistics --------------------------------------------------------------------------------------
def noise_tail(sigma: float) -> float:
    """Upper limit on the chance that Gaussian noise makes one pixel pass the sharpness test at ``sigma``.

    Four directions are looked at, so the single-sided tail is multiplied by four. In fact two of them must pass
    together, which makes the true rate lower.
    """
    return min(1.0, 4.0 * float(norm.sf(sigma)))


def threshold_for(n_pixels: float, false_alarms: float) -> float:
    """The sigma at which ``n_pixels`` tests of pure Gaussian noise give at most ``false_alarms`` events."""
    if n_pixels <= 0:
        return LOW_SIGMA
    return float(norm.isf(min(0.5, false_alarms / (4.0 * n_pixels))))


def repeats_needed(n_frames: int, p: float, trials: float, false_alarms: float = 0.01) -> int | None:
    """Smallest k for which ``trials`` pixels with chance ``p`` per frame give under ``false_alarms`` cases of
    k or more in ``n_frames``. None when even all frames together would not be convincing."""
    for k in range(1, n_frames + 1):
        if trials * float(binom.sf(k - 1, n_frames, p)) < false_alarms:
            return k
    return None


def second_largest(v: np.ndarray) -> np.ndarray:
    """Second largest of four columns.

    One freak neighbour (a dead pixel beside a star) spoils one direction only, so it cannot create an event. A
    thin track is smooth along itself but sharp in the other directions, so it is still found.
    """
    a, b, c, d = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    high = np.minimum(np.maximum(a, b), np.maximum(c, d))
    return np.maximum(high, np.maximum(np.minimum(a, b), np.minimum(c, d)))


def block_stats(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(median, clipped rms) of each row of ``v``. An rms of 0 means the values are (almost) all identical."""
    clean = bool(np.isfinite(v).all())
    median = np.median if clean else np.nanmedian
    percentile = np.percentile if clean else np.nanpercentile
    middle = np.asarray(median(v, axis=1), np.float32)
    d = np.abs(v - middle[:, None])
    # The 90th percentile helps where noise is below one digital step and the median deviation is exactly 0.
    start = np.maximum(1.4826 * median(d, axis=1), percentile(d, 90, axis=1) / 1.645)
    keep = d <= 4 * start[:, None]
    squares = np.where(keep, d, 0).astype(np.float64) ** 2
    return middle, np.sqrt(squares.sum(axis=1) / np.maximum(1, keep.sum(axis=1))).astype(np.float32)


def raw_gain(e: Exposure, p: FrameProducts) -> float | None:
    """Electrons per STORED ADU of one raw pixel. EGAIN refers to native ADC units, and padding 12/14-bit data to
    16 bits multiplies the stored values by ``adu_step``."""
    return e.egain / max(1, p.adu_step) if e.egain and e.egain > 0 else None


def gain_note(e: Exposure, p: FrameProducts) -> str:
    """Which gain the noise model and any electron counts rest on, in words."""
    gain = raw_gain(e, p)
    if gain is None:
        return (
            "No electronic gain (EGAIN) is recorded, so signals stay in ADU and photon noise was replaced by the "
            "scatter of the surrounding pixels."
        )
    text = f"Gain used: {gain:.4g} electrons per stored ADU (EGAIN {e.egain:g}"
    if p.adu_step > 1:
        text += f" divided by {p.adu_step}, because the stored values are native values multiplied by {p.adu_step}"
    return text + ")."


# ---- colour cell ---------------------------------------------------------------------------------------
def phases(bayer: bool) -> list[tuple[int, int]]:
    """(row, column) of each position in the colour cell. A mono sensor has a single one."""
    return [(0, 0), (0, 1), (1, 0), (1, 1)] if bayer else [(0, 0)]


def phase_of(y: np.ndarray, x: np.ndarray, bayer: bool) -> np.ndarray:
    return (y % 2) * 2 + x % 2 if bayer else np.zeros(np.shape(y), np.intp)


def window_groups(bayer: bool) -> list[np.ndarray]:
    """Flat indices into the 11 x 11 window for the colours of: the centre (itself left out), its neighbours
    along the row, along the column and on the diagonals."""
    dy, dx = np.mgrid[-HALF : HALF + 1, -HALF : HALF + 1]
    others = (dy != 0) | (dx != 0)
    if not bayer:
        return [np.flatnonzero(others)] * 4
    return [
        np.flatnonzero((dy % 2 == a) & (dx % 2 == b) & others) for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]


# ---- sky level and noise of each colour ------------------------------------------------------------------
def block_starts(n: int) -> np.ndarray:
    """First pixel of each block, always even; the last block is moved inwards to reach the edge."""
    s = list(range(0, n - BLOCK + 1, BLOCK))
    if s[-1] + BLOCK < n - 1:
        s.append((n - BLOCK) // 2 * 2)
    return np.array(s)


class SkyMesh:
    """Median and noise of every colour in blocks of 64 px, interpolated linearly between block centres."""

    def __init__(self, raw: np.ndarray, bayer: bool, check: Check = lambda: None):
        self.bayer, self.shape = bayer, (raw.shape[0], raw.shape[1])
        self.step = 2 if bayer else 1
        self.ys, self.xs = block_starts(raw.shape[0]), block_starts(raw.shape[1])
        size = (len(phases(bayer)), len(self.ys), len(self.xs))
        self.level, self.sigma = np.empty(size, np.float32), np.empty(size, np.float32)
        self.flat = np.zeros(size, bool)  # every sampled value identical
        inside = np.arange(0, BLOCK, 2)
        for p, (py, px) in enumerate(phases(bayer)):
            columns = self.xs[:, None] + px + inside  # [blocks, 32]

            def row_of_blocks(j: int, p: int = p, py: int = py, columns: np.ndarray = columns) -> None:
                check()
                top = self.ys[j]
                v = raw[top + py : top + py + BLOCK : 2][:, columns]  # [32, blocks, 32]
                v = v.transpose(1, 0, 2).reshape(len(self.xs), -1).astype(np.float32)
                self.level[p, j], self.sigma[p, j] = block_stats(v)
                self.flat[p, j] = (v == v[:, :1]).all(axis=1)

            threads.each(row_of_blocks, range(len(self.ys)))
        self.sigma[~(self.sigma > 0)] = np.nan  # nothing can be tested where there is no noise
        self._iy, self._fy = self._weights(self.ys, raw.shape[0])
        self._ix, self._fx = self._weights(self.xs, raw.shape[1])

    @staticmethod
    def _weights(starts: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        position = np.interp(np.arange(n), starts + (BLOCK - 1) / 2, np.arange(len(starts)))
        i = np.minimum(position.astype(np.intp), len(starts) - 2)
        return i, (position - i).astype(np.float32)

    def strip(self, values: np.ndarray, top: int, bottom: int) -> np.ndarray:
        """``values`` (level or sigma) for the raw rows top..bottom, each pixel in its own colour."""
        out = np.empty((bottom - top, self.shape[1]), np.float32)
        s = self.step
        for p, (py, px) in enumerate(phases(self.bayer)):
            first = (py - top) % s
            rows = np.arange(top + first, bottom, s)
            i, f = self._iy[rows], self._fy[rows][:, None]
            m = values[p][i] * (1 - f) + values[p][i + 1] * f  # [rows, blocks]
            i, f = self._ix[px::s], self._fx[px::s]
            out[first::s, px::s] = m.take(i, axis=1) * (1 - f) + m.take(i + 1, axis=1) * f
        return out

    def nearest(self, values: np.ndarray, phase: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        """``values`` of the closest block for scattered pixels."""
        return values[phase, self._iy[y] + (self._fy[y] >= 0.5), self._ix[x] + (self._fx[x] >= 0.5)]


# ---- the pixel test ----------------------------------------------------------------------------------------
def contrast(
    raw: np.ndarray, y: np.ndarray, x: np.ndarray, bayer: bool, scatter: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Each pixel and its opposite neighbours above the local level of their own colour.

    Returns (centre [n], pair means [n,4], levels [n,4], scatter [n,4] or None). ``scatter`` asks for the robust
    spread inside the window, the stand-in for photon noise when the camera gain is not known.
    """
    dy, dx = np.mgrid[-HALF : HALF + 1, -HALF : HALF + 1]
    # float32 before any subtraction: unsigned integers would wrap around below zero.
    win = raw[y[:, None, None] + dy, x[:, None, None] + dx].astype(np.float32)
    flat = win.reshape(len(win), -1)
    levels = np.empty((len(win), 4), np.float32)
    spread = np.empty((len(win), 4), np.float32) if scatter else None
    for k, g in enumerate(window_groups(bayer)):
        if k and not bayer:  # one colour only: all four groups are the same pixels
            levels[:, k] = levels[:, 0]
            if spread is not None:
                spread[:, k] = spread[:, 0]
            continue
        v = flat[:, g]
        levels[:, k] = np.median(v, axis=1)
        if spread is not None:
            spread[:, k] = 1.4826 * np.median(np.abs(v - levels[:, k, None]), axis=1)
    centre = win[:, HALF, HALF] - levels[:, 0]
    pairs = np.stack(
        [
            (win[:, HALF + a, HALF + b] + win[:, HALF - a, HALF - b]) / 2 - levels[:, _LEVEL_OF[k]]
            for k, (a, b) in enumerate(_DIRECTIONS)
        ],
        axis=1,
    )
    return centre, pairs, levels, spread


def sharpness(
    centre: np.ndarray, pairs: np.ndarray, limits: np.ndarray, var_centre: np.ndarray, var_pairs: np.ndarray
) -> np.ndarray:
    """How many sigma each pixel is sharper than the sharpest starlight. -inf where it is not.

    Under starlight pairs >= limits * centre, so limits * centre - pairs is at most noise. The variance of that
    difference follows from independent pixels; ``var_*`` are variances of single pixels.
    """
    expected = limits * centre[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        noise = np.sqrt(limits**2 * var_centre[:, None] * _K_CENTRE + var_pairs * _K_PAIR)
        s = (expected - pairs) / noise
        s[~(pairs < SHARP_MARGIN * expected)] = -np.inf  # also catches NaN
        return np.minimum(second_largest(s), centre / np.sqrt(var_centre * _K_CENTRE))


def usable_limits(limits: np.ndarray) -> bool:
    """True if stars are blurred enough in this frame for the sharpness test to mean anything."""
    if not np.isfinite(limits).all():
        return False
    return float(np.median(second_largest(limits))) >= MIN_RATIO


def lowest_ratio(ratio: np.ndarray) -> np.ndarray:
    """[4] the ratio, per direction, that nearly all stars exceed."""
    return np.clip(np.percentile(ratio, STAR_PERCENTILE, axis=0), 0.0, 0.95)


def star_limits(raw: np.ndarray, sky: SkyMesh, p: FrameProducts) -> np.ndarray:
    """[positions in the colour cell, 4 directions] lowest neighbour ratio shown by this frame's stars.

    A position with fewer than MIN_CAL_STARS well-centred stars uses the stars of all positions together: the blur
    comes from air and optics and is nearly the same for every colour. NaN when even those are too few.
    """
    where = phases(sky.bayer)
    out = np.full((len(where), 4), np.nan, np.float32)
    s = p.sources
    s = s[src.star_like(s, _CAL_SNR) & ~s["saturated"] & (s["flag"] == 0) & (s["b"] > 0.4 * s["a"])]
    if len(s) == 0:
        return out
    k = (p.scale - 1) / 2
    x, y = s["x"] * p.scale + k, s["y"] * p.scale + k
    h, w = sky.shape
    every: list[np.ndarray] = []
    for n, (py, px) in enumerate(where):
        ix = np.rint((x - px) / sky.step).astype(np.intp) * sky.step + px
        iy = np.rint((y - py) / sky.step).astype(np.intp) * sky.step + py
        ok = np.hypot(ix - x, iy - y) <= _CAL_OFFSET
        ok &= (ix >= EDGE) & (iy >= EDGE) & (ix < w - EDGE) & (iy < h - EDGE)
        ix, iy = ix[ok], iy[ok]
        if len(ix) == 0:
            continue
        centre, pairs, _, _ = contrast(raw, iy, ix, sky.bayer)
        strong = centre > _CAL_PIXEL_SIGMA * sky.nearest(sky.sigma, np.full(len(ix), n), iy, ix)
        every.append(pairs[strong] / centre[strong, None])
        if len(every[-1]) >= MIN_CAL_STARS:
            out[n] = lowest_ratio(every[-1])
    if every and sum(map(len, every)) >= MIN_CAL_STARS:
        out = np.where(np.isfinite(out), out, lowest_ratio(np.concatenate(every)))
    return out.astype(np.float32)


# ---- saturated stars -------------------------------------------------------------------------------------------
def saturated_stars(raw: np.ndarray, level: float, fwhm: float, bayer: bool) -> np.ndarray:
    """[n,3] x, y and radius (raw px) of the stars whose light was cut off at ``level``.

    ``fwhm`` is the star width in raw px. Works on the raw pixels of every colour, because the star list only knows the
    green ones and a red star clips in red first. Clipped pixels without light around them (hits, hot pixels) are not stars.
    """
    none = np.empty((0, 3), np.float32)
    if not math.isfinite(level):
        return none
    y, x = np.nonzero(raw >= level)
    if len(y) == 0 or len(y) > MAX_CLIPPED:
        return none
    h, w = raw.shape
    fwhm = fwhm if math.isfinite(fwhm) else 3.0
    step = 2 if bayer else 1
    # The margin keeps the end of one row apart from the start of the next.
    label = connect(y.astype(np.int64) * (w + EDGE) + x, w + EDGE, 1.5 * step)
    n = np.bincount(label)
    cx, cy = np.bincount(label, x) / n, np.bincount(label, y) / n
    probe = max(2.0, 0.6 * fwhm)
    found = []
    for i in range(len(n)):
        core = step * math.sqrt(n[i] / math.pi)
        reach = int(min(MAX_STAR_RADIUS, 4 * core + 6 * fwhm + 4))
        x0, y0 = max(0, int(cx[i]) - reach), max(0, int(cy[i]) - reach)
        piece = raw[y0 : int(cy[i]) + reach + 1, x0 : int(cx[i]) + reach + 1].astype(np.float32)
        yy, xx = np.ogrid[: piece.shape[0], : piece.shape[1]]
        ring = np.rint(np.hypot(xx + x0 - cx[i], yy + y0 - cy[i])).astype(np.intp)
        light = ring_medians(piece, ring, reach)
        # The faintest ring is the sky, or the nebula the star stands in.
        sky = float(np.nanmin(light))
        height = level - sky
        if height <= 0 or not light[round(probe)] - sky >= HALO_SHARE * height:
            continue
        bright = light - sky >= STAR_EDGE * height
        bright[: round(probe) + 1] = True
        end = int(np.argmin(bright)) if not bright.all() else reach
        found.append((cx[i], cy[i], end + 1.0))
    return np.array(found, np.float32).reshape(-1, 3)


def ring_medians(piece: np.ndarray, ring: np.ndarray, reach: int) -> np.ndarray:
    """Median value at each whole distance 0..reach, NaN where nothing lies."""
    order = np.argsort(ring, axis=None, kind="stable")
    values = piece.ravel()[order]
    ends = np.cumsum(np.bincount(ring.ravel(), minlength=reach + 1))
    out = np.full(reach + 1, np.nan)
    start = 0
    for r in range(reach + 1):
        if ends[r] > start:
            out[r] = np.nanmedian(values[start : ends[r]]) if np.isfinite(values[start : ends[r]]).any() else np.nan
        start = ends[r]
    return out


def in_discs(x: np.ndarray, y: np.ndarray, discs: np.ndarray) -> np.ndarray:
    """True for points inside any of the circles [n,3]."""
    out = np.zeros(len(x), bool)
    for cx, cy, r in discs:
        out |= np.hypot(np.asarray(x, float) - cx, np.asarray(y, float) - cy) <= r
    return out


# ---- one frame -----------------------------------------------------------------------------------------------
@dataclass(slots=True)
class FramePixels:
    """What one raw frame contributes. ``bright`` and ``dark`` are sorted by index."""

    bright: np.ndarray  # PIXEL_DTYPE, sharper than starlight at LOW_SIGMA or more
    dark: np.ndarray  # PIXEL_DTYPE, below the local level at LOW_SIGMA or more
    limits: np.ndarray  # see star_limits
    row_profile: np.ndarray  # median of each raw row after removing the sky mesh, ADU
    col_profile: np.ndarray
    sky_sigma: float  # typical noise of one raw pixel, ADU
    sky_level: float
    n_tested: int
    minimum: float
    n_minimum: int  # pixels holding exactly the lowest value
    n_missing: int  # NaN
    flat_box: tuple[int, int, int, int] | None  # x0, y0, x1, y1 around blocks of identical values
    flat_share: float  # share of the blocks that hold one single value
    stars: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.float32))  # see saturated_stars

    @property
    def usable(self) -> bool:
        return usable_limits(self.limits)

    def without_lists(self) -> FramePixels:
        empty = np.empty(0, PIXEL_DTYPE)
        return replace(self, bright=empty, dark=empty)


def _median(a: np.ndarray, axis: int) -> np.ndarray:
    return np.median(a, axis=axis) if np.isfinite(a).all() else np.nanmedian(a, axis=axis)


def _prefilter(raw: np.ndarray, y: np.ndarray, x: np.ndarray, sigma: np.ndarray, step: int, sign: int) -> np.ndarray:
    """Cheap look at same-colour neighbours: drops smooth nebulosity and star haloes before the costly window."""
    c = raw[y, x].astype(np.float32)
    d = np.empty((len(y), 4), np.float32)
    for k, (a, b) in enumerate(_DIRECTIONS):
        one = raw[y + a * step, x + b * step].astype(np.float32)
        two = raw[y - a * step, x - b * step].astype(np.float32)
        d[:, k] = sign * (c - (one + two) / 2)
    return second_largest(d) > _PRE_SIGMA * sigma


def _examine(
    raw: np.ndarray, y: np.ndarray, x: np.ndarray, sky: SkyMesh, limits: np.ndarray, gain: float | None, bright: bool
) -> np.ndarray:
    """The full test for scattered pixels. Returns PIXEL_DTYPE rows of those that pass."""
    found = [np.empty(0, PIXEL_DTYPE)]
    for i in range(0, len(y), _CHUNK):
        yy, xx = y[i : i + _CHUNK], x[i : i + _CHUNK]
        phase = phase_of(yy, xx, sky.bayer)
        centre, pairs, levels, spread = contrast(raw, yy, xx, sky.bayer, scatter=gain is None)
        # Noise of the centre's colour and of each neighbour colour. XOR flips the column and/or row parity.
        other = [phase, phase ^ 1, phase ^ 2, phase ^ 3] if sky.bayer else [phase] * 4
        var = np.stack([sky.nearest(sky.sigma, q, yy, xx) ** 2 for q in other], axis=1)
        if gain is None:
            assert spread is not None
            var = np.maximum(var, spread**2)
        else:  # photon noise of a halo or nebula that is brighter than the block's typical sky
            halo = np.stack([levels[:, k] - sky.nearest(sky.level, q, yy, xx) for k, q in enumerate(other)], axis=1)
            var = var + np.maximum(halo, 0) / gain
        var_centre = var[:, 0]
        if bright:
            var_pairs = var[:, list(_LEVEL_OF)]
            if gain is not None:
                var_centre = var_centre + np.maximum(centre, 0) / gain
                var_pairs = var_pairs + np.maximum(pairs, 0) / gain
            size = centre
            snr = sharpness(centre, pairs, limits[phase], var_centre, var_pairs)
        else:
            size = -centre
            snr = size / np.sqrt(var_centre * _K_CENTRE)
        ok = snr >= LOW_SIGMA  # NaN gives False
        rows = np.empty(int(ok.sum()), PIXEL_DTYPE)
        rows["index"] = yy[ok].astype(np.int64) * sky.shape[1] + xx[ok]
        rows["snr"], rows["excess"], rows["sigma"] = snr[ok], size[ok], np.sqrt(var_centre[ok])
        rows["value"] = raw[yy[ok], xx[ok]]
        found.append(rows)
    return np.concatenate(found)


class TooFewStars(Exception):
    """The frame has too few stars to tell by itself how sharp starlight is."""


def examine_frame(
    e: Exposure, p: FrameProducts, fallback: np.ndarray | None = None, check: Check = lambda: None,
    alone: bool = False,
) -> FramePixels:  # fmt: skip
    """Read one raw frame and test every pixel. ``fallback`` replaces star limits this frame cannot supply.

    ``alone``: raise TooFewStars at once, before the long work, when the frame cannot supply them all.
    """
    if e.channels != 1:
        raise FitsReadError(f"{e.name} was already converted to colour: it holds interpolated, not sensor, pixels.")
    raw = read_raw(e)
    if raw.ndim != 2 or raw.shape != (e.height, e.width):
        raise FitsReadError(f"{e.name} has changed since it was imported. Import it again.")
    if min(raw.shape) < MIN_SIDE:
        raise FitsReadError(f"{e.name} is smaller than {MIN_SIDE} pixels, too small for the pixel tests.")
    h, w = raw.shape
    gain = raw_gain(e, p)
    sky = SkyMesh(raw, bool(e.bayer_pattern), check)
    limits = star_limits(raw, sky, p)
    if alone and not np.isfinite(limits).all():
        raise TooFewStars
    if fallback is not None:
        limits = np.where(np.isfinite(limits), limits, fallback).astype(np.float32)
    testable = usable_limits(limits)

    minimum = float(np.nanmin(raw))
    row_profile = np.empty(h, np.float32)
    # Every fourth row is plenty for the column medians; pairs of rows keep both colours of a column.
    sampled = np.flatnonzero((np.arange(h) // sky.step) % 4 == 0)
    column_rows = np.empty((len(sampled), w), np.float32)

    def strip(top: int) -> tuple[int, int, int, dict[int, np.ndarray]]:
        """(pixels tested, at the minimum, missing, {sign: those that pass}) of one strip. Fills its rows of the profiles."""
        check()
        passed: dict[int, np.ndarray] = {}
        bottom = min(h, top + STRIP)
        n_minimum = int(np.count_nonzero(raw[top:bottom] == minimum))
        data = raw[top:bottom].astype(np.float32)
        n_missing = int(np.count_nonzero(np.isnan(data)))
        data -= sky.strip(sky.level, top, bottom)
        row_profile[top:bottom] = _median(data, 1)
        mine = np.flatnonzero((sampled >= top) & (sampled < bottom))
        column_rows[mine] = data[sampled[mine] - top]

        # Only pixels with a complete window can be tested.
        a, b = max(EDGE - top, 0), min(h - EDGE, bottom) - top
        if b <= a:
            return 0, n_minimum, n_missing, passed
        inner = data[a:b, EDGE : w - EDGE]
        sigma = sky.strip(sky.sigma, top, bottom)[a:b, EDGE : w - EDGE]
        n_tested = int(np.count_nonzero(sigma > 0))
        for sign in (1, -1):
            if sign > 0 and not testable:
                continue
            y, x = np.nonzero(sign * inner > LOW_SIGMA * sigma)
            s = sigma[y, x]
            y, x = y + top + a, x + EDGE
            keep = _prefilter(raw, y, x, s, sky.step, sign)
            passed[sign] = _examine(raw, y[keep], x[keep], sky, limits, gain, sign > 0)
        return n_tested, n_minimum, n_missing, passed

    strips = threads.each(strip, range(0, h, STRIP))
    n_tested, n_minimum, n_missing = (sum(s[k] for s in strips) for k in range(3))
    empty = np.empty(0, PIXEL_DTYPE)
    lists = {sign: np.concatenate([empty, *(s[3][sign] for s in strips if sign in s[3])]) for sign in (1, -1)}

    def column_medians(columns: slice) -> np.ndarray:
        return _median(np.ascontiguousarray(column_rows[:, columns].T), 1)  # turned: a median along the memory is quicker

    # A clipped star core is also uniform, but it is not damage.
    flat = sky.flat.any(axis=0) & ~(sky.level.max(axis=0) >= p.saturation_adu)
    box = None
    if flat.any():
        j, i = np.nonzero(flat)
        box = (int(sky.xs[i.min()]), int(sky.ys[j.min()]), int(sky.xs[i.max()] + BLOCK), int(sky.ys[j.max()] + BLOCK))
    known = sky.sigma[np.isfinite(sky.sigma)]
    return FramePixels(
        bright=lists[1],
        dark=lists[-1],
        limits=limits,
        row_profile=row_profile,
        col_profile=np.concatenate(threads.each(column_medians, threads.pieces(w, 256))).astype(np.float32),
        sky_sigma=float(np.median(known)) if len(known) else math.nan,
        sky_level=float(np.nanmedian(sky.level)),
        n_tested=n_tested,
        minimum=minimum,
        n_minimum=n_minimum,
        n_missing=n_missing,
        flat_box=box,
        flat_share=float(flat.mean()),
        stars=saturated_stars(raw, p.saturation_adu, p.fwhm_px * p.scale, bool(e.bayer_pattern)),
    )


# ---- cache -------------------------------------------------------------------------------------------------------
_ARRAYS = ("bright", "dark", "limits", "row_profile", "col_profile", "stars")
_FLOATS = ("sky_sigma", "sky_level", "minimum", "flat_share")
_INTS = ("n_tested", "n_minimum", "n_missing")


def pack(f: FramePixels) -> dict[str, Any]:
    out: dict[str, Any] = {n: getattr(f, n) for n in _ARRAYS}
    out["floats"] = np.array([getattr(f, n) for n in _FLOATS], np.float64)
    out["ints"] = np.array([getattr(f, n) for n in _INTS], np.int64)
    out["box"] = np.array(f.flat_box or (), np.int64)
    return out


def unpack(z: dict[str, np.ndarray]) -> FramePixels:
    if z["bright"].dtype != PIXEL_DTYPE or z["dark"].dtype != PIXEL_DTYPE:
        raise ValueError("pixel list has another layout")
    values: dict[str, Any] = {k: z[k] for k in _ARRAYS}
    values.update(zip(_FLOATS, (float(v) for v in z["floats"]), strict=True))
    values.update(zip(_INTS, (int(v) for v in z["ints"]), strict=True))
    box = tuple(int(v) for v in z["box"])
    return FramePixels(**values, flat_box=box if len(box) == 4 else None)


# ---- many frames of one sensor ---------------------------------------------------------------------------------------
def fields_differ(groups: Sequence[FrameGroup]) -> bool:
    """True if two groups are known to point at different parts of the sky. Groups also differ by filter, so having
    several does not show that the stars moved on the sensor."""
    known = []
    for g in groups:
        pointed = ((e.ra_deg, e.dec_deg, e) for e in g.exposures if e.ra_deg is not None and e.dec_deg is not None)
        known += [p for p in (next(pointed, None),) if p is not None]
    if len(known) < 2:
        return False
    ra, dec, first = known[0]
    return any(separation_deg(ra, dec, r, d) > OTHER_FIELD * short_side_deg(first) for r, d, _ in known[1:])


def sensor_key(e: Exposure) -> tuple:
    """Frames with equal keys show the same physical pixel at the same place. Pointing and filter do not matter."""
    return (
        (e.camera or "").casefold(),
        e.width,
        e.height,
        e.xbinning or 1,
        e.ybinning or 1,
        e.bayer_pattern or "",
    )


@dataclass(slots=True)
class SensorSurvey:
    """Every frame of one sensor examined, with a per-pixel count of how often each pixel stood out."""

    exposures: list[Exposure]  # examined, in the order given
    frames: dict[int, FramePixels]  # exposure id -> numbers and profiles; the pixel lists are left on disk
    bright: np.ndarray  # [h*w] number of usable frames in which the pixel was sharper than starlight
    dark: np.ndarray  # [h*w] number of frames in which it was dark
    width: int
    height: int
    failures: dict[int, str] = field(default_factory=dict)
    fallback: np.ndarray | None = None
    borrowed: set[int] = field(default_factory=set)  # frames that used other frames' star limits

    @property
    def usable(self) -> list[Exposure]:
        """Frames in which bright pixels could be told from stars."""
        return [e for e in self.exposures if e.id is not None and self.frames[e.id].usable]

    @property
    def n_tested(self) -> int:
        return sum(self.frames[e.id].n_tested for e in self.usable if e.id is not None)


class PixelLibrary:
    """Runs ``examine_frame`` over many frames and keeps the small results on disk under the content id."""

    def __init__(self, cache_dir: Path, limit_gb: float):
        self._cache = DiskCache(cache_dir, limit_gb)

    def _path(self, e: Exposure, fallback: np.ndarray | None) -> Path:
        extra = None if fallback is None else [[round(float(v), 4) for v in row] for row in fallback]
        parts = [PIXELS_VERSION, PRODUCTS_VERSION, bool(e.bayer_pattern), e.hdu_index, e.egain, extra]
        tag = hashlib.blake2b(json.dumps(parts).encode(), digest_size=6).hexdigest()
        return self._cache.path("pixels", f"{e.pixels_id}-{tag}.npz")  # the raw pixels, but judged with measured stars

    def frame(
        self, e: Exposure, p: FrameProducts, fallback: np.ndarray | None, check: Check, alone: bool = False
    ) -> FramePixels:
        if not e.content_id:
            return examine_frame(e, p, fallback, check, alone)

        def read(target: Path) -> FramePixels:
            with np.load(target, allow_pickle=False) as z:
                return unpack({k: z[k] for k in z.files})

        path = self._path(e, fallback)
        hit = self._cache.load(path, read)
        if hit is None:
            hit = examine_frame(e, p, fallback, check, alone)
            self._cache.save_arrays(path, pack(hit))
        return hit

    def survey(
        self, exposures: Sequence[Exposure], measured: dict[int, FrameProducts], progress: Progress, check: Check
    ) -> SensorSurvey:
        """First pass over the frames of one sensor (equal ``sensor_key``). ``progress`` and ``check`` may raise
        Cancelled; ``check`` is called many times per frame."""
        first = exposures[0]
        n_px = first.width * first.height
        count_type = np.dtype(np.uint8 if len(exposures) <= 255 else np.uint16)
        # Two count maps, the raw image, a quarter of it as float32 twice for the column medians, and strips.
        need = (n_px * (2 * count_type.itemsize + abs(first.bitpix) / 8 + 2) + 150e6) / 1024**3
        gc.collect()
        free = hardware.available_ram_gb()
        if free < need:
            raise JbvbsError(
                f"Comparing raw pixels needs about {need:.1f} GB of free memory and only {free:.1f} GB is free. "
                "Close other programs and try again."
            )
        out = SensorSurvey(
            [], {}, np.zeros(n_px, count_type), np.zeros(n_px, count_type), first.width, first.height
        )
        todo = [e for e in exposures if e.id is not None and e.id in measured]
        waiting: list[Exposure] = []
        for i, e in enumerate(todo):
            progress(0.9 * i / len(todo), f"Examining the pixels of {e.name} ({i + 1} of {len(todo)})")
            try:
                f = self._try(e, measured, None, out, check, alone=True)
            except TooFewStars:
                waiting.append(e)
                continue
            if f is None:
                continue
            if np.isfinite(f.limits).all():
                self._count(out, e, f)
            else:  # too few stars of its own: judge it by the other frames once those are known
                waiting.append(e)
        if out.frames and waiting:
            # The sharpest seen in any frame, which is the careful choice.
            out.fallback = np.min([f.limits for f in out.frames.values()], axis=0)
        for i, e in enumerate(waiting):
            progress(0.9 + 0.1 * i / len(waiting), f"Examining the pixels of {e.name} again")
            f = self._try(e, measured, out.fallback, out, check)
            if f is not None:
                self._count(out, e, f)
                if out.fallback is not None and e.id is not None:
                    out.borrowed.add(e.id)
        out.exposures = [e for e in todo if e.id in out.frames]
        return out

    def _try(
        self, e: Exposure, measured: dict[int, FrameProducts], fallback: np.ndarray | None, out: SensorSurvey, check: Check,
        alone: bool = False,
    ) -> FramePixels | None:  # fmt: skip
        """One unreadable frame must not end the survey."""
        assert e.id is not None
        try:
            return self.frame(e, measured[e.id], fallback, check, alone)
        except Cancelled:
            raise
        except JbvbsError as exc:
            out.failures[e.id] = str(exc)
        except MemoryError:
            gc.collect()
            out.failures[e.id] = "there was not enough memory for this frame"
        return None

    @staticmethod
    def _count(out: SensorSurvey, e: Exposure, f: FramePixels) -> None:
        assert e.id is not None
        # Plain += is right: an index occurs only once in a list. A pixel under a saturated star says nothing about the
        # pixel itself, and counting it would turn a star that stays in place into a defect.
        index = f.bright["index"].astype(np.int64)
        out.bright[index[~in_discs(index % out.width, index // out.width, f.stars)]] += 1
        out.dark[f.dark["index"]] += 1
        out.frames[e.id] = f.without_lists()

    def lists(self, s: SensorSurvey, e: Exposure, p: FrameProducts, check: Check) -> FramePixels:
        """The full record of a surveyed frame, normally straight from the disk."""
        return self.frame(e, p, s.fallback if e.id in s.borrowed else None, check)


# ---- connected pixels ------------------------------------------------------------------------------------------------
def connect(index: np.ndarray, width: int, reach: float = 1.5) -> np.ndarray:
    """Label groups among sorted raw indices (labels 0..n-1). Pixels up to ``reach`` apart belong together: 1.5 means
    touching, corners included. ``reach`` must stay below EDGE.

    Works on the list alone, without a full-size mask. No listed pixel lies on the image border (see EDGE), so
    index arithmetic cannot run from the end of one row into the next.
    """
    n = len(index)
    if n == 0:
        return np.empty(0, np.intp)
    idx = index.astype(np.int64)
    a, b = [], []
    r = int(reach)
    offsets = [(y, x) for y in range(r + 1) for x in range(-r, r + 1) if (y > 0 or x > 0) and math.hypot(y, x) <= reach]
    for step in (y * width + x for y, x in offsets):
        at = np.minimum(np.searchsorted(idx, idx + step), n - 1)
        hit = np.flatnonzero(idx[at] == idx + step)
        a.append(hit)
        b.append(at[hit])
    i, j = np.concatenate(a), np.concatenate(b)
    graph = coo_matrix((np.ones(len(i), np.int32), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)[1]
