"""Aperture photometry of every star in a group, on the original (never resampled) exposures.

Star positions come from one list in the reference frame and are carried to each exposure through the
inverse registration transform. One exposure is in memory at a time and all stars are measured together.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

from .. import native
from ..core import threads
from ..core.errors import FitsReadError, InsufficientData
from ..core.models import Exposure
from ..core.settings import Settings
from ..imaging.registration import apply_transform
from ..imaging.sources import NATIVE_STEPS, adu_step, plane_gain, star_like
from ..imaging.types import FrameGroup, FrameProducts, PhotFlag, PhotometrySet
from ..native import stars as star_sums
from . import hotpixels, timing
from .differential import (
    CLOUDY_BELOW,
    MAD_TO_SIGMA,
    MAX_COMPARISON,
    Solution,
    mad_sigma,
    nanmedian,
    solve,
    usable,
)

if TYPE_CHECKING:
    from ..imaging.products import ProductStore

Progress = Callable[[float, str], None]

VERSION = 4  # part of the cache key: raise it whenever results would change
CEILING_MIN_FRAMES = 20  # exposures before "the peak always stops there" means anything
CEILING_COMPARED = 5  # next brightest stars it is compared with
CEILING_MOVES = 0.03  # a peak that is cut off stays within this share (90 % of the exposures): flat field and sky still move it
CEILING_QUIETER = 0.2  # and moves at most this much as far as the peaks of the other stars
CEILING_ODD = 0.001  # of all peaks may be higher all the same: cosmic rays
CEILING_SHARE = 0.98  # a peak from this share of the ceiling on is cut off
MAX_STARS = 2000
MAX_POINTS = 3_000_000  # stars x exposures: keeps the working arrays near 300 MB on an 8 GB laptop
MIN_FRAMES_FOR_MASTER = 3
# Aperture radius = k x the exposure's own FWHM, so the enclosed fraction of light stays the same when the
# seeing changes. Around 0.7 FWHM is best for faint stars and 1.5-2 for bright ones or undersampled images,
# so three sizes are measured and ONE is kept for the whole group: the one with the smallest median scatter
# of the bright stars. The choice is never made per star, which would favour chance results.
APERTURE_FACTORS = (1.0, 1.4, 1.9)
MIN_BRIGHT_FOR_CHOICE = 5
STARS_AT_A_TIME = 8  # with their sky rings about 1 MB, which stays in the processor's fast memory
MIN_APERTURE_PX = 1.5  # below this, pixel sampling dominates the error
SKY_GAP_FWHM = 2.5  # inner sky radius: a Gaussian star has negligible light beyond this
MIN_SKY_PIXELS = 200
SKY_CLIP_SIGMA = 3.0
CENTROID_MIN_SNR = 10.0  # below this the centroid is noisier than the registration
LOW_SNR = 5.0
BLEND_FRACTION = 0.01  # a neighbour adding over 1 % light can mimic mmag-level variation as seeing changes
MOFFAT_BETA = 2.5  # typical wings of ground-based star images
COMPARISON_MIN_SNR = (50.0, 20.0, 10.0)  # tried in turn until enough stars qualify
COMPARISON_MIN_PRESENT = (0.95, 0.9, 0.7)
HOT_PIXELS_FOUND = "hot pixels were recognised"  # in the notes only when they were really looked for


# ---- small vectorised pieces -------------------------------------------------------------------------
def inverse_positions(transforms: np.ndarray, x_ref: np.ndarray, y_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference positions [M] -> positions [M,N] in each frame, for frame-to-reference matrices [N,3,3].

    Matrices with NaN (frame not registered) or without an inverse give NaN.
    """
    t = np.asarray(transforms, dtype=float).reshape(-1, 3, 3)
    inv = np.full(t.shape, np.nan)
    ok = np.isfinite(t).all(axis=(1, 2))
    ok[ok] = np.abs(np.linalg.det(t[ok])) > 1e-6
    if ok.any():
        inv[ok] = np.linalg.inv(t[ok])
    pts = np.stack([np.asarray(x_ref, float), np.asarray(y_ref, float), np.ones(np.size(x_ref))])  # [3,M]
    out = np.einsum("nij,jm->nim", inv, pts)  # [N,3,M]
    return out[:, 0, :].T, out[:, 1, :].T


def stack_transforms(frames: dict[int, FrameProducts], exposure_ids: list[int], reference_id: int) -> np.ndarray:
    """[N,3,3] frame-to-reference matrices, NaN for frames that are missing or not registered."""
    out = np.full((len(exposure_ids), 3, 3), np.nan)
    for i, eid in enumerate(exposure_ids):
        p = frames.get(eid)
        if p is None:
            continue
        if p.transform is not None:
            t = np.asarray(p.transform, dtype=float)
            out[i] = np.vstack([t, [0.0, 0.0, 1.0]]) if t.shape == (2, 3) else t
        elif eid == reference_id:
            out[i] = np.eye(3)
    return out


def rotation_deg(transforms: np.ndarray) -> np.ndarray:
    """Field rotation of each frame relative to the reference, -180..180. About 180 after a meridian flip."""
    return np.degrees(np.arctan2(transforms[:, 1, 0], transforms[:, 0, 0]))


def segments(jd: np.ndarray, rotation: np.ndarray, gap_hours: float) -> tuple[np.ndarray, int, int]:
    """Label stretches observed without a long break or a meridian flip: (labels [N], runs, flips).

    A frame without a known rotation keeps the state of the frame before it.
    """
    n = len(jd)
    labels = np.zeros(n, dtype=int)
    runs, flips = (1 if n else 0), 0
    state: bool | None = None
    for i in range(n):
        new = False
        if i and jd[i] - jd[i - 1] > gap_hours / 24:
            runs += 1
            new = True
        if np.isfinite(rotation[i]):
            flipped = bool(abs(rotation[i]) > 90)
            if state is not None and flipped != state:
                flips += 1
                new = True
            state = flipped
        labels[i] = (labels[i - 1] if i else 0) + int(new)
    return labels, runs, flips


def ring_offsets(r_in: float, r_out: float) -> tuple[np.ndarray, np.ndarray]:
    """Integer pixel offsets (dx, dy) whose distance from the centre lies in [r_in, r_out]."""
    m = int(math.ceil(r_out))
    dy, dx = np.mgrid[-m : m + 1, -m : m + 1]
    r = np.hypot(dx, dy)
    keep = (r >= r_in) & (r <= r_out)
    return dx[keep], dy[keep]


def gather(
    data: np.ndarray, x: np.ndarray, y: np.ndarray, dx: np.ndarray, dy: np.ndarray, fill: float | bool
) -> np.ndarray:
    """Pixels around each star, [M,K]. Positions outside the image get `fill`."""
    h, w = data.shape
    ix = np.rint(x).astype(np.int64)[:, None] + dx[None, :]
    iy = np.rint(y).astype(np.int64)[:, None] + dy[None, :]
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    kind = bool if isinstance(fill, bool) else np.float64
    if inside.all():  # the usual case, and one flat list of positions is read much quicker
        return np.ravel(data).take(iy * w + ix).astype(kind)
    out = np.full(ix.shape, fill, dtype=kind)
    out[inside] = data[iy[inside], ix[inside]]
    return out


def clipped_sky(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sigma-clipped mean, standard deviation and number of kept pixels per row; NaN pixels are ignored.

    The mean, not the median: ASI cameras store 12/14-bit data in steps of 16 or 4 ADU, so a median would be
    quantised by that step and the error then multiplied by the aperture area.
    """
    # Sorted values make this quick: what survives a clip is one unbroken stretch, and running totals give its mean and
    # scatter without adding everything up again.
    z = np.asarray(values, dtype=float)
    z = np.sort(np.where(np.isfinite(z), z, np.nan), axis=1)  # NaN goes last
    rows = np.arange(len(z))
    total = np.isfinite(z).sum(axis=1)
    last = max(z.shape[1] - 1, 0)

    def middle(a: np.ndarray) -> np.ndarray:
        """Median of the first ``total`` values of each sorted row, NaN for an empty one."""
        low, high = np.maximum(total - 1, 0) // 2, np.minimum(total // 2, last)
        return np.where(total > 0, (a[rows, low] + a[rows, high]) / 2, np.nan)

    if z.shape[1] == 0:
        return np.full(len(z), np.nan), np.full(len(z), np.nan), total
    centre = middle(z)
    base = np.where(total > 0, centre, 0.0)
    offset = z - base[:, None]
    around = np.abs(offset)
    around[np.isnan(around)] = np.inf
    # Only the middle must be in place. All rows with the same number of values, the usual case, need two places at most.
    places = np.unique(np.concatenate([np.maximum(total - 1, 0) // 2, np.minimum(total // 2, last)]))
    spread = MAD_TO_SIGMA * middle(np.partition(around, places, axis=1))
    offset[np.isnan(offset)] = 0.0
    sums, squares = np.zeros((len(z), last + 2)), np.zeros((len(z), last + 2))
    np.cumsum(offset, axis=1, out=sums[:, 1:])
    np.cumsum(offset * offset, axis=1, out=squares[:, 1:])

    def moments(low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(mean - base, standard deviation, count) of the stretch low..high of each row."""
        count = high - low
        s = sums[rows, high] - sums[rows, low]
        mean = s / np.maximum(count, 1)
        var = np.maximum(squares[rows, high] - squares[rows, low] - s * mean, 0.0) / np.maximum(count - 1, 1)
        return mean, np.sqrt(var), count

    _, plain, n = moments(np.zeros(len(z), int), total)
    # Coarsely quantised, quiet sky can have a MAD of exactly zero: start from the plain deviation then.
    sigma = np.where(np.isfinite(spread) & (spread > 0), spread, plain)
    mean = np.zeros(len(z))
    for _ in range(6):
        limit = SKY_CLIP_SIGMA * np.maximum(sigma, 1e-9)
        with np.errstate(invalid="ignore"):
            low = (z < (base + mean - limit)[:, None]).sum(axis=1)
            high = (z <= (base + mean + limit)[:, None]).sum(axis=1)
        mean, sigma, count = moments(low, np.maximum(high, low))
        if np.array_equal(count, n):
            break
        n = count
    mean = base + mean
    few = n < 10
    return np.where(few, np.nan, mean), np.where(few, np.nan, sigma), n


def bounded_centroid(
    data: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    sky: np.ndarray,
    sky_sigma: np.ndarray,
    fwhm: float,
    max_shift: np.ndarray,
    reach: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian-windowed centroid (as SExtractor's XWIN) started at the mapped position.

    Accepted only if it converges, has enough signal and stays within max_shift [M]; otherwise the mapped
    position is returned with ok = False, so it cannot wander to a neighbour. ``reach``: the largest max_shift of all
    stars when only some of them are given.
    """
    sigma = max(fwhm, 1.5) / 2.3548
    radius = 1.5 * max(fwhm, 1.5)
    reach = float(np.max(max_shift, initial=0.0)) if reach is None else reach
    dx, dy = ring_offsets(0.0, radius + reach + 1.0)
    pix = gather(data, x, y, dx, dy, np.nan) - sky[:, None]
    px = np.rint(x)[:, None] + dx[None, :]
    py = np.rint(y)[:, None] + dy[None, :]
    cx, cy = np.array(x, dtype=float), np.array(y, dtype=float)
    step = np.full(cx.shape, np.inf)
    signal, noise = np.zeros(cx.shape), np.zeros(cx.shape)
    todo = np.arange(cx.size)  # a star that has settled gives the same numbers again, so it is left alone
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(15):
            ddx, ddy = px[todo] - cx[todo, None], py[todo] - cy[todo, None]
            r2 = ddx**2 + ddy**2
            w = np.where(r2 <= radius**2, np.exp(-r2 / (2 * sigma**2)), 0.0)
            wp = np.where(w > 0, w * pix[todo], 0.0)  # a missing pixel inside the window still gives NaN
            total = wp.sum(axis=1)
            signal[todo] = total
            noise[todo] = sky_sigma[todo] * np.sqrt((w**2).sum(axis=1))
            sx, sy = 2 * (wp * ddx).sum(axis=1) / total, 2 * (wp * ddy).sum(axis=1) / total
            size = np.hypot(sx, sy)
            step[todo] = size
            move = np.isfinite(size) & (size > 1e-3) & (np.hypot(cx[todo] - x[todo], cy[todo] - y[todo]) <= max_shift[todo])
            if not move.any():
                break
            todo = todo[move]
            cx[todo] += sx[move]
            cy[todo] += sy[move]
        shift = np.hypot(cx - x, cy - y)
        ok = (signal > CENTROID_MIN_SNR * noise) & (step < 0.02) & (shift <= max_shift)
    return np.where(ok, cx, x), np.where(ok, cy, y), ok


def aperture_variance(
    flux: np.ndarray, gain: float, area: float, sky_sigma: np.ndarray, n_sky: np.ndarray, scint: float
) -> np.ndarray:
    """Variance in ADU^2: star photons + sky and read noise in the aperture + sky-level error + scintillation.

    sky_sigma is measured per analysis pixel, so it already holds sky photon noise, read noise and the
    averaging of two green pixels. gain is electrons per analysis-plane ADU.
    """
    star = np.maximum(flux, 0.0) / gain
    background = area * sky_sigma**2 * (1.0 + area / np.maximum(n_sky, 1))
    return star + background + (scint * flux) ** 2


def scintillation(aperture_mm: float, airmass: float, exptime: float, elev_m: float) -> float:
    """Fractional scintillation noise: Young's formula with the correction of Osborn et al. 2015 (C_Y = 1.5).

    sigma^2 = 1e-5 C_Y^2 D^(-4/3) t^(-1) X^3 exp(-2h/8000 m), D in metres, t in seconds.
    """
    d = aperture_mm / 1000.0
    return math.sqrt(1e-5) * 1.5 * d ** (-2 / 3) * exptime**-0.5 * airmass**1.5 * math.exp(-elev_m / 8000.0)


def telescope_aperture_mm(e: Exposure) -> tuple[float | None, str]:
    """Aperture diameter from the header (APTDIA, or focal length / FOCRATIO). ASIAIR may write neither."""

    def number(key: str) -> float | None:
        try:
            v = float(e.header.get(key))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) and v > 0 else None

    d = number("APTDIA")
    if d is not None and 10 <= d <= 5000:
        return d, "APTDIA"
    ratio = number("FOCRATIO")
    if ratio is not None and 0.5 <= ratio <= 50 and e.focal_length_mm:
        return e.focal_length_mm / ratio, "focal length / FOCRATIO"
    return None, ""


# ---- gain --------------------------------------------------------------------------------------------
def photon_transfer_gain(sky: np.ndarray, sigma: np.ndarray) -> float | None:
    """Electrons per ADU from how sky variance rises with sky level across exposures.

    Slope of variance against level = 1/gain; the unknown camera offset and the read noise only move the
    intercept. Returned only when the slope is well determined.
    """
    ok = np.isfinite(sky) & np.isfinite(sigma) & (sigma > 0)
    s, v = np.asarray(sky, float)[ok], np.asarray(sigma, float)[ok] ** 2
    if s.size < 10:
        return None
    if s.size > 400:  # Theil-Sen uses every pair
        pick = np.linspace(0, s.size - 1, 400).astype(int)
        s, v = s[pick], v[pick]
    if np.ptp(s) <= 0:
        return None
    fit: Any = stats.theilslopes(v, s)
    if not fit.slope > 0 or not fit.high_slope - fit.low_slope <= 0.4 * fit.slope:
        return None
    return float(1.0 / fit.slope)


def effective_gain(
    exposures: list[Exposure], plane: str, step: int | None, transfer: float | None, bound: float | None
) -> tuple[np.ndarray, list[str]]:
    """Electrons per analysis-plane ADU for each exposure, and notes on where it came from.

    ASI cameras quote electrons per native ADC unit, while 12/14-bit values are stored multiplied by 16 or 4. The
    spacing of the stored values (`step`) reveals that factor, by which EGAIN is divided. The result is checked
    against the sky noise: `transfer` is the gain from photon_transfer_gain; `bound` is (sky - darkest sky) /
    variance, which the true gain cannot be far below, or the sky's photon noise alone would exceed the noise seen.
    """
    notes: list[str] = []
    header = np.array([plane_gain(e, plane) or np.nan for e in exposures], dtype=float)
    with np.errstate(invalid="ignore"):
        header = np.where((header > 0.001) & (header < 200), header, np.nan)
    known = float(nanmedian(header))
    if np.isfinite(known):
        if np.isnan(header).any():
            notes.append("Some exposures have no valid EGAIN; the group's median value was used for them.")
        header = np.where(np.isfinite(header), header, known)
        typical = float(np.median(header))
        factor = step if step in NATIVE_STEPS else 1
        why = f"stored pixel values are multiples of {step}, so EGAIN is taken to refer to native ADC units"
        if factor > 1:
            # Prefer the reading of EGAIN that the sky noise supports. Factor 3 on the bound: with little sky light
            # the darkest pixels are set by noise, not by the camera offset, and the bound is then too high.
            by_transfer = transfer is not None and transfer * factor**0.5 > typical
            by_bound = transfer is None and bound is not None and bound > 3 * typical / factor
            if by_transfer or by_bound:
                factor, why = 1, "the measured sky noise shows that EGAIN already refers to the stored values"
        elif step is None:
            why = "pixel values are not whole numbers (calibrated or stacked files), so this may be wrong"
        else:
            why = "applied as written"
        gain = header / factor
        typical /= factor
        divided = f" divided by {factor}" if factor > 1 else ""
        notes.append(f"Gain used: {typical:.3g} e-/ADU in the analysis plane, from EGAIN{divided} ({why}).")
        if transfer is not None and not 0.5 <= transfer / typical <= 2.0:
            smaller = min(1.0, transfer / typical)
            notes.append(
                f"That gain disagrees with the value implied by the sky noise ({transfer:.3g}). The smaller of the two "
                "was used, which gives larger error bars."
            )
            gain = gain * smaller
        elif transfer is None and bound is not None and bound > 3 * typical:
            notes.append("The sky is less noisy than this gain predicts, so photon-noise error bars may be too large.")
        return gain, notes
    if transfer is not None:
        notes.append(
            f"No valid EGAIN in the headers. Gain used: {transfer:.3g} e-/ADU in the analysis plane, estimated from how "
            "sky noise grows with sky brightness across the exposures."
        )
        return np.full(len(exposures), transfer), notes
    if bound is not None and np.isfinite(bound) and bound > 0:
        notes.append(
            f"No valid EGAIN in the headers. Gain used: {bound:.3g} e-/ADU in the analysis plane, a deliberately low "
            "value from the measured sky variance, so photon-noise error bars are probably too large."
        )
        return np.full(len(exposures), bound), notes
    notes.append("Gain unknown and not measurable: 1 e-/ADU was assumed, so error bars are only indicative.")
    return np.ones(len(exposures)), notes


# ---- neighbours ----------------------------------------------------------------------------------------
def neighbour_light(
    x: np.ndarray, y: np.ndarray, flux: np.ndarray, sx: np.ndarray, sy: np.ndarray, sf: np.ndarray,
    radius: float, fwhm: float, reach: float,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(neighbours' light inside the aperture / the star's own light, nearest-neighbour distance), both [M].

    A neighbour whose centre is inside the aperture counts fully; one outside contributes the surface
    brightness of a Moffat profile at its distance times the aperture area. An estimate, used only to flag.
    """
    contamination = np.zeros(x.size)
    nearest = np.full(x.size, np.inf)
    if x.size == 0 or sx.size == 0:
        return contamination, nearest
    alpha = fwhm / (2 * math.sqrt(2 ** (1 / MOFFAT_BETA) - 1))
    tree = cKDTree(np.column_stack([sx, sy]))
    area = math.pi * radius**2
    for i, near in enumerate(tree.query_ball_point(np.column_stack([x, y]), reach)):
        j = np.asarray(near, dtype=int)
        d = np.hypot(sx[j] - x[i], sy[j] - y[i])
        other = d > 0.05  # the star itself is in the list
        if not other.any():
            continue
        j, d = j[other], d[other]
        nearest[i] = d.min()
        profile = (MOFFAT_BETA - 1) / (math.pi * alpha**2) * (1 + (d / alpha) ** 2) ** -MOFFAT_BETA
        share = np.where(d <= radius, 1.0, np.minimum(profile * area, 1.0))
        contamination[i] = float((np.maximum(sf[j], 0.0) * share).sum()) / max(float(flux[i]), 1e-9)
    return contamination, nearest


# ---- one exposure ----------------------------------------------------------------------------------------
@dataclass(slots=True)
class FrameMeasurement:
    flux: np.ndarray  # [K,M]
    err: np.ndarray
    flags: np.ndarray
    radius: np.ndarray  # [K]


def _native_sky_and_centre(
    data: np.ndarray, x: np.ndarray, y: np.ndarray, dx: np.ndarray, dy: np.ndarray, fwhm: float, max_shift: np.ndarray,
    reach: float,
) -> tuple[np.ndarray, ...]:  # fmt: skip
    """``clipped_sky`` and ``bounded_centroid`` in one go, in C."""
    n, p = len(x), native.ptr
    sky, sigma, cx, cy = (np.empty(n) for _ in range(4))
    count, ok = np.empty(n, np.int64), np.empty(n, bool)
    width = max(fwhm, 1.5)
    failed = native.lib.jb_sky_and_centre(
        p(data), *data.shape, n, p(np.ascontiguousarray(x, np.float64)), p(np.ascontiguousarray(y, np.float64)),
        p(dx.astype(np.int64)), p(dy.astype(np.int64)), len(dx), SKY_CLIP_SIGMA, width / 2.3548, 1.5 * width,
        1.5 * width + reach + 1.0, p(np.ascontiguousarray(max_shift, np.float64)), CENTROID_MIN_SNR, p(sky), p(sigma),
        p(count), p(cx), p(cy), p(ok),
    )  # fmt: skip
    if failed:
        raise MemoryError
    return sky, sigma, count, cx, cy, ok


def _any_near(mask: np.ndarray, x: np.ndarray, y: np.ndarray, radius: float) -> np.ndarray:
    """[M] whether a marked pixel lies within ``radius`` of the star's pixel."""
    if native.lib is None or not native.plain(mask, np.bool_):
        return gather(mask, x, y, *ring_offsets(0.0, radius), False).any(axis=1)
    out = np.empty(len(x), bool)
    x, y = np.ascontiguousarray(x, np.float64), np.ascontiguousarray(y, np.float64)
    native.lib.jb_any_near(native.ptr(mask), *mask.shape, len(x), native.ptr(x), native.ptr(y), radius, native.ptr(out))
    return out


def measure_frame(
    data: np.ndarray, saturated: np.ndarray | None, x: np.ndarray, y: np.ndarray, fwhm: float, gain: float,
    scint: float, max_shift: np.ndarray,
) -> FrameMeasurement:  # fmt: skip
    """Measure all stars in one unresampled exposure with each aperture size. x, y: mapped positions [M]."""
    h, w = data.shape
    m, nk = x.size, len(APERTURE_FACTORS)
    radii = np.array([max(MIN_APERTURE_PX, k * fwhm) for k in APERTURE_FACTORS])
    flux, err = np.full((nk, m), np.nan), np.full((nk, m), np.nan)
    flags = np.zeros((nk, m), dtype=np.int32)
    with np.errstate(invalid="ignore"):
        on = np.isfinite(x) & np.isfinite(y) & (x >= -0.5) & (x < w - 0.5) & (y >= -0.5) & (y < h - 0.5)
    flags[:, ~on] |= int(PhotFlag.NEAR_EDGE)
    idx = np.flatnonzero(on)
    if idx.size == 0:
        return FrameMeasurement(flux, err, flags, radii)
    mx, my = x[idx], y[idx]
    r_in = max(SKY_GAP_FWHM * fwhm, radii[-1] + 1.0)
    r_out = math.sqrt(r_in**2 + max(MIN_SKY_PIXELS / math.pi, 4 * radii[-1] ** 2))
    dx, dy = ring_offsets(r_in, r_out)
    shift = max_shift[idx]
    reach = float(np.max(shift, initial=0.0))
    parts = threads.pieces(idx.size, STARS_AT_A_TIME)

    def sky_and_centre(s: slice) -> tuple[np.ndarray, ...]:
        if native.lib is not None and native.plain(data, np.float32):
            return _native_sky_and_centre(data, mx[s], my[s], dx, dy, fwhm, shift[s], reach)
        level, noise, count = clipped_sky(gather(data, mx[s], my[s], dx, dy, np.nan))
        return level, noise, count, *bounded_centroid(data, mx[s], my[s], level, noise, fwhm, shift[s], reach)

    found = threads.each(sky_and_centre, parts)
    sky, sky_sigma, n_sky, cx, cy, centred = (np.concatenate(column) for column in zip(*found, strict=True))
    common = np.where(centred, 0, int(PhotFlag.NO_CENTROID)).astype(np.int32)
    # Distance from the star to the nearest image border (pixel i covers i-0.5 .. i+0.5).
    border = np.minimum.reduce([cx + 0.5, cy + 0.5, w - 0.5 - cx, h - 0.5 - cy])
    pixels = np.ascontiguousarray(data)
    for k, r in enumerate(radii):
        total, _, _ = star_sums.sum_circle(pixels, cx, cy, float(r), subpix=0)  # subpix=0: exact pixel overlap
        area = math.pi * float(r) ** 2
        value = np.asarray(total, dtype=float) - area * sky
        with np.errstate(invalid="ignore"):
            sigma = np.sqrt(aperture_variance(value, gain, area, sky_sigma, n_sky, scint))
            cut = border < r  # part of the aperture is off the image: not measurable
            # A sky without any noise is not sky (padding or a masked region).
            good = ~cut & np.isfinite(value) & np.isfinite(sigma) & (sky_sigma > 0)
            faint = good & (value < LOW_SNR * sigma)
        f = common.copy()
        # Unmeasurable here means the aperture or its sky ring is off the image or on missing pixels.
        f[~good | (border < r + 1) | (n_sky < 0.5 * dx.size)] |= int(PhotFlag.NEAR_EDGE)
        f[faint] |= int(PhotFlag.LOW_SNR)
        if saturated is not None:
            f[_any_near(saturated, cx, cy, float(r) + 0.5)] |= int(PhotFlag.SATURATED)
        flux[k, idx], err[k, idx] = np.where(good, value, np.nan), np.where(good, sigma, np.nan)
        flags[k, idx] = f
    return FrameMeasurement(flux, err, flags, radii)


# ---- whole group ----------------------------------------------------------------------------------------
def bad_frames(fwhm: np.ndarray, ellipticity: np.ndarray, reg_rms: np.ndarray) -> np.ndarray:
    """Exposures whose focus, tracking or alignment stands far outside the rest of the group.

    An outlier must be both statistically extreme (5 robust sigma) and large enough to matter for photometry:
    40 % wider stars, ellipticity 0.2 higher, or an alignment residual 0.5 px larger than usual.
    """
    out = np.zeros(fwhm.size, dtype=bool)
    for values, minimum, relative in ((fwhm, 0.4, True), (ellipticity, 0.2, False), (reg_rms, 0.5, False)):
        middle, spread = float(nanmedian(values)), float(mad_sigma(values))
        if not np.isfinite(middle):
            continue
        excess = np.where(np.isfinite(values), values - middle, 0.0)
        out |= (excess > (minimum * middle if relative else minimum)) & (excess > 5 * spread)
    return out


def star_peaks(frames: list[FrameProducts | None], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Brightest pixel of each star in each exposure, sky included [M,N]. NaN where the star was not detected there."""
    out = np.full(xs.shape, np.nan)
    for j, p in enumerate(frames):
        on = np.isfinite(xs[:, j]) & np.isfinite(ys[:, j])
        if p is None or not len(p.sources) or not on.any():
            continue
        far, i = cKDTree(np.column_stack([p.sources["x"], p.sources["y"]])).query(np.column_stack([xs[on, j], ys[on, j]]))
        out[on, j] = np.where(far <= 2.0, p.sources["peak"][i] + p.bkg_median, np.nan)
    return out


def ceiling(peaks: np.ndarray) -> float | None:
    """The value at which the brightest star stops in exposure after exposure, or None if it does not stop.

    Seeing and the place of a star on its pixels move the peak of every star that is not cut off, by much the same share.
    A brightest star whose peak hardly moves while those of the next ones do has reached the limit of the camera, whatever
    the header says. Calibrated images need this: the flat field gives every cut pixel its own value.
    """
    seen = np.isfinite(peaks).sum(axis=1)
    rows = peaks[seen >= max(CEILING_MIN_FRAMES, 0.8 * peaks.shape[1])]
    if len(rows) <= CEILING_COMPARED:
        return None
    middle = nanmedian(rows, axis=1)
    order = np.argsort(-middle, kind="stable")
    low, high = np.nanpercentile(rows[order], [5, 95], axis=1)
    moves = (high - low) / middle[order]
    # Several stars may be cut off: the others are judged against those that are not.
    below = np.flatnonzero(middle[order] < CEILING_SHARE * middle[order[0]])[:CEILING_COMPARED]
    if below.size < CEILING_COMPARED or not moves[0] <= min(CEILING_MOVES, CEILING_QUIETER * float(np.median(moves[below]))):
        return None
    top = float(middle[order[0]])
    over = int((peaks > 1.05 * top).sum())
    return top if over <= CEILING_ODD * np.isfinite(peaks).sum() else None  # nothing shines through a ceiling


def choose_comparison(
    flux: np.ndarray, err: np.ndarray, flags: np.ndarray, frame_ok: np.ndarray, isolated: np.ndarray, limit: int
) -> np.ndarray:
    """Eligible comparison stars [M]: isolated, never saturated, bright, measured in nearly every good exposure."""
    out = np.zeros(flux.shape[0], dtype=bool)
    if not frame_ok.any():
        return out
    f, e, fl = flux[:, frame_ok], err[:, frame_ok], flags[:, frame_ok]
    present = usable(fl, f).mean(axis=1)
    saturated = ((fl & int(PhotFlag.SATURATED)) != 0).any(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = nanmedian(f / e, axis=1)
        level = nanmedian(f, axis=1)
    idx = np.empty(0, dtype=int)
    for min_snr, min_present in zip(COMPARISON_MIN_SNR, COMPARISON_MIN_PRESENT, strict=True):
        with np.errstate(invalid="ignore"):
            ok = isolated & ~saturated & (snr >= min_snr) & (present >= min_present) & (level > 0)
        idx = np.flatnonzero(ok)
        if idx.size >= 10:
            break
    out[idx[np.argsort(-level[idx], kind="stable")][:limit]] = True
    return out


def sky_positions(wcs: Any, scale: int, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RA, Dec in degrees of analysis-plane positions, NaN without a WCS (which refers to RAW pixels)."""
    if wcs is None:
        return np.full(np.shape(x), np.nan), np.full(np.shape(x), np.nan)
    k = (scale - 1) / 2
    ra, dec = wcs.all_pix2world(x * scale + k, y * scale + k, 0)  # origin 0: 0-based pixels
    return np.asarray(ra, dtype=float) % 360.0, np.asarray(dec, dtype=float)


def _group_sky(
    group: FrameGroup, frames: dict[int, FrameProducts], notes: list[str]
) -> tuple[Any, np.ndarray]:
    """(WCS or None, matrix from reference to that WCS's analysis pixels). Notes anything but the usual case."""
    from ..imaging.products import sky_reference

    found = sky_reference(group, frames)
    if found is None:
        return None, np.eye(3)
    exposure, wcs, origin, to_frame = found
    if exposure.id != group.reference_id:
        notes.append(
            f"Sky positions come from the plate solution of {exposure.name}, carried over by the alignment of the "
            "exposures, because the reference exposure has none."
        )
    if origin != "header":
        error = (exposure.solution or {}).get("error_arcsec")
        margin = f", with an estimated error of {error:.0f} arcsec" if isinstance(error, (int, float)) else ""
        notes.append(f"Sky positions were worked out by {origin}{margin}. The file itself holds no usable solution.")
    return wcs, to_frame


def _field_position(
    group: FrameGroup, wcs: Any, to_frame: np.ndarray, scale: int, xc: float, yc: float
) -> tuple[float | None, float | None]:
    ra, dec = sky_positions(wcs, scale, *apply_transform(to_frame, np.array([xc]), np.array([yc])))
    if np.isfinite(ra[0]) and np.isfinite(dec[0]):
        return float(ra[0]), float(dec[0])
    for e in group.exposures:
        if e.ra_deg is not None and e.dec_deg is not None:
            return e.ra_deg, e.dec_deg
    return None, None


def build_photometry(
    group: FrameGroup,
    products: ProductStore,
    settings: Settings,
    progress: Progress,
    max_stars: int = MAX_STARS,
) -> PhotometrySet:
    """Measure and correct every star of a group. Raises InsufficientData if no ensemble can be formed."""
    if any(e.is_stack for e in group.exposures):
        raise InsufficientData("Stacked images are never used to measure changes in brightness. Open them on the Deep Sky page.")
    notes: list[str] = []
    dated = sorted((e for e in group.dated if e.id is not None), key=lambda e: e.jd_utc_mid or 0.0)
    if len(dated) < len(group.exposures):
        notes.append(
            f"{len(group.exposures) - len(dated)} exposure(s) without a usable time were left out: they cannot be "
            "placed on a light curve."
        )
    if len(dated) < 2:
        raise InsufficientData("Fewer than two exposures with a valid time are available for photometry.")

    frames = products.register(group, lambda f, m="": progress(0.25 * f, m or "Aligning exposures"))
    ref_id = group.reference_id
    if ref_id is None or ref_id not in frames:
        raise InsufficientData("The exposures could not be aligned to a common reference, so stars cannot be followed.")
    reference = frames[ref_id]
    scale, plane = reference.scale, reference.plane
    ids = [int(e.id) for e in dated if e.id is not None]
    transforms = stack_transforms(frames, ids, ref_id)
    registered = np.isfinite(transforms).all(axis=(1, 2))
    if registered.sum() < 2:
        raise InsufficientData("Fewer than two exposures could be aligned, so brightness cannot be compared over time.")

    # -- star list
    sources = reference.sources
    origin = "the reference exposure"
    if registered.sum() >= MIN_FRAMES_FOR_MASTER:
        master = products.master(group, lambda f, m="": progress(0.25 + 0.2 * f, m or "Combining exposures"))
        if len(master.sources):
            sources, origin = master.sources, f"the average of {master.n_frames} aligned exposures"
        del master  # full-size images: not needed while the exposures are measured
    valid = np.isfinite(sources["x"]) & np.isfinite(sources["y"]) & np.isfinite(sources["flux"]) & (sources["flux"] > 0)
    sources = sources[valid]
    if len(sources) == 0:
        raise InsufficientData("No stars were detected in this group.")
    # Hot pixels also "detect". They are fixed on the sensor, not on the sky, and are no use as stars.
    starry = star_like(sources, 0.0)
    if not starry.all():
        notes.append(f"{int((~starry).sum())} detections were left out: too sharp to be stars (hot pixels, cosmic rays).")
        sources = sources[starry]
    if len(sources) == 0:
        raise InsufficientData("Nothing detected in this group has the shape of a star.")
    sources = sources[np.argsort(-sources["flux"], kind="stable")]
    limit = max(1, min(int(max_stars), max(200, MAX_POINTS // len(ids))))
    stars = sources[:limit]
    notes.append(f"Star list: {len(stars)} stars detected in {origin}.")
    if len(sources) > len(stars):
        notes.append(f"{len(sources) - len(stars)} fainter stars were not measured (limit {limit}, brightest first).")
    x_ref, y_ref = stars["x"].astype(float), stars["y"].astype(float)

    # -- per-exposure quantities
    n, m, nk = len(ids), len(stars), len(APERTURE_FACTORS)
    prods = [frames.get(i) for i in ids]

    def column(name: str) -> np.ndarray:
        return np.array([float(getattr(p, name)) if p is not None else np.nan for p in prods])

    fwhm, sky, sky_rms = column("fwhm_px"), column("bkg_median"), column("bkg_rms")
    group_fwhm = float(nanmedian(np.where(registered, fwhm, np.nan)))
    if not group_fwhm > 0:
        raise InsufficientData("No star image was clean enough to measure its width, so an aperture cannot be chosen.")
    no_width = registered & ~(np.isfinite(fwhm) & (fwhm > 0))
    if no_width.any():
        notes.append(
            f"{int(no_width.sum())} exposure(s) had no measurable star width; the group's median was used and they "
            "are flagged."
        )
    exptime = np.array([e.exposure_s if e.exposure_s and e.exposure_s > 0 else np.nan for e in dated], dtype=float)
    jd = np.array([e.jd_utc_mid for e in dated], dtype=float)
    ref_h, ref_w = reference.shape
    xc, yc = (ref_w - 1) / 2, (ref_h - 1) / 2
    ref_exposure = next((e for e in group.exposures if e.id == ref_id), dated[0])
    wcs, to_frame = _group_sky(group, frames, notes)
    ra0, dec0 = _field_position(group, wcs, to_frame, scale, xc, yc)
    site = timing.resolve_site([ref_exposure, *dated], settings)
    air = timing.airmass(jd, ra0, dec0, site)
    airmass = np.full(n, np.nan) if air is None else air
    if air is None:
        missing = "observing site" if site is None else "sky position"
        notes.append(f"Airmass is unknown because the {missing} is missing.")
    bjd = timing.to_bjd_tdb(jd, ra0, dec0, site)

    aperture_mm, aperture_source = telescope_aperture_mm(ref_exposure)
    if aperture_mm is None and settings.telescope_aperture_mm:
        aperture_mm, aperture_source = settings.telescope_aperture_mm, "Settings"
    if aperture_mm is None:
        notes.append(
            "Scintillation is not included in the error bars: the telescope's aperture is not in the headers. "
            "It can be entered in Settings."
        )
    else:
        extra = "" if np.isfinite(airmass).all() else " (airmass 1 assumed where unknown, a lower limit)"
        notes.append(f"Scintillation included for a {aperture_mm:.0f} mm aperture from {aperture_source}{extra}.")
    elev = site.elev_m if site is not None and site.elev_m is not None else 0.0

    plane_is_mean = scale == 2 and plane == "G"
    if any(e.channels == 3 for e in dated):
        notes.append("Colour files were already interpolated from the Bayer mosaic, which hides part of the pixel noise.")
    if len({e.gain for e in dated}) > 1 or len({e.exposure_s for e in dated}) > 1:
        notes.append("Exposure time or camera gain changes within this group; brightness was put on a common scale.")

    # -- neighbours, judged once in the reference frame
    reach = 6.0 * group_fwhm + 5.0
    contamination = np.zeros((nk, m))
    nearest = np.full(m, np.inf)
    for k, factor in enumerate(APERTURE_FACTORS):
        contamination[k], nearest = neighbour_light(
            x_ref, y_ref, stars["flux"], sources["x"], sources["y"], sources["flux"],
            max(MIN_APERTURE_PX, factor * group_fwhm), group_fwhm, reach,
        )  # fmt: skip
    # The centroid may move by registration-sized errors only, and never a third of the way to a neighbour.
    max_shift = np.minimum(max(0.75, 0.5 * group_fwhm), 0.3 * nearest)

    flux = np.full((nk, m, n), np.nan, dtype=np.float32)
    err = np.full((nk, m, n), np.nan, dtype=np.float32)
    flags = np.zeros((nk, m, n), dtype=np.int32)
    radius = np.full((nk, n), np.nan)
    xs, ys = inverse_positions(transforms, x_ref, y_ref)  # [M,N]
    single = [e for j, e in enumerate(dated) if registered[j]]
    hot, hot_note, again = hotpixels.find(
        single, frames, ref_exposure, products, lambda f, msg="": progress(0.45 + 0.15 * f, msg)
    )
    if hot_note:
        notes.append(hot_note)
    if again:
        products.incomplete.add(group.key)
    gains: np.ndarray | None = None
    unreadable = 0
    for j, exposure in enumerate(dated):
        progress(0.6 + 0.35 * j / n, f"Measuring stars in {exposure.name}")
        if prods[j] is None:
            flags[:, :, j] = int(PhotFlag.BAD_FRAME)
            unreadable += 1
            continue
        if not registered[j]:
            flags[:, :, j] = int(PhotFlag.NOT_REGISTERED)
            continue
        try:
            frame = products.frame(exposure)
        except (FitsReadError, OSError) as exc:
            products.failures[ids[j]] = str(exc)
            flags[:, :, j] = int(PhotFlag.BAD_FRAME)
            unreadable += 1
            continue
        if gains is None:
            step = frame.step or adu_step(frame.data, plane_is_mean)
            sample = np.ravel(frame.data)[:: max(1, frame.data.size // 200000)]
            low = float(np.nanpercentile(sample, 0.1))  # near the darkest sky: a lower limit to the true sky signal
            bound = float((sky[j] - low) / sky_rms[j] ** 2) if sky_rms[j] > 0 else None
            # Mixing camera gain settings would mix different slopes.
            one_setting = len({(e.gain, e.egain) for e in dated}) == 1
            transfer = photon_transfer_gain(sky[registered], sky_rms[registered]) if one_setting else None
            gains, gain_notes = effective_gain(dated, plane, step, transfer, bound)
            notes.extend(gain_notes)
        width = group_fwhm if no_width[j] else float(fwhm[j])
        scint = 0.0
        if aperture_mm is not None and np.isfinite(exptime[j]):
            x_air = float(airmass[j]) if np.isfinite(airmass[j]) else 1.0
            scint = scintillation(aperture_mm, x_air, float(exptime[j]), elev)
        got = measure_frame(frame.data, frame.saturated, xs[:, j], ys[:, j], width, float(gains[j]), scint, max_shift)
        del frame
        if hot is not None:
            extra_light = hotpixels.light_in_apertures(hot, xs[:, j], ys[:, j], got.radius)
            with np.errstate(invalid="ignore"):
                got.flags[extra_light > got.err] |= int(PhotFlag.HOT_PIXEL)
        flux[:, :, j], err[:, :, j], flags[:, :, j], radius[:, j] = got.flux, got.err, got.flags, got.radius
    if gains is None:
        raise InsufficientData("None of the aligned exposures could be read for photometry.")
    if unreadable:
        notes.append(f"{unreadable} exposure(s) could not be read; they appear as flagged gaps.")
    unaligned = sum(1 for j in range(n) if prods[j] is not None and not registered[j])
    if unaligned:
        notes.append(f"{unaligned} exposure(s) could not be aligned; they appear as flagged gaps.")

    peaks = star_peaks(prods, xs, ys)
    one_camera = len({(e.gain, e.egain) for e in dated}) == 1
    top = ceiling(peaks) if one_camera else None
    known = nanmedian(column("saturation_adu"))
    if top is not None and not top >= known:
        with np.errstate(invalid="ignore"):
            cut = peaks >= CEILING_SHARE * top
        flags[:, cut] |= int(PhotFlag.SATURATED)
        limit_note = f", although the files allow {known:.0f}" if np.isfinite(known) else ""
        notes.append(
            f"{int((cut.mean(axis=1) > 0.05).sum())} star(s) are overexposed: their brightest pixel stops at about {top:.0f} "
            f"in exposure after exposure{limit_note}."
        )

    poor = bad_frames(fwhm, column("ellipticity"), column("reg_rms_px")) | no_width
    flags[:, :, poor] |= int(PhotFlag.BAD_FRAME)
    for k in range(nk):
        flags[k, contamination[k] > BLEND_FRACTION, :] |= int(PhotFlag.BLENDED)

    # -- ensemble, for each aperture size
    progress(0.95, "Comparing stars with each other")
    if not np.isfinite(exptime).all():
        notes.append("Some exposure times are missing; the group's median was assumed for the brightness scale.")
    typical_time = float(nanmedian(exptime))
    per_time = np.where(np.isfinite(exptime), exptime, typical_time if np.isfinite(typical_time) else 1.0)
    to_rate = gains / per_time  # electrons per second: comparable across exposure times and gains
    solutions: list[tuple[int, Solution, np.ndarray]] = []
    reason = ""
    for k in range(nk):
        try:
            solution, cloudy = _solve(flux[k], err[k], flags[k], to_rate, registered & ~poor, contamination[k])
        except InsufficientData as exc:
            reason = str(exc)
            continue
        solutions.append((k, solution, cloudy))
    if not solutions:
        raise InsufficientData(reason)
    best, sol, cloudy = _best_aperture(solutions, flux, err)
    final_flags = flags[best].copy()
    final_flags[:, cloudy] |= int(PhotFlag.CLOUDY)
    # Measured, but too little of the ensemble was available in that exposure to correct it.
    final_flags[np.isfinite(flux[best]) & ~np.isfinite(sol.rel_flux)] |= int(PhotFlag.BAD_FRAME)
    notes.append(
        f"Aperture radius {APERTURE_FACTORS[best]:g} x FWHM of each exposure, chosen for the whole group because it "
        f"gave the smallest typical scatter of bright stars among {', '.join(f'{k:g}' for k in APERTURE_FACTORS)}."
    )
    if hot is not None:
        touched = int(((final_flags & int(PhotFlag.HOT_PIXEL)) != 0).any(axis=1).sum())
        notes.append(
            f"{len(hot.x)} {HOT_PIXELS_FOUND}. {touched} of {m} stars had one in their aperture that adds more "
            "than the measurement error in some exposures; those points are flagged and not used."
        )
    if sol.n_rejected:
        notes.append(f"{sol.n_rejected} comparison star(s) were rejected because they scattered more than their peers.")
    _, runs, flips = segments(jd, rotation_deg(transforms), settings.session_gap_hours)
    if flips:
        notes.append(
            f"{flips} meridian flip(s): stars land on different pixels afterwards, so a small step in brightness is "
            "possible. No step was removed."
        )
    if runs > 1:
        notes.append(f"{runs} separate observing runs: small offsets between them are possible and were not removed.")

    # Shift of the field centre in each exposure relative to the reference.
    cx, cy = inverse_positions(transforms, np.array([xc]), np.array([yc]))
    ra, dec = sky_positions(wcs, scale, *apply_transform(to_frame, x_ref, y_ref))
    progress(1.0, "Photometry finished")
    return PhotometrySet(
        group_key=group.key,
        plane=plane,
        scale=scale,
        filter=group.filter,
        reference_id=int(ref_id),
        exposure_ids=np.array(ids, dtype=np.int64),
        jd_utc_mid=jd,
        bjd_tdb=np.full(n, np.nan) if bjd is None else bjd,
        time_note=timing.time_note(ra0, dec0, site),
        exptime=exptime,
        airmass=airmass,
        fwhm=fwhm,
        sky=sky,
        zero_point=sol.zero_point,
        zero_point_err=sol.zero_point_err,
        dx=cx[0] - xc,
        dy=cy[0] - yc,
        star_ids=np.arange(m, dtype=np.int64),
        x_ref=x_ref,
        y_ref=y_ref,
        ra=ra,
        dec=dec,
        flux=flux[best].astype(np.float64),
        flux_err=err[best].astype(np.float64),
        flags=final_flags,
        rel_flux=sol.rel_flux,
        rel_flux_err=sol.rel_flux_err,
        comp_weight=sol.weight,
        rms=sol.rms,
        expected_rms=sol.expected_rms,
        aperture_px=radius[best],
        notes=notes,
    )


def _solve(
    flux: np.ndarray, err: np.ndarray, flags: np.ndarray, to_rate: np.ndarray, frame_ok: np.ndarray,
    contamination: np.ndarray,
) -> tuple[Solution, np.ndarray]:  # fmt: skip
    """Two passes: the first finds clouded exposures, the second keeps them out of levels and scatter."""
    rate, rate_err = flux.astype(np.float64) * to_rate, err.astype(np.float64) * to_rate
    # Poor exposures are still corrected (and stay flagged); frame_ok keeps them from influencing the solution.
    present = usable(flags & ~int(PhotFlag.BAD_FRAME), rate)
    isolated = contamination <= BLEND_FRACTION
    frame_ok = frame_ok & present.any(axis=0)

    def once(ok: np.ndarray) -> tuple[Solution, np.ndarray]:
        s = solve(rate, rate_err, present, ok, choose_comparison(rate, rate_err, flags, ok, isolated, MAX_COMPARISON))
        with np.errstate(invalid="ignore"):
            return s, s.zero_point < CLOUDY_BELOW

    sol, cloudy = once(frame_ok)
    if (cloudy & frame_ok).any() and (frame_ok & ~cloudy).sum() >= 2:
        sol, cloudy = once(frame_ok & ~cloudy)
    return sol, cloudy


def _best_aperture(
    solutions: list[tuple[int, Solution, np.ndarray]], flux: np.ndarray, err: np.ndarray
) -> tuple[int, Solution, np.ndarray]:
    """The aperture with the smallest median scatter over one common set of bright stars."""
    k0 = solutions[0][0]
    finite = np.logical_and.reduce([np.isfinite(s.rms) for _, s, _ in solutions])
    with np.errstate(divide="ignore", invalid="ignore"):
        bright = finite & (nanmedian(flux[k0] / err[k0], axis=1) >= COMPARISON_MIN_SNR[0])
    if bright.sum() < MIN_BRIGHT_FOR_CHOICE:
        bright = finite
    if not bright.any():
        return solutions[0]
    return solutions[int(np.argmin([float(nanmedian(s.rms[bright])) for _, s, _ in solutions]))]
