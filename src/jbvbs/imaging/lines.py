"""Straight lines in images: geometry, a fast search over every position, angle and length, and tracing.

Search: the fast discrete Radon transform (Brady 1998, SIAM J. Comput. 27, 107), used for streaks by Nir, Zackay &
Ofek 2018 (AJ 156, 229). It adds up the pixels along every distinct line by joining strips of 1, 2, 4, 8 ... rows, so
the sums over partial lines come for free and trails that begin or end inside the frame are searched as well. Summing
along the whole trail reveals streaks far too faint to see in single pixels.

Angles are measured in the image: 0 along +x (right), increasing towards +y. Row 0 is drawn at the top, so they
increase clockwise on the screen. A line has no direction, so its angle lies in [0, 180).
All coordinates are 0-based pixel centres.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import curve_fit

MAD_TO_SIGMA = 1.4826
SIGMA_TO_FWHM = 2.3548
WINSOR = 3.0  # a single pixel may add at most this many sigma, so a star or cosmic ray cannot pose as a line


# ---- geometry ----------------------------------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class Segment:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    @property
    def angle(self) -> float:
        """Degrees in [0, 180), from +x towards +y."""
        return math.degrees(math.atan2(self.y2 - self.y1, self.x2 - self.x1)) % 180.0

    @property
    def middle(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    def at(self, distance: float) -> tuple[float, float]:
        """The point this far from the first end, towards (or beyond) the second."""
        f = distance / self.length
        return self.x1 + f * (self.x2 - self.x1), self.y1 + f * (self.y2 - self.y1)

    def coordinates(self, x, y):
        """(distance along the line from the first end, signed distance from the line). Arrays are fine."""
        ux, uy = (self.x2 - self.x1) / self.length, (self.y2 - self.y1) / self.length
        dx, dy = np.asarray(x) - self.x1, np.asarray(y) - self.y1
        return dx * ux + dy * uy, dy * ux - dx * uy

    def distance(self, x, y):
        """Distance of points from the segment itself, not from its extension."""
        along, across = self.coordinates(x, y)
        beyond = np.maximum(0.0, np.maximum(-along, along - self.length))
        return np.hypot(across, beyond)

    def mapped(self, T: np.ndarray) -> Segment:
        """The segment after a 3x3 transform [x', y', 1] = T @ [x, y, 1]."""
        (xa, xb), (ya, yb), _ = T @ np.array([[self.x1, self.x2], [self.y1, self.y2], [1.0, 1.0]])
        return Segment(float(xa), float(ya), float(xb), float(yb))


def angle_between(a: float, b: float) -> float:
    """Smallest angle between two undirected lines, 0..90 degrees."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def clip(seg: Segment, width: int, height: int) -> Segment | None:
    """The part of a segment inside the frame (pixel centres 0..width-1, 0..height-1), Liang-Barsky method."""
    dx, dy = seg.x2 - seg.x1, seg.y2 - seg.y1
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, seg.x1),
        (dx, width - 1 - seg.x1),
        (-dy, seg.y1),
        (dy, height - 1 - seg.y1),
    ):
        if p == 0:
            if q < 0:
                return None  # parallel to this border and outside it
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
    if t0 >= t1:
        return None
    return Segment(seg.x1 + t0 * dx, seg.y1 + t0 * dy, seg.x1 + t1 * dx, seg.y1 + t1 * dy)


def lengthen(seg: Segment, extra: float) -> Segment:
    """The segment with ``extra`` px added at both ends."""
    return Segment(*seg.at(-extra), *seg.at(seg.length + extra))


def chord(seg: Segment, width: int, height: int) -> Segment | None:
    """The full line through the segment, from one border of the frame to the other."""
    return clip(lengthen(seg, 2.0 * (width + height)), width, height)


# ---- preparing an image for the search -------------------------------------------------------------------
def block_mean(data: np.ndarray, block: int, low: float, high: float) -> np.ndarray:
    """Mean of block x block cells after limiting each pixel to [low, high]. NaN where a cell holds a NaN.

    Works in strips so that no second full-size image is needed. Leftover rows and columns are cropped.
    """
    h, w = data.shape[0] // block, data.shape[1] // block
    out = np.empty((h, w), np.float32)
    step = max(1, 256 // block)
    for top in range(0, h, step):
        rows = min(step, h - top)
        part = np.clip(data[top * block : (top + rows) * block, : w * block], low, high)
        out[top : top + rows] = part.reshape(rows, block, w, block).mean(axis=(1, 3))
    return out


def binned_to_full(value: float, block: int) -> float:
    """Centre of a binned pixel in the coordinates of the unbinned image."""
    return value * block + (block - 1) / 2


def mask_discs(shape: tuple[int, int], x: np.ndarray, y: np.ndarray, r: np.ndarray) -> np.ndarray:
    """True inside any of the circles."""
    out = np.zeros(shape, bool)
    for cx, cy, cr in zip(x.tolist(), y.tolist(), r.tolist(), strict=True):
        x0, x1 = max(0, math.floor(cx - cr)), min(shape[1], math.ceil(cx + cr) + 1)
        y0, y1 = max(0, math.floor(cy - cr)), min(shape[0], math.ceil(cy + cr) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        out[y0:y1, x0:x1] |= (xx - cx) ** 2 + (yy - cy) ** 2 <= cr * cr
    return out


def mask_segment(shape: tuple[int, int], seg: Segment, half_width: float) -> np.ndarray:
    """True within ``half_width`` of the segment."""
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return seg.distance(xx, yy) <= half_width


def robust_sigma(values: np.ndarray) -> float:
    """Standard deviation from the median absolute deviation; NaN values are ignored."""
    v = values[np.isfinite(values)]
    if v.size == 0:
        return float("nan")
    return float(MAD_TO_SIGMA * np.median(np.abs(v - np.median(v))))


def destripe(z: np.ndarray, good: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the median of every row and then of every column, in place. Returns both sets of offsets.

    Sensor banding and bad columns would otherwise dominate a line search. A real trail is removed as well only if
    it stays within one binned pixel of a row or column over most of the frame, which needs an angle within a few
    hundredths of a degree of the sensor axes.
    """
    work = np.where(good, z, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows without a single good pixel
        rows = np.nan_to_num(np.nanmedian(work, axis=1)).astype(np.float32)
        work -= rows[:, None]
        cols = np.nan_to_num(np.nanmedian(work, axis=0)).astype(np.float32)
    z -= rows[:, None]
    z -= cols[None, :]
    return rows, cols


# ---- fast Radon transform -----------------------------------------------------------------------------------
def _join(a: np.ndarray) -> np.ndarray:
    """Sums over strips twice as tall. ``a[strip, shift, x]`` is the sum along the line that enters the strip's first
    row at x and leaves its last row at x + shift.

    A line shifting by s over the double strip shifts by floor(s/2) in each half, and the lower half begins
    ceil(s/2) further right.
    """
    strips, h, width = a.shape
    top, bottom = a[0::2], a[1::2]
    out = np.empty((strips // 2, 2 * h, width), np.float32)
    for shift in range(2 * h):
        half, step = shift // 2, (shift + 1) // 2
        out[:, shift] = top[:, half]
        if step < width:
            out[:, shift, : width - step] += bottom[:, half, step:]
    return out


def radon_levels(image: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    """(strip height h, sums[strip, shift, x + pad]) for h = 2, 4, 8 ... where pad is the number of rows.

    Covers lines within 45 degrees of the columns that lean right going down: 0 <= shift < h. The padding on the
    left holds lines that enter the frame through its left border.
    """
    ny, nx = image.shape
    sums = np.zeros((ny, 1, nx + ny), np.float32)
    sums[:, 0, ny:] = image
    h = 1
    while sums.shape[0] > 1:
        if sums.shape[0] % 2:
            sums = np.concatenate([sums, np.zeros((1, *sums.shape[1:]), np.float32)])
        sums = _join(sums)
        h *= 2
        yield h, sums


@dataclass(slots=True, frozen=True)
class Hit:
    """The most significant line of one search, in the pixels of the searched image."""

    segment: Segment
    significance: float  # sigma of the summed signal, after calibration on the frame's other lines
    trials: int  # lines compared; they overlap, so this overstates the number of independent ones


def _to_image(quadrant: int, x: float, row: float, shape: tuple[int, int]) -> tuple[float, float]:
    """Undo the flips and transposition of ``_quadrants``: returns image (x, y)."""
    ny, nx = shape
    if quadrant == 0:
        return x, row
    if quadrant == 1:
        return nx - 1 - x, row
    if quadrant == 2:
        return row, x
    return row, ny - 1 - x


def _quadrants(a: np.ndarray) -> tuple[np.ndarray, ...]:
    """Views in which every possible line leans right by at most 45 degrees in one of the four."""
    return a, a[:, ::-1], a.T, a.T[:, ::-1]


def strongest_line(z: np.ndarray, good: np.ndarray, min_height: int, min_fill: float = 0.5) -> Hit | None:
    """The most significant straight line of any position, angle and (power of two) length.

    ``z`` is the image in units of its noise. A line needs ``min_height`` rows (or columns) and valid pixels over at
    least ``min_fill`` of them. The sum over n pixels has a noise of sqrt(n); neighbouring pixels are never fully
    independent, so the result is divided by the scatter that all lines of the same length actually show.
    """
    limited = np.where(good, np.clip(z, -WINSOR, WINSOR), 0).astype(np.float32)
    best: tuple[float, int, int, int, int, int] | None = None
    trials = 0
    for q, (image, valid) in enumerate(zip(_quadrants(limited), _quadrants(good), strict=True)):
        ny = image.shape[0]
        pairs = zip(radon_levels(image), radon_levels(valid), strict=True)
        for (h, sums), (_, counts) in pairs:
            if h < min_height:
                continue
            usable = counts >= min_fill * min(h, ny)
            n = int(np.count_nonzero(usable))
            if n == 0:
                continue
            trials += n
            snr = np.zeros_like(sums)
            np.divide(sums, np.sqrt(counts), out=snr, where=usable)
            sample = snr[usable][:: max(1, n // 100_000)]
            centre = float(np.median(sample))
            scale = max(1.0, float(MAD_TO_SIGMA * np.median(np.abs(sample - centre))))
            i = int(np.argmax(snr))
            value = (float(snr.flat[i]) - max(0.0, centre)) / scale
            if best is None or value > best[0]:
                strip, shift, x = (int(v) for v in np.unravel_index(i, snr.shape))
                best = (value, q, h, strip, shift, x - ny)
            del usable, snr
    if best is None:
        return None
    value, q, h, strip, shift, x0 = best
    row = strip * h
    a = _to_image(q, x0, row, z.shape)
    b = _to_image(q, x0 + shift, row + h - 1, z.shape)
    seg = clip(Segment(*a, *b), z.shape[1], z.shape[0])
    return None if seg is None or seg.length < 2 else Hit(seg, value, trials)


# ---- tracing one line at full resolution ---------------------------------------------------------------------
@dataclass(slots=True)
class Trace:
    """A line measured on the unbinned, background-subtracted image. Brightness is in ADU of that image."""

    segment: Segment
    fwhm: float  # across the line, NaN if the profile could not be fitted
    fwhm_err: float
    peak: float  # brightness of the ridge, ADU per pixel, from the profile fit
    per_length: float  # mean light per pixel of length
    per_length_err: float
    flux: float  # all light along the visible length; hidden parts are not filled in
    flux_err: float
    end_states: tuple[str, str]  # "edge" | "inside" | "hidden", for the first and second end
    end_err: float  # px along the line, for ends inside the frame
    taper: tuple[float, float]  # brightness of the first and last sixth relative to the middle half
    taper_err: tuple[float, float]
    modulation: float  # intrinsic relative scatter of brightness along the line, NaN if not measurable
    visible: float  # share of the length on which light is detected, NaN if too faint to judge
    period_px: float  # repeating brightness changes, NaN if none is significant
    period_fap: float
    profile: list[float | None]  # light per pixel of length in equal steps, None where hidden

    @property
    def snr(self) -> float:
        return self.flux / self.flux_err if self.flux_err > 0 else 0.0


Hidden = Callable[[np.ndarray, np.ndarray], np.ndarray]


def straighten(data: np.ndarray, seg: Segment, half: int, hidden: Hidden | None) -> np.ndarray:
    """[along, across] image of the line's surroundings: 1 px steps, across = -half..half. NaN outside or hidden."""
    n = max(2, int(math.floor(seg.length)) + 1)
    ux, uy = (seg.x2 - seg.x1) / seg.length, (seg.y2 - seg.y1) / seg.length
    along = np.arange(n, dtype=np.float64)[:, None]
    across = np.arange(-half, half + 1, dtype=np.float64)[None, :]
    x = seg.x1 + along * ux - across * uy  # the normal is (-uy, ux), as in Segment.coordinates
    y = seg.y1 + along * uy + across * ux
    out = map_coordinates(data, [y, x], output=np.float32, order=1, mode="constant", cval=np.nan)
    if hidden is not None:
        out[hidden(x, y)] = np.nan
    return out


def _nan(function: Callable, a: np.ndarray, **kwargs) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return function(a, **kwargs)


def _chunks(strip: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean cross profile of ``count`` equal pieces and their centres along the line in 0..1."""
    edges = np.linspace(0, strip.shape[0], count + 1).astype(int)
    rows = [_nan(np.nanmean, strip[a:b], axis=0) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return np.array(rows), (edges[:-1] + edges[1:] - 1) / 2 / max(1, strip.shape[0] - 1)


def _align(data: np.ndarray, seg: Segment, noise: float, reach: float, star: float, hidden: Hidden) -> Segment:
    """Shift both ends sideways to where the light along the line is greatest.

    Every combination of the two shifts within ``reach`` is tried on profiles averaged over 24 pieces and smoothed to
    the star width. This uses all of the light at once, so it works where no single piece shows the trail.
    """
    half = int(math.ceil(reach + 3 * star)) + 1
    strip = np.clip(straighten(data, seg, half, hidden), -5 * noise, 5 * noise)
    count = min(24, strip.shape[0] // 2)
    if count < 2:
        return seg
    rows, where = _chunks(strip, count)
    rows = np.nan_to_num(rows)
    rows = gaussian_filter1d(rows, max(0.5, star / SIGMA_TO_FWHM), axis=1)
    index = np.arange(count)
    first = last = 0.0
    for step, span in ((0.5, reach), (0.1, 0.6)):
        shifts = np.arange(-span, span + step / 2, step)
        a, b = np.meshgrid(first + shifts, last + shifts, indexing="ij")
        offset = a[..., None] * (1 - where) + b[..., None] * where + half  # [n, n, pieces]
        offset = np.clip(offset, 0, 2 * half - 1e-6)
        low = offset.astype(np.intp)
        part = offset - low
        total = (rows[index, low] * (1 - part) + rows[index, low + 1] * part).sum(axis=-1)
        i, j = np.unravel_index(int(np.argmax(total)), total.shape)
        first, last = float(a[i, j]), float(b[i, j])
    ux, uy = (seg.x2 - seg.x1) / seg.length, (seg.y2 - seg.y1) / seg.length
    return Segment(seg.x1 - first * uy, seg.y1 + first * ux, seg.x2 - last * uy, seg.y2 + last * ux)


def best_run(values: np.ndarray, level: float) -> tuple[int, int]:
    """First and last index of the run whose sum of (value - level) is largest. NaN counts as no information.

    With ``level`` at half the signal this is the maximum-likelihood position of the two ends of a uniform signal in
    Gaussian noise.
    """
    total = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(values), values - level, 0.0))])
    gain = total[1:] - np.minimum.accumulate(total[:-1])
    last = int(np.argmax(gain))
    return int(np.argmin(total[: last + 1])), last


def drop_spikes(light: np.ndarray, sigma: float) -> None:
    """Blank steps far brighter than both neighbours on each side, in place: hot pixels and cosmic rays on the line.

    One pixel reaches at most two steps, so the median of five steps ignores it. Real light is blurred like a star:
    for a FWHM of 3 px the median of five is still 0.7 of the peak, so even a brief flash stays below twice the median.
    """
    if light.size < 5:
        return
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(light, 2, constant_values=np.nan), 5)
    around = _nan(np.nanmedian, windows, axis=1)
    with np.errstate(invalid="ignore"):
        light[light - around > 6 * sigma + np.maximum(around, 0)] = np.nan


def _light(strip: np.ndarray, core: int) -> tuple[np.ndarray, float]:
    """(light within ``core`` px of the line at every step along it, its noise), free of the local sky.

    The noise is the scatter of equally wide sums beside the line, so correlated pixels and faint stars are included.
    """
    half = strip.shape[1] // 2
    width = 2 * core + 1
    left, right = strip[:, :width], strip[:, -width:]
    light = strip[:, half - core : half + core + 1].sum(axis=1, dtype=np.float64)
    beside = np.stack([left.sum(axis=1, dtype=np.float64), right.sum(axis=1, dtype=np.float64)], axis=1)
    # Sky along the line in pieces of about 64 px: long enough to be precise, short enough to follow gradients.
    pieces = max(1, strip.shape[0] // 64)
    edges = np.linspace(0, strip.shape[0], pieces + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        sky = _nan(np.nanmedian, beside[a:b])
        if np.isfinite(sky):
            light[a:b] -= sky
            beside[a:b] -= sky
    sigma = robust_sigma(beside)
    drop_spikes(light, sigma)
    return light, sigma


def _profile_fit(profile: np.ndarray, star: float) -> tuple[float, float, float, float]:
    """(FWHM, its error, height, centre) of a Gaussian plus constant fitted across the line; NaN if that fails."""
    half = len(profile) // 2
    offset = np.arange(-half, half + 1, dtype=np.float64)
    ok = np.isfinite(profile)
    failed = (float("nan"),) * 4
    if ok.sum() < 6:
        return failed

    def shape(o, height, centre, sigma, base):
        return base + height * np.exp(-0.5 * ((o - centre) / sigma) ** 2)

    base = float(np.median(profile[ok]))
    height = float(np.nanmax(profile[half - 2 : half + 3]) - base) if ok[half - 2 : half + 3].any() else 0.0
    if height <= 0:
        return failed
    limits = ([0, -half / 2, 0.2, -np.inf], [np.inf, half / 2, half, np.inf])
    start = [height, 0.0, float(np.clip(star / SIGMA_TO_FWHM, 0.4, half / 2)), base]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit, cov = curve_fit(shape, offset[ok], profile[ok], p0=start, bounds=limits, max_nfev=400)
    except (RuntimeError, ValueError):
        return failed
    err = math.sqrt(cov[2, 2]) if np.isfinite(cov[2, 2]) and cov[2, 2] >= 0 else float("nan")
    return float(fit[2]) * SIGMA_TO_FWHM, err * SIGMA_TO_FWHM, float(fit[0]), float(fit[1])


def binned_light(light: np.ndarray, noise: float, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and error of the light in equal pieces; NaN where less than half of a piece is visible."""
    edges = np.linspace(0, len(light), bins + 1).astype(int)
    mean, err = np.full(bins, np.nan), np.full(bins, np.nan)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        part = light[a:b]
        part = part[np.isfinite(part)]
        if part.size and part.size >= 0.5 * (b - a):
            mean[i], err[i] = part.mean(), noise / math.sqrt(part.size)
    return mean, err


def intrinsic_scatter(mean: np.ndarray, err: np.ndarray) -> float:
    """Scatter beyond the noise, relative to the mean level. NaN with fewer than five values."""
    ok = np.isfinite(mean) & np.isfinite(err)
    if ok.sum() < 5 or mean[ok].mean() <= 0:
        return float("nan")
    extra = np.var(mean[ok], ddof=1) - np.mean(err[ok] ** 2)
    return float(math.sqrt(max(0.0, extra)) / mean[ok].mean())


def _period(light: np.ndarray, noise: float, star: float) -> tuple[float, float]:
    """(period in px, false-alarm probability) of repeating brightness changes along the line; NaN if not testable.

    Steps of a third of the star width ``star`` (px) show blinking down to about one and a half star widths.
    """
    step = max(1, round(star / 3))
    count = len(light) // step
    if count < 20 or noise <= 0:
        return float("nan"), float("nan")
    from astropy.timeseries import LombScargle

    mean, err = binned_light(light[: count * step], noise, count)
    ok = np.isfinite(mean)
    if ok.sum() < 20 or np.ptp(mean[ok]) == 0:
        return float("nan"), float("nan")
    x = (np.arange(count)[ok] + 0.5) * step
    level = mean[ok] - np.polyval(np.polyfit(x, mean[ok], 2), x)  # slow brightening or fading is not a period
    # At least three cycles along the trail; at most one cycle in four steps.
    lowest, highest = 3.0 / len(light), 0.25 / step
    if highest <= lowest:
        return float("nan"), float("nan")
    # The errors are those of the scatter itself, so that irregular structure is not mistaken for a period.
    search = LombScargle(x, level, np.full(x.size, max(float(np.std(level)), noise / math.sqrt(step))))
    frequency = np.linspace(lowest, highest, int(min(5000, 5 * len(light) * (highest - lowest))) + 2)
    power = search.power(frequency)
    best = int(np.argmax(power))
    fap = float(search.false_alarm_probability(power[best], maximum_frequency=highest))
    # Blurring links neighbouring steps, so there are fewer independent values than steps. The chance falls
    # exponentially with their number, hence the smaller exponent.
    return 1.0 / float(frequency[best]), fap ** min(1.0, step / star)


def _end_state(strip: np.ndarray, core: int, index: int, step: int, margin: int) -> str:
    """What lies beyond one end: the frame border, something hiding the line, or empty sky.

    ``strip`` covers the full line from border to border, so running out of rows means reaching the border.
    """
    n, half = strip.shape[0], strip.shape[1] // 2
    left = (n - 1 - index) if step > 0 else index
    if left <= margin:
        return "edge"
    beyond = strip[index + 1 : index + 1 + margin] if step > 0 else strip[max(0, index - margin) : index]
    seen = np.isfinite(beyond[:, half - core : half + core + 1]).all(axis=1).mean()
    return "inside" if seen >= 0.5 else "hidden"


def trace(
    data: np.ndarray, start: Segment, noise: float, position_error: float, star_fwhm: float, hidden: Hidden
) -> Trace | None:
    """Follow a line found by the search to both of its ends and measure it. None if it does not hold up.

    ``data`` is background-subtracted with pixel noise ``noise``. The segment may double in length at each pass:
    a small angle error of the first estimate would lead a longer extrapolation off the trail.
    """
    height, width = data.shape
    seg, reach = start, position_error
    star = max(1.0, star_fwhm)
    core = max(1, round(star))
    for _ in range(9):
        seg = _align(data, seg, noise, reach, star, hidden)
        inside = clip(seg, width, height)
        if inside is None or inside.length < 8:
            return None
        seg = inside
        wide = clip(lengthen(seg, seg.length), width, height)
        if wide is None:
            return None
        gap = max(2, core)
        light, sigma = _light(straighten(data, wide, 3 * core + gap + 1, hidden), core)
        if not np.isfinite(sigma) or sigma <= 0:
            return None
        begin = float(wide.coordinates(seg.x1, seg.y1)[0])
        a, b = max(0, round(begin)), min(len(light), round(begin + seg.length) + 1)
        limited = np.clip(light, -6 * sigma, 6 * sigma)
        here = limited[a:b][np.isfinite(limited[a:b])]
        if here.size < 8 or here.mean() <= 0:
            return None
        first, last = best_run(limited, float(here.mean()) / 2)
        if last - first < 8:
            return None
        new = Segment(*wide.at(first), *wide.at(last))
        settled = abs(new.length - seg.length) <= max(2.0, 0.01 * seg.length)
        seg, reach = new, 3.0
        if settled:
            break

    # The width decides how much light to collect, so it is measured before the final pass.
    look = max(12, 6 * core)
    around = straighten(data, seg, look, hidden)
    for row in around.T:  # one view per distance from the line: hot pixels would distort the mean profile
        drop_spikes(row, noise)
    fwhm, fwhm_err, peak, centre = _profile_fit(_nan(np.nanmean, around, axis=0), star)
    if np.isfinite(fwhm):
        core = int(np.clip(round(1.2 * fwhm + abs(centre)), 1, 40))
    full = chord(seg, width, height)
    if full is None:
        return None
    strip = straighten(data, full, 3 * core + max(2, core) + 1, hidden)
    light, sigma = _light(strip, core)
    if not np.isfinite(sigma) or sigma <= 0:
        return None
    begin = float(full.coordinates(seg.x1, seg.y1)[0])
    a, b = max(0, round(begin)), min(len(light), round(begin + seg.length) + 1)
    part = light[a:b]
    seen = np.isfinite(part)
    if seen.sum() < 8:
        return None
    mean = float(part[seen].mean())
    if mean <= 0:
        return None
    # The position of a step of height A in noise s is uncertain by a few (s / A)^2 samples, plus the blur.
    end_err = 0.5 * star + 2 * (sigma / mean) ** 2
    margin = int(min(0.1 * len(light), max(3 * star, end_err))) + 1
    states = (
        _end_state(strip, core, a, -1, margin),
        _end_state(strip, core, b - 1, 1, margin),
    )
    sixths, sixth_err = binned_light(part, sigma, 6)
    middle, _ = binned_light(part[len(part) // 4 : len(part) - len(part) // 4], sigma, 1)
    ends = (float(sixths[0] / middle[0]), float(sixths[5] / middle[0])) if middle[0] > 0 else (math.nan,) * 2
    ends_err = (float(sixth_err[0] / middle[0]), float(sixth_err[5] / middle[0])) if middle[0] > 0 else (math.nan,) * 2
    # Pieces of the length needed for 5 sigma each, but no more than 60.
    pieces = int(min(60, len(part) // max(2, core), len(part) * (mean / (5 * sigma)) ** 2))
    modulation = visible = math.nan
    if pieces >= 5:
        level, err = binned_light(part, sigma, pieces)
        modulation = intrinsic_scatter(level, err)
        ok = np.isfinite(level)
        if ok.any():
            visible = float(np.mean(level[ok] > 2.5 * err[ok]))
    period, fap = _period(part, sigma, star)
    shown, _ = binned_light(part, sigma, min(80, len(part) // 2))
    return Trace(
        segment=seg,
        fwhm=fwhm,
        fwhm_err=fwhm_err,
        peak=peak,
        per_length=mean,
        per_length_err=sigma / math.sqrt(int(seen.sum())),
        flux=float(part[seen].sum()),
        flux_err=sigma * math.sqrt(int(seen.sum())),
        end_states=states,
        end_err=end_err,
        taper=ends,
        taper_err=ends_err,
        modulation=modulation,
        visible=visible,
        period_px=period,
        period_fap=fap,
        profile=[float(v) if np.isfinite(v) else None for v in shown],
    )


def surroundings(data: np.ndarray, seg: Segment, core: int, hidden: Hidden, noise: float) -> tuple[float, float]:
    """(contrast, structure) of a line among its parallels. NaN where too little is visible.

    The light of the line above its two sides is compared with the same number for parallel tracks beside it. On empty
    sky those differ by pixel noise only and ``structure`` is about 1; filaments of a nebula or the arms of a galaxy
    make it much larger. ``contrast`` is the line's own light in units of what the parallels show. Medians are used, so
    a second trail running alongside does no harm.
    """
    wide, tracks = 2 * core + 1, 9
    half = tracks * wide + core
    strip = straighten(data, seg, half, hidden)
    count = np.isfinite(strip).sum(axis=0)
    mean = np.where(count >= 0.3 * strip.shape[0], _nan(np.nanmean, strip, axis=0), np.nan)
    track = mean.reshape(2 * tracks + 1, wide).mean(axis=1) * wide
    ridge = track[1:-1] - (track[:-2] + track[2:]) / 2
    middle = len(ridge) // 2
    beside = np.delete(ridge, [middle - 1, middle, middle + 1])
    beside = np.abs(beside[np.isfinite(beside)])
    if not np.isfinite(ridge[middle]) or beside.size < 5:
        return math.nan, math.nan
    expected = noise * math.sqrt(1.5 * wide / float(np.median(count)))
    scatter = MAD_TO_SIGMA * float(np.median(beside))
    return float(ridge[middle]) / max(scatter, expected), scatter / expected


def light_along(data: np.ndarray, seg: Segment, core: int, hidden: Hidden) -> tuple[float, float, float] | None:
    """(mean light per pixel of length, its error, share of the length measured) at a given place, without searching.

    Used to ask whether something is present at the same place in another frame. None if hardly any of it is visible.
    """
    inside = clip(seg, data.shape[1], data.shape[0])
    if inside is None or inside.length < 8:
        return None
    light, sigma = _light(straighten(data, inside, 3 * core + max(2, core) + 1, hidden), core)
    seen = np.isfinite(light)
    if seen.sum() < 8 or not np.isfinite(sigma) or sigma <= 0:
        return None
    return float(light[seen].mean()), sigma / math.sqrt(int(seen.sum())), float(seen.sum() / max(1.0, seg.length))
