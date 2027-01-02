"""Arithmetic of transit-like dips: coverage, box scan, red noise, significance, trapezoid fit and vetting.

A dip is described by a box (constant depth) while searching and by a trapezoid while measuring. The star's
normal brightness around it is always fitted at the same time as a straight line in time. Nothing else is
removed: no airmass term, no smoothing, because both can create or erase dips.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats

from ..core.models import Quality
from .differential import MAD_TO_SIGMA, nanmedian
from .explanations import MIN_OTHERS, QUANTITY, Cause, Concerns, border_text

MIN_IN = 5  # exposures inside a dip: fewer can be a cloud wisp, a satellite or one bad cosmic ray
MIN_OUT = 6  # exposures outside it that define the straight line
LONGEST_SHARE = 0.75  # longest box as a share of the longest unbroken stretch: the rest shows the normal brightness
LONG_SHARE = 0.6  # a dip longer than this share of it leaves little normal brightness to compare with
MIN_SIDE = 4  # exposures on each side before the start or end of a dip counts as observed
DURATION_RATIO = 1.3  # neighbouring box lengths differ by 30 %: a box off by half of that loses under 4 % of the SNR
EPOCH_STEPS = 10  # box start times move by a tenth of the length
MIN_DURATION_H = 0.33  # shorter than nearly all known transits of ordinary stars
MIN_WINDOW_H = 1.0  # baseline used on each side: one box length, but at least this
ONE_SHARE = 0.8  # less of the depth than this left without the deepest exposure: that one exposure makes the dip
FLICKER = 2.0  # scatter inside the dip compared with outside. A planet does not make a star flicker, passing cloud does
AS_DEEP = 0.5  # a dip of another star counts against this one from this share of its depth on: what darkens all stars darkens them alike
SHIFTS = (0.0, 1.5, 3.0, 5.0, 8.0, 12.0, 18.0, 30.0)  # px a star moved between two exposures: steps in which their difference is compared
SHIFT_MINUTES = 40.0  # only exposures this near in time, so that slow changes of the sky hardly count
SHIFT_PAIRS = 50  # pairs of exposures a step needs
SHIFT_STARS = 100  # the best measured ones
UNEVEN_LEFT = 0.6  # less of the depth than this left: the places on the sensor explain much of the dip
UNEVEN_SNR = 5.0  # and what is left is not clear any more
FLICKER_POINTS = 8  # exposures inside and outside needed before the two scatters can be compared
MAX_GAP_CADENCES = 5.0  # a pause longer than this many typical spacings is a gap in coverage
MIN_BINS = 5  # time bins needed before their scatter means anything
SHALLOWEST_INGRESS = 0.02  # ingress as a share of the total duration: practically a box
VSHAPE_INGRESS = 0.5  # no flat bottom at all
GRID_STEPS, GRID_SHAPES = 31, 6  # mid-times and durations, and ingress shares, tried for the errors of a fit
MAX_END_WEIGHT = 0.05  # more than this at the ends of the grid: the value is not limited by the data


# ---- coverage -----------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Coverage:
    cadence_d: float  # typical spacing of consecutive exposures
    hours: float  # observed, gaps left out
    gaps: list[tuple[float, float]]  # (start, end) of pauses, same time system as the input
    longest_h: float  # longest stretch without a gap


def cadence(times: np.ndarray) -> float:
    """Median positive spacing of sorted times; NaN with fewer than two different times."""
    d = np.diff(np.asarray(times, dtype=float))
    d = d[d > 0]
    return float(np.median(d)) if d.size else float("nan")


def coverage(times: np.ndarray) -> Coverage:
    """How long was really observed. `times` sorted, one per usable exposure."""
    t = np.asarray(times, dtype=float)
    step = cadence(t)
    if not np.isfinite(step):
        return Coverage(float("nan"), 0.0, [], 0.0)
    d = np.diff(t)
    pause = d > MAX_GAP_CADENCES * step
    gaps = [(float(t[i]), float(t[i + 1])) for i in np.flatnonzero(pause)]
    parts = np.split(t, np.flatnonzero(pause) + 1)
    # Each exposure stands for one cadence, so a stretch of n exposures lasts its span plus one cadence.
    lengths = [float(p[-1] - p[0]) + step for p in parts]
    return Coverage(step, 24 * sum(lengths), gaps, 24 * max(lengths))


def period_lower_limit(times: np.ndarray, mid: float, duration: float) -> float:
    """Shortest period that one dip allows: a shorter one would have shown another dip without a gap to hide in.

    Follows the unbroken coverage (no pause longer than half the dip) from the dip in both directions. Another
    mid-time inside that coverage would have been seen.
    """
    t = np.sort(np.asarray(times, dtype=float))
    if t.size == 0:
        return 0.0
    k = int(np.argmin(np.abs(t - mid)))
    allowed = max(duration / 2, 0.0)
    hi = k
    while hi + 1 < t.size and t[hi + 1] - t[hi] <= allowed:
        hi += 1
    lo = k
    while lo > 0 and t[lo] - t[lo - 1] <= allowed:
        lo -= 1
    return float(max(t[hi] - mid, mid - t[lo], 0.0))


def duration_grid(cadence_d: float, longest_d: float, max_duration_d: float) -> np.ndarray:
    """Box lengths in days that this sampling can test, or an empty array.

    Shortest: MIN_IN exposures. Longest: LONGEST_SHARE of the longest unbroken stretch, so that some baseline remains.
    """
    if not (np.isfinite(cadence_d) and cadence_d > 0):
        return np.zeros(0)
    low = max(MIN_DURATION_H / 24, MIN_IN * cadence_d)
    high = min(max_duration_d, LONGEST_SHARE * longest_d)
    if high < low:
        return np.zeros(0)
    n = int(math.floor(math.log(high / low) / math.log(DURATION_RATIO) + 1e-9)) + 1
    return low * DURATION_RATIO ** np.arange(n)


# ---- significance ---------------------------------------------------------------------------------------------
def independent_epochs(spans: list[float], duration: float) -> float:
    """Separate places where a box of this length can sit in stretches of the given lengths (same unit)."""
    return float(sum(max(1.0, s / duration) for s in spans if s > 0))


def trial_count(n_stars: int, spans: list[float], durations: np.ndarray) -> float:
    """Stars x independent start times, summed over all box lengths. Neighbouring lengths overlap, so this is
    on the safe (high) side."""
    return n_stars * sum(independent_epochs(spans, float(d)) for d in durations)


def snr_threshold(false_alarm: float, trials: float, floor: float) -> float:
    """SNR that Gaussian noise exceeds `false_alarm` times on average in `trials` tries, never below `floor`."""
    return max(floor, float(stats.norm.isf(min(0.5, false_alarm / max(1.0, trials)))))


def binned_beta(residual: np.ndarray, weight: np.ndarray, bins: np.ndarray) -> float:
    """Real scatter of bin averages over what independent noise would give (Pont et al. 2006; Winn et al. 2008).

    sqrt(mean over bins of mean^2 / variance) x sqrt(M / (M - 1)), variance = 1 / sum(weights). Bins with less than
    half the typical number of points are left out. NaN with fewer than MIN_BINS bins. Not limited to 1 here.
    """
    use = weight > 0
    if not use.any():
        return float("nan")
    b, w, r = bins[use], weight[use], residual[use]
    count = np.bincount(b)
    sw = np.bincount(b, w)
    swr = np.bincount(b, w * r)
    filled = count[count > 0]
    ok = count >= max(1.0, 0.5 * float(np.median(filled)))
    m = int(ok.sum())
    if m < MIN_BINS:
        return float("nan")
    return float(np.sqrt((swr[ok] ** 2 / sw[ok]).mean() * m / (m - 1)))


def bin_ids(times: np.ndarray, labels: np.ndarray, width: float) -> np.ndarray:
    """Number the time bins of one width, starting afresh in every uninterrupted stretch."""
    out = np.zeros(times.size, dtype=np.int64)
    start = 0
    for k in np.unique(labels):
        sel = labels == k
        t = times[sel]
        _, local = np.unique(np.floor((t - t[0]) / width).astype(np.int64), return_inverse=True)
        out[sel] = start + local
        start += int(local.max()) + 1
    return out


# ---- box scan ---------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class BoxFit:
    """Box plus straight line at given places. All arrays have the same shape; NaN where not testable."""

    depth: np.ndarray  # positive = fainter, in units of the star's normal brightness
    sigma: np.ndarray  # 1 sigma for independent noise
    n_in: np.ndarray


class Prefix:
    """Running sums over one uninterrupted stretch, so any box anywhere costs a few subtractions."""

    def __init__(self, t: np.ndarray, y: np.ndarray, w: np.ndarray):
        self.t = t  # [n] sorted
        self.t0 = float(t.mean())
        x = t - self.t0
        z = np.where(w > 0, y - 1.0, 0.0)  # unusable points have weight 0 and may be NaN

        def total(a: np.ndarray) -> np.ndarray:
            out = np.zeros((a.shape[0], a.shape[1] + 1))
            np.cumsum(a, axis=1, out=out[:, 1:])
            return out

        self.n = total((w > 0).astype(float))
        self.w, self.wx, self.wxx = total(w), total(w * x), total(w * x * x)
        self.wy, self.wxy = total(w * z), total(w * x * z)

    def fit(self, start: np.ndarray, end: np.ndarray, pad: float) -> BoxFit:
        """[stars, places]. Least squares for level + slope + box, reduced to one unknown at a time."""
        t = self.t
        j0, j1 = np.searchsorted(t, start, "left"), np.searchsorted(t, end, "right")
        i0, i1 = np.searchsorted(t, start - pad, "left"), np.searchsorted(t, end + pad, "right")

        def window(a: np.ndarray) -> np.ndarray:
            return a[:, i1] - a[:, i0]

        def inside(a: np.ndarray) -> np.ndarray:
            return a[:, j1] - a[:, j0]

        n_in = inside(self.n)
        n_out = window(self.n) - n_in
        with np.errstate(divide="ignore", invalid="ignore"):
            w = window(self.w)
            xm, ym = window(self.wx) / w, window(self.wy) / w
            cxx = window(self.wxx) - w * xm**2
            cxy = window(self.wxy) - w * xm * ym
            wb = inside(self.w)
            cbb = wb - wb**2 / w
            cxb = inside(self.wx) - wb * xm
            cby = inside(self.wy) - wb * ym
            rest = cbb - cxb**2 / cxx  # information about the depth left after fitting the line
            depth = -(cby - cxb * cxy / cxx) / rest
            sigma = 1.0 / np.sqrt(rest)
        ok = (n_in >= MIN_IN) & (n_out >= MIN_OUT) & (cxx > 0) & (rest > 1e-6 * wb) & np.isfinite(depth)
        return BoxFit(np.where(ok, depth, np.nan), np.where(ok, sigma, np.nan), n_in)


def pad_for(duration: float) -> float:
    """Baseline used on each side of a box, in days."""
    return max(duration, MIN_WINDOW_H / 24)


def box_at(
    t: np.ndarray, y: np.ndarray, w: np.ndarray, labels: np.ndarray, mid: float, duration: float
) -> BoxFit:
    """The box at one place for many stars: y, w [M,N], results [M]."""
    k = int(np.argmin(np.abs(t - mid)))
    sel = labels == labels[k]
    f = Prefix(t[sel], y[:, sel], w[:, sel]).fit(
        np.array([mid - duration / 2]), np.array([mid + duration / 2]), pad_for(duration)
    )
    return BoxFit(f.depth[:, 0], f.sigma[:, 0], f.n_in[:, 0])


@dataclass(slots=True)
class Peaks:
    """The strongest box of each length for each star, [M,D]; NaN / 0 where nothing could be tested."""

    snr: np.ndarray  # for independent noise, always positive
    mid: np.ndarray
    depth: np.ndarray  # signed: dips positive, brightenings negative
    sigma: np.ndarray


@dataclass(slots=True)
class Scan:
    durations: np.ndarray
    dips: Peaks
    bumps: Peaks
    typical_sigma: np.ndarray  # [M,D] median depth error over all start times


def scan(
    t: np.ndarray, y: np.ndarray, w: np.ndarray, labels: np.ndarray, durations: np.ndarray,
    progress: Callable[[float], None] = lambda f: None, chunk: int = 400_000,
) -> Scan:  # fmt: skip
    """Try every box length at every start time in every stretch, for all stars together.

    t [N] sorted; y, w [M,N] with w = 1 / error^2 and 0 for points that may not be used. Brightenings are
    searched in exactly the same way: they show how often the noise alone produces such shapes.
    """
    m, nd = y.shape[0], durations.size

    def empty() -> Peaks:
        return Peaks(np.zeros((m, nd)), *(np.full((m, nd), np.nan) for _ in range(3)))

    out = Scan(durations, empty(), empty(), np.full((m, nd), np.nan))
    names = np.unique(labels)
    stretches = [np.flatnonzero(labels == k) for k in names]
    stretches = [s for s in stretches if s.size >= MIN_IN + MIN_OUT]
    step = cadence(t)
    n_places = [
        sum(int((t[s[-1]] - t[s[0]]) / max(step, d / EPOCH_STEPS)) + 1 for s in stretches) for d in durations
    ]
    rows = max(1, chunk // max(1, *n_places)) if n_places else m
    for a in range(0, m, rows):
        part = slice(a, min(m, a + rows))
        rowsel = np.arange(part.stop - part.start)
        sums = [Prefix(t[s], y[part][:, s], w[part][:, s]) for s in stretches]
        for d, length in enumerate(durations):
            progress((a + rowsel.size * d / nd) / m)
            sigmas = []
            for s, prefix in zip(stretches, sums, strict=True):
                first, last = t[s[0]], t[s[-1]]
                mids = np.arange(first, last + 1e-9, max(step, length / EPOCH_STEPS))
                f = prefix.fit(mids - length / 2, mids + length / 2, pad_for(length))
                sigmas.append(f.sigma)
                with np.errstate(invalid="ignore"):
                    snr = np.where(np.isfinite(f.depth), f.depth / f.sigma, 0.0)
                for sign, peaks in ((1.0, out.dips), (-1.0, out.bumps)):
                    best = np.argmax(sign * snr, axis=1)
                    value = sign * snr[rowsel, best]
                    better = value > peaks.snr[part, d]
                    peaks.snr[part, d] = np.where(better, value, peaks.snr[part, d])
                    peaks.mid[part, d] = np.where(better, mids[best], peaks.mid[part, d])
                    peaks.depth[part, d] = np.where(better, f.depth[rowsel, best], peaks.depth[part, d])
                    peaks.sigma[part, d] = np.where(better, f.sigma[rowsel, best], peaks.sigma[part, d])
            if sigmas:
                every = np.concatenate(sigmas, axis=1)
                has = np.isfinite(every).any(axis=1)
                if has.any():
                    out.typical_sigma[a + np.flatnonzero(has), d] = np.nanmedian(every[has], axis=1)
    return out


def detrend(t: np.ndarray, y: np.ndarray, w: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """[M,N] residuals about one weighted straight line per stretch; 0 where the weight is 0."""
    out = np.zeros_like(y, dtype=float)
    for k in np.unique(labels):
        s = labels == k
        ws, x = w[:, s], t[s] - t[s].mean()
        z = np.where(ws > 0, y[:, s], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            total = ws.sum(axis=1, keepdims=True)
            xm = (ws * x).sum(axis=1, keepdims=True) / total
            ym = (ws * z).sum(axis=1, keepdims=True) / total
            dx = x - xm
            sxx = (ws * dx**2).sum(axis=1, keepdims=True)
            slope = np.where(sxx > 0, (ws * dx * (z - ym)).sum(axis=1, keepdims=True) / sxx, 0.0)
            r = z - ym - slope * dx
        out[:, s] = np.where(ws > 0, r, 0.0)
    return out


def red_noise(
    t: np.ndarray, y: np.ndarray, w: np.ndarray, labels: np.ndarray, peaks: Peaks, durations: np.ndarray,
    progress: Callable[[float], None] = lambda f: None,
) -> np.ndarray:  # fmt: skip
    """[M,D] factor by which noise that is correlated in time enlarges the depth error, at least 1.

    The box itself is taken out first, then the residuals are averaged over every tested length up to this one
    (and not averaged at all); the largest ratio counts. Slow real variation of the star also raises it.
    """
    m, nd = y.shape[0], durations.size
    out = np.ones((m, nd))
    bins = [np.arange(t.size)] + [bin_ids(t, labels, float(d)) for d in durations]
    for s in range(m):
        if s % 20 == 0:
            progress(s / m)
        for d in range(nd):
            if not np.isfinite(peaks.mid[s, d]):
                continue
            box = np.abs(t - peaks.mid[s, d]) <= durations[d] / 2
            clean = y[s : s + 1] + peaks.depth[s, d] * box
            r = detrend(t, clean, w[s : s + 1], labels)[0]
            found = [binned_beta(r, w[s], b) for b in bins[: d + 2]]
            finite = [v for v in found if np.isfinite(v)]
            out[s, d] = max(1.0, *finite) if finite else 1.0
    return out


# ---- trapezoid ---------------------------------------------------------------------------------------------------
def trapezoid(t: np.ndarray, mid: float, duration: float, ingress: float, depth: float) -> np.ndarray:
    """Relative brightness lost at each time (positive). duration is T14, from first to last contact.

    ingress is the share of the duration spent fading (and again brightening): near 0 = box, 0.5 = V shape.
    """
    distance = np.abs(np.asarray(t, dtype=float) - mid)
    return depth * np.clip((duration / 2 - distance) / (ingress * duration), 0.0, 1.0)


@dataclass(slots=True)
class TrapezoidFit:
    mid: float
    duration: float
    ingress: float
    depth: float
    level: float  # brightness outside the dip at `mid`
    slope: float  # per day
    mid_err: float | None  # errors include the red-noise factor; None if the data do not constrain the value
    duration_err: float | None
    ingress_err: float | None
    depth_err: float | None
    chi2_red: float
    n: int

    def model(self, t: np.ndarray) -> np.ndarray:
        """Relative brightness, including the fitted line."""
        t = np.asarray(t, dtype=float)
        line = self.level + self.slope * (t - self.mid)
        return line - trapezoid(t, self.mid, self.duration, self.ingress, self.depth)


def fit_trapezoid(
    t: np.ndarray, y: np.ndarray, err: np.ndarray, mid: float, duration: float, depth: float, beta: float,
    slope: bool = True,
) -> TrapezoidFit | None:  # fmt: skip
    """Weighted least squares from the box found by the search. Usable points of one window only.

    Errors of the times and the depth come from the likelihood on a grid, that of the ingress from the covariance
    matrix. All are enlarged by the red-noise factor and by the square root of the reduced chi-square when that
    exceeds 1. None if the fit fails or there are too few points.
    """
    n_par = 6 if slope else 5
    if t.size < n_par + 3:
        return None
    x = t - mid
    bound = max(duration, 1e-6)

    def unpack(p: np.ndarray) -> tuple[float, float, float, float, float, float]:
        return p[0] * bound, p[1] * bound, p[2], p[3], p[4], (p[5] / bound if slope else 0.0)

    def residual(p: np.ndarray) -> np.ndarray:
        m, d, q, h, level, b = unpack(p)
        return (level + b * (x - m) - trapezoid(x, m, d, q, h) - y) / err

    start = [0.0, 1.0, 0.2, max(depth, 1e-6), 1.0] + ([0.0] if slope else [])
    low = [-0.75, 0.4, SHALLOWEST_INGRESS, 0.0, 0.0] + ([-np.inf] if slope else [])
    high = [0.75, 2.5, VSHAPE_INGRESS, np.inf, np.inf] + ([np.inf] if slope else [])
    best = None
    for shape in (0.05, 0.2, 0.45):  # the shape can trap the fit in a local minimum
        start[2] = shape
        try:
            r = optimize.least_squares(residual, start, bounds=(low, high), x_scale="jac", max_nfev=400)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(r.cost) and (best is None or r.cost < best.cost):
            best = r
    if best is None:
        return None
    m, d, q, h, level, b = unpack(best.x)
    chi2_red = float(2 * best.cost / (t.size - n_par))
    ingress_err: float | None = None
    grow = max(1.0, beta) * math.sqrt(max(1.0, chi2_red))
    free = np.flatnonzero(best.active_mask == 0)  # a value stuck at its limit has no meaningful error and is held fixed
    jac = best.jac[:, free]
    if 2 in free and np.isfinite(jac).all() and np.linalg.matrix_rank(jac) == jac.shape[1]:
        v = float(np.diag(np.linalg.inv(jac.T @ jac))[free == 2][0])  # negative by rounding when nearly undetermined
        ingress_err = math.sqrt(v) * grow if math.isfinite(v) and v > 0 else None
    mid_err, duration_err, depth_err = likelihood_errors(t, y, err, mid, duration, (mid + m, d, h), grow)
    return TrapezoidFit(
        mid + m, d, q, h, level, b, mid_err, duration_err, ingress_err, depth_err, chi2_red, int(t.size)
    )  # fmt: skip


def spread(values: np.ndarray, weight: np.ndarray, centre: float) -> float | None:
    """Weighted rms distance from `centre` of evenly spaced values; None if the weight runs into either end."""
    total = float(weight.sum())
    if not total > 0 or weight[0] + weight[-1] > MAX_END_WEIGHT * total:
        return None
    return math.sqrt(float((weight * (values - centre) ** 2).sum()) / total)


def likelihood_errors(
    t: np.ndarray, y: np.ndarray, err: np.ndarray, box_mid: float, box_duration: float, best: tuple[float, float, float],
    grow: float,
) -> tuple[float | None, float | None, float | None]:  # fmt: skip
    """1-sigma errors of (mid-time, duration, depth) around `best`, from the likelihood on a grid.

    The covariance matrix of the fit is of no use here. With only a few exposures while the star fades, the model
    hardly changes as an edge moves between two exposures, the matrix is nearly singular and gives errors of nothing or
    of years. So mid-time, duration and shape are varied over the range allowed in the fit, the best depth and line are
    solved for each, and every combination is weighted by exp(-chi^2 / 2 / grow^2). An edge that can lie anywhere
    between two exposures then counts as exactly that. None where the data do not limit a value within the range.
    """
    w = 1.0 / err
    line = np.column_stack([np.ones(t.size), t - box_mid]) * w[:, None]
    q, _ = np.linalg.qr(line)
    z = y * w
    z = z - q @ (q.T @ z)
    shapes = np.linspace(SHALLOWEST_INGRESS, VSHAPE_INGRESS, GRID_SHAPES)
    mids = np.linspace(box_mid - 0.75 * box_duration, box_mid + 0.75 * box_duration, GRID_STEPS)
    lengths = np.linspace(0.4 * box_duration, 2.5 * box_duration, GRID_STEPS)
    out: tuple[float | None, float | None, float | None] = (None, None, None)
    for _ in range(3):  # each round looks closer at the part that matters
        gain = np.zeros((GRID_SHAPES, GRID_STEPS, GRID_STEPS))  # how much chi^2 falls
        depth, info = np.zeros_like(gain), np.zeros_like(gain)
        for i, shape in enumerate(shapes):
            distance = np.abs(t[None, None, :] - mids[:, None, None])
            dip = np.clip((lengths[None, :, None] / 2 - distance) / (shape * lengths[None, :, None]), 0.0, 1.0) * w
            dip = dip - (dip @ q) @ q.T  # what the straight line cannot imitate
            power, match = (dip**2).sum(axis=2), -(dip @ z)
            ok = (power > 1e-6 * float((w**2).sum()) / t.size) & (match > 0)  # a dip, seen in at least part of an exposure
            depth[i] = np.where(ok, match / np.where(ok, power, 1.0), 0.0)
            gain[i], info[i] = depth[i] * match * ok, power
        if not gain.max() >= grow**2:  # no dip fits better than a straight line by even 1 sigma
            return None, None, None
        weight = np.where(gain > 0, np.exp((gain - gain.max()) / (2 * grow**2)), 0.0)
        by_mid, by_length = weight.sum(axis=(0, 2)), weight.sum(axis=(0, 1))
        mid_err, length_err = spread(mids, by_mid, best[0]), spread(lengths, by_length, best[1])
        depth_err = None
        if mid_err is not None and length_err is not None:
            own = np.where(weight > 0, grow**2 / np.where(info > 0, info, 1.0), 0.0)
            depth_err = math.sqrt(float((weight * (own + (depth - best[2]) ** 2)).sum() / weight.sum()))
        out = mid_err, length_err, depth_err
        mids, lengths = _closer(mids, by_mid), _closer(lengths, by_length)
    return out


def _closer(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """A finer grid over the part that carries weight, with one old step to spare inside the old range."""
    used = np.flatnonzero(weight > 1e-4 * weight.max())
    low, high = max(0, int(used[0]) - 1), min(values.size - 1, int(used[-1]) + 1)
    return np.linspace(values[low], values[high], values.size)


def radius_ratio(depth: float, depth_err: float | None) -> tuple[float, float | None]:
    """sqrt(depth) and its error: planet over star radius if the dip is a central transit without limb darkening."""
    if not depth > 0:
        return float("nan"), None
    r = math.sqrt(depth)
    return r, None if depth_err is None else depth_err / (2 * r)


def depth_with_term(
    t: np.ndarray, y: np.ndarray, err: np.ndarray, mid: float, duration: float, term: np.ndarray
) -> float | None:
    """Box depth when a nuisance quantity is fitted along with the straight line. None if it cannot be fitted.

    If the depth disappears, that quantity explains the dip as well as a transit does.
    """
    ok = np.isfinite(term)
    if ok.sum() < MIN_IN + MIN_OUT or np.ptp(term[ok]) == 0:
        return None
    x, z = t[ok] - mid, term[ok]
    box = np.abs(x) <= duration / 2
    if box.sum() < 3 or (~box).sum() < 3:
        return None
    z = (z - z.mean()) / z.std()
    a = np.column_stack([np.ones(x.size), x / duration, z, -box.astype(float)]) / err[ok, None]
    coef, _, rank, _ = np.linalg.lstsq(a, y[ok] / err[ok], rcond=None)
    return float(coef[3]) if rank == 4 else None


@dataclass(frozen=True, slots=True)
class Uneven:
    """How much the brightness of stars depends on where they fall on the sensor, as a share of their light."""

    size: float  # typical difference between far places, one sigma
    reach: float  # px after which two places have little in common
    same_place: float  # scatter between exposures at the same place


def unevenness(t_min: np.ndarray, dx: np.ndarray, dy: np.ndarray, y: np.ndarray) -> Uneven | None:
    """From ``y[star, exposure]`` (1 = normal, NaN = unusable), times in minutes and the shift of the field in px.

    Some places give a little less light than others. Stars that drift over them fade for a while, each at its own
    time, so comparison stars cannot correct it. Pairs of exposures near in time are compared: if they differ more the further the field
    moved between them, the place matters. None if the field stayed in place, or if there is no such difference.
    """
    a, b = np.nonzero(np.triu(np.ones((t_min.size, t_min.size), bool), 1) & (np.abs(t_min[:, None] - t_min) < SHIFT_MINUTES))
    shift = np.hypot(dx[a] - dx[b], dy[a] - dy[b])
    far, var = [], []
    for low, high in zip(SHIFTS, SHIFTS[1:], strict=False):
        m = (shift >= low) & (shift < high)
        if m.sum() >= SHIFT_PAIRS:
            each = nanmedian(np.abs(y[:, a[m]] - y[:, b[m]]), axis=1) * MAD_TO_SIGMA
            far.append(float(shift[m].mean()))
            var.append(float(nanmedian(each**2)) / 2)
    if len(far) < 3 or not np.isfinite(var).all():
        return None
    r, v = np.array(far), np.array(var)
    best: tuple[float, Uneven] | None = None
    for reach in (3.0, 5.0, 8.0, 12.0, 18.0, 30.0):
        (same, size), miss = optimize.nnls(np.column_stack([np.ones(r.size), 1 - np.exp(-r / reach)]), v)
        if best is None or miss < best[0]:
            best = miss, Uneven(math.sqrt(size), reach, math.sqrt(same))
    return best[1] if best is not None and best[1].size > 0 else None


def depth_on_uneven_sensor(
    t: np.ndarray, y: np.ndarray, err: np.ndarray, mid: float, duration: float, dx: np.ndarray, dy: np.ndarray, uneven: Uneven
) -> tuple[float, float] | None:
    """Box depth and its error when exposures at near places may share an unknown error of the size in ``uneven``.

    A dip whose exposures lie at many places, or at the places of the normal brightness, keeps its depth. One that fills a single dark place does not.
    """
    ok = np.isfinite(dx) & np.isfinite(dy)
    x, y, err, dx, dy = t[ok] - mid, y[ok], err[ok], dx[ok], dy[ok]
    box = np.abs(x) <= duration / 2
    if box.sum() < 3 or (~box).sum() < 3:
        return None
    a = np.column_stack([np.ones(x.size), x / duration, -box.astype(float)])
    rest = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
    jump = MAD_TO_SIGMA * float(np.median(np.abs(np.diff(rest)))) / math.sqrt(2)  # from one exposure to the next: the real noise of this star
    apart = np.hypot(dx[:, None] - dx, dy[:, None] - dy)
    cov = np.diag(np.maximum(err, jump) ** 2) + uneven.size**2 * np.exp(-apart / uneven.reach)
    try:
        solved = np.linalg.solve(cov, np.column_stack([a, y]))
        inverse = np.linalg.inv(a.T @ solved[:, :3])
    except np.linalg.LinAlgError:
        return None
    return float((inverse @ (a.T @ solved[:, 3]))[2]), math.sqrt(inverse[2, 2])


def without_deepest(t: np.ndarray, y: np.ndarray, err: np.ndarray, mid: float, duration: float) -> float | None:
    """Share of the box depth that is left when the exposure that adds most to it is taken out. None if not testable."""
    x = t - mid
    box = np.abs(x) <= duration / 2
    if box.sum() < 3 or (~box).sum() < 3:
        return None
    a = np.column_stack([np.ones(x.size), x / duration, -box.astype(float)]) / err[:, None]

    def depth(keep: np.ndarray) -> float:
        return float(np.linalg.lstsq(a[keep], (y / err)[keep], rcond=None)[0][2])

    every = np.ones(x.size, bool)
    whole = depth(every)
    if not whole > 0:
        return None
    left = []
    for i in np.flatnonzero(box):
        keep = every.copy()
        keep[i] = False
        left.append(depth(keep))
    return min(left) / whole


def flicker(t: np.ndarray, residual: np.ndarray, mid: float, duration: float) -> float | None:
    """Scatter about the fitted dip during it, divided by the scatter outside it. None with too few exposures."""
    box = np.abs(t - mid) <= duration / 2
    if min(box.sum(), (~box).sum()) < FLICKER_POINTS:
        return None
    inside, outside = (float(np.median(np.abs(r - np.median(r)))) for r in (residual[box], residual[~box]))
    return inside / outside if outside > 0 else None


def flicker_limit(n_in: int, n_out: int) -> float:
    """From which ratio of scatters on it is hardly chance: 2.5 sigma, and at least FLICKER.

    A median deviation of n normal values is uncertain by about 1.17 / sqrt(n) of itself.
    """
    if min(n_in, n_out) < 1:
        return math.inf
    return max(FLICKER, math.exp(2.5 * 1.17 * math.sqrt(1 / n_in + 1 / n_out)))


# ---- vetting -----------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Checks:
    """Everything the rating depends on, as plain numbers. None = could not be tested."""

    snr: float  # red-noise corrected
    threshold: float
    depth: float
    n_in: int
    n_before: int
    n_after: int
    events: int = 1  # separate dips observed that support the signal
    share_of_stretch: float = 0.0  # length of the dip as a share of the unbroken observations around it
    beta: float = 1.0
    ingress: float | None = None
    ingress_err: float | None = None
    others_dipping: int = 0  # other tested stars with a 3-sigma dip at the same time
    others_tested: int = 0
    others_able: int = 0  # of those, measured well enough to show a dip of AS_DEEP times this depth at 3 sigma
    others_as_deep: int = 0  # of those, the ones that do
    transparency_drop: float | None = None  # fall of the ensemble zero point during the dip
    half_depths: tuple[float, float] | None = None  # depth with either half of the comparison stars
    nuisance: dict[str, float] = field(default_factory=dict)  # name -> share of the depth left when it is fitted
    flip_near_edge: bool = False
    gap_at_edge: bool = False
    blended: bool = False
    saturated: bool = False
    near_saturation: bool = False
    near_border: bool = False
    border_px: float | None = None  # smallest distance to it, for the text only
    bumps_as_strong: int = 0  # tested stars that brighten at least as significantly as this star dips
    dips_as_strong: int = 1  # tested stars, this one included, that dip at least as significantly
    odd_even_sigma: float | None = None
    secondary_sigma: float | None = None
    crowded: bool = False
    without_deepest: float | None = None  # share of the depth left without the deepest exposure
    flicker: float | None = None  # scatter during the dip compared with outside it
    flicker_limit: float = FLICKER
    uneven: tuple[float, float] | None = None  # depth and its error when the sensor may be unevenly sensitive


@dataclass(slots=True)
class Verdict:
    quality: str
    severe: list[str]
    minor: list[str]
    alternatives: list[str]
    concerns: Concerns  # the same reasons, sorted by cause


def judge(c: Checks) -> Verdict:
    """The rating. One severe point makes it LOW. A dip seen only once is never better than MEDIUM."""
    found = Concerns()
    severe, minor = found.severe, found.minor
    other: list[str] = []
    if c.n_in < 2 * MIN_IN:
        found.add(Cause.COVERAGE, f"only {c.n_in} exposures lie inside the dip", severe=c.n_in < MIN_IN)
    if min(c.n_before, c.n_after) < MIN_SIDE:
        side = "before" if c.n_before <= c.n_after else "after"
        found.add(
            Cause.COVERAGE, f"the normal brightness {side} the dip was not observed, so it may be a slow trend", severe=True,
            why=f"only {min(c.n_before, c.n_after)} exposures show the normal brightness {side} the dip, so it may be a slow trend",
        )  # fmt: skip
        other.append("A slow drift of the star or of the measurement, cut off by the start or end of observing.")

    if c.share_of_stretch > LONG_SHARE:
        found.add(
            Cause.COVERAGE, "the dip fills most of the observations, so a slow change could look like it",
            why=f"the dip fills {c.share_of_stretch:.0%} of the unbroken observations, so a slow change could look like it",
        )  # fmt: skip

    once = c.events < 2  # a dip that comes back is not the work of one bad exposure or one cloud
    if c.without_deepest is not None and c.without_deepest < ONE_SHARE:
        found.add(
            Cause.COVERAGE, "a single exposure makes a large part of the dip", severe=once,
            why=f"without its deepest exposure only {max(c.without_deepest, 0.0):.0%} of the dip is left",
        )  # fmt: skip
        other.append("One bad exposure: a passing cloud, a trail or a tracking error.")
    if c.flicker is not None and c.flicker >= c.flicker_limit:
        found.add(
            Cause.CLOUD, "the brightness is much less steady during the dip than outside it", severe=once,
            why=f"the brightness jumps about {c.flicker:.1f} times as much during the dip as outside it, which a planet does not cause",
        )  # fmt: skip
        other.append("Cloud passing in front of the star, thicker in some exposures than in others.")

    # A 3-sigma dip happens by chance in 0.135 % of tests. 5 % of all stars together is a shared cause.
    # Faint stars dip by noise, and shallow dips of others cannot explain a deep one. So only the stars that could show a dip like
    # this one are asked, if there are enough of them.
    enough = c.others_able >= MIN_OTHERS
    dipping, tested = (c.others_as_deep, c.others_able) if enough else (c.others_dipping, c.others_tested)
    like = " about as deeply" if enough else ""
    chance = 0.00135 * tested
    if dipping >= 3 and dipping >= 0.05 * tested:
        found.add(Cause.CLOUD, f"{dipping} of {tested} other stars dip{like} at the same time", severe=True)
        other.append("Cloud, haze, dew or a tracking error affecting many stars at once.")
    elif dipping > 1 + chance + 3 * math.sqrt(chance):
        found.add(Cause.CLOUD, f"{dipping} of {tested} other stars dip{like} at the same time, more than chance")
        other.append("Thin cloud or haze crossing part of the field.")
    if c.transparency_drop is not None and c.transparency_drop >= 0.03:
        text = f"the sky became {c.transparency_drop:.0%} less transparent during the dip"
        found.add(Cause.CLOUD, text, severe=c.transparency_drop >= 0.10)
        other.append("Thin cloud that the comparison stars do not correct perfectly.")

    if c.half_depths is None:
        found.missing(Cause.COMPARISON, "there are too few comparison stars to repeat the measurement with separate halves")
    elif min(c.half_depths) < 0.5 * c.depth or abs(c.half_depths[0] - c.half_depths[1]) > 0.5 * c.depth:
        found.add(
            Cause.COMPARISON, "the depth depends on which comparison stars are used", severe=True,
            why=f"two separate halves of the comparison stars give depths of {c.half_depths[0]:.2%} and {c.half_depths[1]:.2%}",
        )  # fmt: skip
        other.append("A comparison star that brightened.")

    for name, left in c.nuisance.items():
        if left < 0.8:
            remains = f"only {max(left, 0.0):.0%} of the depth remains when {name} is fitted with the dip"
            text = f"{name} explains the dip about as well as a transit" if left < 0.5 else f"part of the dip can be explained by {name}"
            found.add(QUANTITY[name], text, severe=left < 0.5, why=remains)
            other.append(f"An effect of {name} that the comparison stars do not share.")

    if c.uneven is not None and c.uneven[0] < UNEVEN_LEFT * c.depth:
        found.add(
            Cause.TRACKING, "the star moved over the sensor, and uneven places there explain much of the dip", severe=once and c.uneven[0] < UNEVEN_SNR * c.uneven[1],
            why=f"stars change with their place on the sensor here; allowing for that leaves {max(c.uneven[0], 0.0):.2%} +/- {c.uneven[1]:.2%} of the {c.depth:.2%}",
        )  # fmt: skip
        other.append("The star drifting over a place where the sensor measures a little less light.")

    if c.flip_near_edge:
        found.add(Cause.FLIP, "a meridian flip or a break between runs coincides with the start or end of the dip", severe=True)
        other.append("A step caused by the star landing on different pixels.")
    elif c.gap_at_edge:
        found.add(Cause.COVERAGE, "the start or end of the dip falls into a gap between exposures")
    if c.saturated:
        found.add(Cause.SATURATION, "the star is saturated in some exposures", severe=True)
    elif c.near_saturation:
        found.add(Cause.SATURATION, "the star is close to saturation, where the sensor may not respond linearly")
    if c.saturated or c.near_saturation:
        other.append("Saturation or a non-linear response near full scale.")
    if c.blended:
        found.add(
            Cause.BLEND, "a neighbouring star contributes light: the dip may belong to it, and the true depth is larger"
        )
        other.append("A faint eclipsing binary blended with this star.")
    if c.near_border:
        found.add(Cause.BORDER, "the star comes close to the image border", why=border_text(c.border_px))
        other.append("Vignetting or a flat-field error near the image border.")

    if c.depth > 0.25:
        found.add(Cause.BINARY, f"a depth of {c.depth:.0%} is far beyond any known planet of a normal star", severe=True)
    elif c.depth > 0.05:
        found.add(
            Cause.BINARY, f"a depth of {c.depth:.1%} is more typical of an eclipsing binary or an artefact than of a planet"
        )
    elif c.depth > 0.03:
        found.mention(Cause.BINARY, f"a depth of {c.depth:.1%} is rare for planets of normal stars")
        other.append("A partial eclipse of a binary star: depths above about 3 % are rare for planets of normal stars.")
    if c.ingress is not None and c.ingress - (c.ingress_err or 0.0) > 0.35:
        found.add(
            Cause.BINARY, "the dip is V-shaped without a flat bottom",
            why=f"the dip is V-shaped: {c.ingress:.0%} of its duration is spent fading (50 % = no flat bottom)",
        )  # fmt: skip
        other.append("A grazing eclipse of a binary star (V shape).")

    # The same search for brightenings shows what the noise can do. A star cannot brighten through a transit.
    if c.bumps_as_strong >= 2 and c.bumps_as_strong >= 0.5 * c.dips_as_strong:
        found.add(
            Cause.NOISE, f"{c.bumps_as_strong} stars brighten as significantly as this one dips, so noise can do this", severe=True
        )
        other.append("Noise that is not Gaussian, for example uneven seeing or guiding.")
    elif c.bumps_as_strong:
        found.add(Cause.NOISE, f"{c.bumps_as_strong} star(s) brighten as significantly as this one dips")
    if c.beta >= 2:
        found.add(Cause.NOISE, f"slow noise makes the depth {c.beta:.1f} times less certain than independent noise would")
    if c.crowded:
        found.add(Cause.CLOUD, "an unusually large share of the stars in these images shows dips", severe=True)

    if c.odd_even_sigma is not None and c.odd_even_sigma >= 3:
        found.add(Cause.BINARY, f"odd and even dips differ in depth by {c.odd_even_sigma:.1f} sigma")
        other.append("An eclipsing binary with twice this period.")
    if c.secondary_sigma is not None and c.secondary_sigma >= 3:
        found.add(Cause.BINARY, f"there is a second dip half a period later ({c.secondary_sigma:.1f} sigma)")
        other.append("An eclipsing binary, whose two eclipses differ in depth.")

    # Airmass and sky brightness both follow the height of the star: one slow change of the night, not two weaknesses.
    height = [n for n in ("airmass", "sky brightness") if 0.5 <= c.nuisance.get(n, 1.0) < 0.8]
    weaknesses = len(minor) - max(0, len(height) - 1)
    quality = Quality.MEDIUM
    if severe:
        quality = Quality.LOW
    elif c.events >= 2 and c.snr >= 1.3 * c.threshold and len(minor) <= 1:
        quality = Quality.HIGH
    elif c.events < 2 and weaknesses >= 3:
        quality = Quality.LOW
    other += [
        "An eclipsing binary star, alone or blended with this star.",
        "Ordinary variability of the star (spots, pulsation) seen for a short time.",
        "Thin cloud, seeing or a flat-field error that the comparison stars did not share.",
    ]
    return Verdict(quality, severe, minor, list(dict.fromkeys(other)), found)
