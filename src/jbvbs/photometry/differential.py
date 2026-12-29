"""Ensemble differential photometry with error propagation (after Broeg et al. 2005, AN 326, 134).

Notation: F[star, exposure] is a count rate. Every comparison star i is divided by its own typical level
m_i to give f = F / m. The ensemble in exposure n is E(n) = sum(w f) / sum(w) over the comparison stars
measured in that exposure, and the light curve of a star is F / (m E). A star that belongs to the ensemble
is always corrected with an ensemble that leaves it out. Levels m and weights w = 1 / variance are found
by iteration; refining m makes E insensitive to a comparison star being missing from some exposures.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ..core.errors import InsufficientData
from ..imaging.types import PhotFlag

# BLENDED and NO_CENTROID describe how a point was measured, and LOW_SNR is already expressed by its error
# bar. Discarding faint points would hide exactly the eclipses we look for, so these three do not exclude a
# point from statistics. A faint STAR is excluded by its median signal-to-noise instead.
INFORMATIVE = PhotFlag.BLENDED | PhotFlag.NO_CENTROID | PhotFlag.LOW_SNR
BLOCKING = int(
    PhotFlag.SATURATED
    | PhotFlag.NEAR_EDGE
    | PhotFlag.NOT_REGISTERED
    | PhotFlag.CLOUDY
    | PhotFlag.BAD_FRAME
    | PhotFlag.HOT_PIXEL
)

MIN_COMPARISON = 3  # leaving one out must still leave two, or one star's error would dominate
MAX_COMPARISON = 80  # the ensemble error falls as 1/sqrt(n); more stars add little beyond this
MAX_WEIGHT_SHARE = 0.2  # no single star may dominate (applies when there are more than five)
MIN_WEIGHT_PRESENT = 0.5  # an exposure missing more than half the ensemble weight is not corrected
CLOUDY_BELOW = 0.5  # half the light lost: more than extinction between airmass 1 and 3 (0.6 mag at worst)
MAD_TO_SIGMA = 1.4826


def usable(flags: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Points that may enter statistics: finite and without a blocking flag."""
    return np.isfinite(values) & ((np.asarray(flags) & BLOCKING) == 0)


def nanmedian(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """np.nanmedian that returns NaN for empty slices without a warning."""
    if np.size(a) == 0 and axis is None:
        return np.float64(np.nan)  # type: ignore[return-value]
    if not np.isnan(a).any():  # the same number, without numpy's slow row by row search for gaps
        return np.median(a, axis=axis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def mad_sigma(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Robust standard deviation from the median absolute deviation, ignoring NaN."""
    a = np.asarray(a, dtype=float)
    centre = nanmedian(a, axis=axis)
    if axis is not None:
        centre = np.expand_dims(centre, axis)
    return MAD_TO_SIGMA * nanmedian(np.abs(a - centre), axis=axis)


@dataclass(slots=True)
class Ensemble:
    """The ensemble correction seen by each star of a set (each star's own light left out)."""

    level: np.ndarray  # [M,N] E(n), NaN where it cannot be formed
    err: np.ndarray  # [M,N] 1 sigma of level


def leave_one_out(f: np.ndarray, var: np.ndarray, present: np.ndarray, weights: np.ndarray) -> Ensemble:
    """Weighted mean of f over the comparison stars for each star, without that star.

    f, var, present are [M,N]; weights is [M] with 0 for stars outside the ensemble (for those nothing is
    left out). The variance of a weighted mean is sum(w^2 var) / sum(w)^2.
    """
    w = np.where(present, weights[:, None], 0.0)
    fz = np.where(present, f, 0.0)
    vz = np.where(present, var, 0.0)
    wf, wv = w * fz, w * w * vz
    s, sw, sv = wf.sum(axis=0), w.sum(axis=0), wv.sum(axis=0)
    count = (w > 0).sum(axis=0)
    w_left = sw - w
    n_left = count - (w > 0)
    w_expected = weights.sum() - weights[:, None]
    ok = (n_left >= MIN_COMPARISON - 1) & (w_left > MIN_WEIGHT_PRESENT * w_expected) & (w_left > 0)
    safe = np.where(ok, w_left, 1.0)
    level = np.where(ok, (s - wf) / safe, np.nan)
    err = np.where(ok, np.sqrt(np.maximum(sv - wv, 0.0)) / safe, np.nan)
    level = np.where(level > 0, level, np.nan)
    return Ensemble(level, np.where(np.isfinite(level), err, np.nan))


def relative_flux(
    flux: np.ndarray, err: np.ndarray, norm: np.ndarray, ens: Ensemble
) -> tuple[np.ndarray, np.ndarray]:
    """F / (m E) and its error: the star's own noise and the ensemble's noise added in quadrature."""
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = norm[:, None] * ens.level
        rel = flux / denom
        rel_err = np.hypot(err / denom, rel * ens.err / ens.level)
    bad = ~np.isfinite(rel) | ~np.isfinite(rel_err)
    return np.where(bad, np.nan, rel), np.where(bad, np.nan, rel_err)


def cap_shares(w: np.ndarray, share: float) -> np.ndarray:
    """Limit each weight to a share of the total. Iterates because capping lowers the total."""
    w = np.array(w, dtype=float)
    n = int((w > 0).sum())
    if n == 0 or share * n <= 1:  # an equal split already exceeds the cap
        return w
    for _ in range(50):
        limit = share * w.sum()
        if w.max() <= limit * (1 + 1e-9):
            break
        w = np.minimum(w, limit)
    return w


@dataclass(slots=True)
class Solution:
    rel_flux: np.ndarray  # [M,N]
    rel_flux_err: np.ndarray  # [M,N]
    weight: np.ndarray  # [M], sums to 1
    norm: np.ndarray  # [M] each star's typical level
    zero_point: np.ndarray  # [N] 1 = the group's typical transparency
    zero_point_err: np.ndarray  # [N]
    rms: np.ndarray  # [M]
    expected_rms: np.ndarray  # [M]
    n_rejected: int  # comparison stars removed because they were noisier than their peers


def solve(
    flux: np.ndarray,
    err: np.ndarray,
    present: np.ndarray,
    frame_ok: np.ndarray,
    eligible: np.ndarray,
    max_iter: int = 25,
) -> Solution:
    """Iterate levels and weights over the eligible stars, then correct every star.

    present [M,N]: this measurement may be used in the ensemble. frame_ok [N]: exposures used to set levels
    and scatter (clouded or trailed ones are corrected but do not influence the solution).
    """
    comps = np.flatnonzero(eligible)
    if comps.size < MIN_COMPARISON:
        raise InsufficientData(
            f"Only {comps.size} suitable comparison star(s) were found; at least {MIN_COMPARISON} are needed "
            "(unsaturated, isolated, bright and measured in nearly every exposure)."
        )
    f_c, e_c, p_c = flux[comps], err[comps], present[comps]
    use = p_c & frame_ok[None, :]
    norm = nanmedian(np.where(use, f_c, np.nan), axis=1)
    alive = np.isfinite(norm) & (norm > 0)
    norm = np.where(alive, norm, 1.0)
    rel_noise = nanmedian(np.where(use, e_c, np.nan), axis=1) / norm
    weights = np.where(alive & (rel_noise > 0), 1.0 / np.maximum(rel_noise, 1e-9) ** 2, 0.0)
    extra = np.zeros(comps.size)  # intrinsic scatter beyond the noise model, relative
    n_rejected = 0
    share = MAX_WEIGHT_SHARE

    for iteration in range(max_iter):
        weights = cap_shares(weights, share)
        if (weights > 0).sum() < MIN_COMPARISON:
            raise InsufficientData("Too few comparison stars had consistent brightness to form an ensemble.")
        weights = weights / weights.sum()
        var = (e_c / norm[:, None]) ** 2 + extra[:, None] ** 2
        ens = leave_one_out(f_c / norm[:, None], var, p_c, weights)
        rel, rel_err = relative_flux(f_c, e_c, norm, ens)
        centre = nanmedian(np.where(use, rel, np.nan), axis=1)
        good = np.isfinite(centre) & (centre > 0)
        centre = np.where(good, centre, 1.0)
        scatter = mad_sigma(np.where(use, rel / centre[:, None], np.nan), axis=1)
        noise = nanmedian(np.where(use, rel_err / centre[:, None], np.nan), axis=1)
        good &= np.isfinite(scatter) & np.isfinite(noise) & (noise > 0)
        weights = np.where(good, weights, 0.0)

        # Reject stars whose scatter/noise ratio stands out from the other comparison stars. The factor
        # 1.5 stops a very uniform ensemble from rejecting harmless stars.
        active = weights > 0
        if iteration >= 2 and active.sum() > MIN_COMPARISON:
            log_ratio = np.full(comps.size, np.nan)
            log_ratio[active] = np.log(np.maximum(scatter[active] / noise[active], 1e-6))
            middle, spread = nanmedian(log_ratio), mad_sigma(log_ratio)
            bad = active & (log_ratio - middle > max(4 * float(spread), np.log(1.5)))
            room = int(active.sum()) - MIN_COMPARISON
            worst = np.flatnonzero(bad)
            worst = worst[np.argsort(-log_ratio[worst])][:room]
            weights[worst] = 0.0
            n_rejected += worst.size
            active = weights > 0

        new = np.zeros(comps.size)
        new[active] = 1.0 / np.maximum(scatter[active], noise[active]) ** 2
        extra = np.where(good, np.sqrt(np.maximum(scatter**2 - noise**2, 0.0)), 0.0)
        norm = norm * centre
        capped = cap_shares(new, share)
        total = capped.sum()
        change = np.abs(capped / total - weights / max(weights.sum(), 1e-300)).max() if total > 0 else np.inf
        weights = new
        if iteration >= 4 and change < 1e-3 and np.abs(centre - 1).max() < 1e-5:
            break

    weights = cap_shares(weights, share)
    if (weights > 0).sum() < MIN_COMPARISON:
        raise InsufficientData("Too few comparison stars had consistent brightness to form an ensemble.")
    weights = weights / weights.sum()
    full_w = np.zeros(flux.shape[0])
    full_w[comps] = weights
    full_norm = np.ones(flux.shape[0])
    full_norm[comps] = norm
    full_extra = np.zeros(flux.shape[0])
    full_extra[comps] = extra

    # Transparency: the ensemble with every star included, scaled to 1 in a typical exposure.
    fz = np.where(p_c, f_c / norm[:, None], 0.0)
    wz = np.where(p_c, weights[:, None], 0.0)
    vz = np.where(p_c, (e_c / norm[:, None]) ** 2 + extra[:, None] ** 2, 0.0)
    sw = wz.sum(axis=0)
    some = sw > 0
    zp = np.where(some, (wz * fz).sum(axis=0) / np.where(some, sw, 1.0), np.nan)
    zp_err = np.where(some, np.sqrt((wz**2 * vz).sum(axis=0)) / np.where(some, sw, 1.0), np.nan)
    typical = float(nanmedian(np.where(frame_ok, zp, np.nan)))
    if np.isfinite(typical) and typical > 0:
        zp, zp_err = zp / typical, zp_err / typical

    var = (err / full_norm[:, None]) ** 2 + full_extra[:, None] ** 2
    ens = leave_one_out(flux / full_norm[:, None], var, present & (full_w > 0)[:, None], full_w)
    rel, rel_err = relative_flux(flux, err, full_norm, ens)
    reference = np.isfinite(rel) & frame_ok[None, :] & present
    centre = nanmedian(np.where(reference, rel, np.nan), axis=1)
    # A star that is flagged everywhere (saturated, say) still gets a curve, scaled by its flagged points.
    centre = np.where(np.isfinite(centre), centre, nanmedian(rel, axis=1))
    centre = np.where(np.isfinite(centre) & (centre > 0), centre, np.nan)
    rel, rel_err = rel / centre[:, None], rel_err / centre[:, None]
    chosen = np.where(reference, rel, np.nan)
    rms = np.where(reference.sum(axis=1) >= 3, mad_sigma(chosen, axis=1), np.nan)
    expected = np.sqrt(nanmedian(np.where(reference, rel_err, np.nan) ** 2, axis=1))
    return Solution(rel, rel_err, full_w, full_norm * centre, zp, zp_err, rms, expected, n_rejected)


def split_halves(weights: np.ndarray, exclude: int) -> tuple[np.ndarray, np.ndarray]:
    """Two independent comparison sets of similar quality: alternate through the weight ranking."""
    order = [int(i) for i in np.argsort(-weights, kind="stable") if weights[i] > 0 and i != exclude]
    a, b = np.zeros_like(weights, dtype=float), np.zeros_like(weights, dtype=float)
    a[order[0::2]] = weights[order[0::2]]
    b[order[1::2]] = weights[order[1::2]]
    return a, b


def corrected_with(
    star: int,
    weights: np.ndarray,
    rate: np.ndarray,
    rate_err: np.ndarray,
    present: np.ndarray,
    frame_ok: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One star's light curve using a different set of comparison weights. NaN if the set is too small."""
    members = np.flatnonzero(weights > 0)
    members = members[members != star]
    n = rate.shape[1]
    if members.size < MIN_COMPARISON:
        return np.full(n, np.nan), np.full(n, np.nan)
    rows = np.concatenate([[star], members])
    w = np.concatenate([[0.0], weights[members]])
    f, e, p = rate[rows], rate_err[rows], present[rows]
    ref = p & frame_ok[None, :]
    level = nanmedian(np.where(ref, f, np.nan), axis=1)
    level = np.where(np.isfinite(level) & (level > 0), level, 1.0)
    rel, rel_err = np.empty(0), np.empty(0)
    for _ in range(3):  # refine levels so a missing comparison star does not shift the ensemble
        ens = leave_one_out(f / level[:, None], (e / level[:, None]) ** 2, p & (w > 0)[:, None], w)
        rel, rel_err = relative_flux(f, e, level, ens)
        centre = nanmedian(np.where(ref, rel, np.nan), axis=1)
        centre = np.where(np.isfinite(centre) & (centre > 0), centre, 1.0)
        rel, rel_err = rel / centre[:, None], rel_err / centre[:, None]
        level = level * centre
    return rel[0], rel_err[0]


def running_median(order_by: np.ndarray, values: np.ndarray, window: int) -> np.ndarray:
    """Median of `values` over the `window` entries nearest in rank of `order_by`. NaN entries are skipped."""
    out = np.full(np.shape(values), np.nan)
    ok = np.flatnonzero(np.isfinite(order_by) & np.isfinite(values))
    if ok.size == 0:
        return out
    ranked = ok[np.argsort(order_by[ok], kind="stable")]
    v = values[ranked]
    window = max(1, min(int(window), v.size))
    med = np.median(np.lib.stride_tricks.sliding_window_view(v, window), axis=1)  # [size - window + 1]
    out[ranked] = med[np.clip(np.arange(v.size) - window // 2, 0, med.size - 1)]
    return out


def noise_floor(flux_median: np.ndarray, rms: np.ndarray, expected: np.ndarray, window: int = 0) -> np.ndarray:
    """What scatter a constant star of each brightness really shows in this group.

    The running median of rms/expected with brightness, times expected. Real data exceed the noise model
    (flat-field errors, seeing, colour effects); a median over neighbours in brightness is not moved by the
    few that vary. With under 15 stars the single median ratio is used, and never below 1.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((expected > 0) & np.isfinite(rms), rms / expected, np.nan)
    n = int(np.isfinite(ratio).sum())
    if n == 0:
        return np.array(expected, dtype=float)
    if n < 15:
        return expected * max(1.0, float(nanmedian(ratio)))
    return expected * running_median(flux_median, ratio, window or int(np.clip(n // 10, 15, 101)))
