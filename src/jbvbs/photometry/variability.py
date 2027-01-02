"""Does a star vary more than its neighbours in brightness do, and could something dull explain it?

All statistics use points without a blocking flag (see differential.BLOCKING). They compare each star with
the other stars of the same group, so effects that touch every star raise the bar for all of them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from ..core.models import Quality
from ..imaging.types import PhotFlag, PhotometrySet
from .differential import corrected_with, mad_sigma, nanmedian, running_median, split_halves, usable

MIN_FOR_LOCUS = 15  # with fewer stars a brightness-dependent noise level cannot be traced
BLOCK_SHARE = 20  # a slow change is looked for in averages of a 20th of the exposures,
MIN_BLOCK = 5  # but of at least this many
MIN_BLOCKS = 5
MIN_PAIRS = 6  # consecutive pairs needed before time correlation means anything
CORRELATION_P = 1e-3  # second, independent-of-size test; the star count is already covered by the excess test
STRONG_RATIO = 5.0  # robust scatter over the noise floor: more than half of all points must be affected
MAX_PAIR_GAP = 5.0  # consecutive points further apart than this many typical spacings are not a pair
RHO_STRONG = 0.7  # half of the ranked variation (0.7^2) shared with a nuisance quantity
RHO_NOTABLE = 0.4
RHO_PERFECT = 0.9


@dataclass(slots=True)
class StarStatistics:
    """All arrays are [M]; NaN where a star was not tested."""

    tested: np.ndarray  # bool
    n: np.ndarray
    snr: np.ndarray
    level: np.ndarray  # median flux, ADU
    chi_ratio: np.ndarray  # sqrt(reduced chi-square) with noise-model errors
    scale: np.ndarray  # the same for a typical star of this brightness = error rescaling factor
    chi2_red: np.ndarray  # reduced chi-square after rescaling
    robust_ratio: np.ndarray  # robust rms / (scale x expected rms)
    z_excess: np.ndarray
    p_excess: np.ndarray
    eta: np.ndarray  # von Neumann ratio, 2 for uncorrelated noise
    z_corr: np.ndarray
    p_corr: np.ndarray
    stetson_j: np.ndarray  # descriptive only
    # The same excess test for averages of ``block`` exposures, where thin cloud that shakes all stars hides a slow change no longer.
    slow_ratio: np.ndarray | None = None  # how many times that of similar stars
    z_slow: np.ndarray | None = None
    p_slow: np.ndarray | None = None
    block: int = 0

    @property
    def n_tested(self) -> int:
        return int(self.tested.sum())


def good_points(phot: PhotometrySet) -> np.ndarray:
    """[M,N] points that may be used in statistics."""
    with np.errstate(invalid="ignore"):
        return usable(phot.flags, phot.rel_flux) & np.isfinite(phot.rel_flux_err) & (phot.rel_flux_err > 0)


def select_stars(phot: PhotometrySet, min_snr: float, min_points: int, max_stars: int) -> np.ndarray:
    """Stars worth testing [M]: bright enough, with enough points and at least half of the usable exposures."""
    good = good_points(phot)
    n = good.sum(axis=1)
    frames = int(good.any(axis=0).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = nanmedian(np.where(good, phot.flux / phot.flux_err, np.nan), axis=1)
        level = nanmedian(np.where(good, phot.flux, np.nan), axis=1)
        ok = (n >= min_points) & (n >= 0.5 * frames) & (snr >= min_snr) & (level > 0)
    idx = np.flatnonzero(ok)
    out = np.zeros(ok.size, dtype=bool)
    out[idx[np.argsort(-level[idx], kind="stable")][:max_stars]] = True
    return out


def weighted_chi(values: np.ndarray, err: np.ndarray) -> tuple[float, float]:
    """(weighted mean, sqrt of the reduced chi-square about it)."""
    w = 1.0 / err**2
    mean = float((w * values).sum() / w.sum())
    return mean, float(np.sqrt((((values - mean) / err) ** 2).sum() / (values.size - 1)))


def pair_mask(jd: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """For consecutive points, True where both belong to one uninterrupted stretch of observing."""
    if jd.size < 2:
        return np.zeros(0, dtype=bool)
    gap = np.diff(jd)
    positive = gap[gap > 0]
    typical = float(np.median(positive)) if positive.size else 0.0
    return (np.diff(labels) == 0) & (gap <= MAX_PAIR_GAP * typical)


def von_neumann(u: np.ndarray, pairs: np.ndarray) -> tuple[float, int]:
    """(mean squared successive difference / variance, number of pairs) of normalised residuals.

    2 for uncorrelated noise, smaller when neighbours in time resemble each other.
    """
    n_pairs = int(pairs.sum())
    variance = float((u**2).sum() / (u.size - 1)) if u.size > 1 else 0.0
    if n_pairs == 0 or variance <= 0:
        return float("nan"), n_pairs
    return float((np.diff(u)[pairs] ** 2).mean() / variance), n_pairs


def von_neumann_sigma(n_pairs: int) -> float:
    """Standard deviation of the ratio for white noise: 2 sqrt((n-2)/(n^2-1)) with n = pairs + 1 points."""
    n = n_pairs + 1
    return 2.0 * float(np.sqrt((n - 2) / (n * n - 1))) if n > 2 else float("inf")


def stetson_j(u: np.ndarray, pairs: np.ndarray) -> float:
    """Mean of sign(P) sqrt|P| over consecutive pairs, P the product of normalised residuals."""
    if not pairs.any():
        return float("nan")
    p = (u[:-1] * u[1:])[pairs] * u.size / (u.size - 1)
    return float((np.sign(p) * np.sqrt(np.abs(p))).mean())


def star_statistics(phot: PhotometrySet, tested: np.ndarray, labels: np.ndarray) -> StarStatistics:
    good = good_points(phot)
    m = tested.size
    nan = np.full(m, np.nan)
    n = good.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = nanmedian(np.where(good, phot.flux / phot.flux_err, np.nan), axis=1)
        level = nanmedian(np.where(good, phot.flux, np.nan), axis=1)
    out = StarStatistics(
        tested, n, snr, level, nan.copy(), np.ones(m), nan.copy(), nan.copy(), nan.copy(), nan.copy(),
        nan.copy(), nan.copy(), nan.copy(), nan.copy(),
    )  # fmt: skip
    idx = np.flatnonzero(tested & (n >= 3))
    if idx.size == 0:
        return out
    n_pairs = np.zeros(m, dtype=int)
    for s in idx:
        g = good[s]
        err = phot.rel_flux_err[s, g]
        mean, out.chi_ratio[s] = weighted_chi(phot.rel_flux[s, g], err)
        u = (phot.rel_flux[s, g] - mean) / err
        pairs = pair_mask(phot.jd_utc_mid[g], labels[g])
        out.eta[s], n_pairs[s] = von_neumann(u, pairs)
        out.stetson_j[s] = stetson_j(u, pairs)

    # Excess scatter: distance above the typical star of the same brightness, in units of the real star-to-star
    # spread (never less than the sampling error of a standard deviation, 1/sqrt(2(n-1))).
    log_q = np.full(m, np.nan)
    log_q[idx] = np.log(np.maximum(out.chi_ratio[idx], 1e-6))
    if idx.size >= MIN_FOR_LOCUS:
        locus = running_median(level, log_q, int(np.clip(idx.size // 10, MIN_FOR_LOCUS, 101)))
        spread = float(mad_sigma(log_q - locus))
    else:
        locus = np.where(np.isfinite(log_q), max(0.0, float(nanmedian(log_q))), np.nan)
        spread = float(mad_sigma(log_q)) if idx.size >= 5 else 0.0
    spread = spread if np.isfinite(spread) else 0.0
    dof = n[idx] - 1.0
    out.scale[idx] = np.exp(locus[idx])
    out.chi2_red[idx] = (out.chi_ratio[idx] / out.scale[idx]) ** 2
    out.z_excess[idx] = (log_q[idx] - locus[idx]) / np.maximum(spread, 1.0 / np.sqrt(2.0 * dof))
    # Both the comparison with other stars and the chi-square after rescaling must agree: keep the weaker.
    out.p_excess[idx] = np.maximum(stats.norm.sf(out.z_excess[idx]), stats.chi2.sf(out.chi2_red[idx] * dof, dof))
    with np.errstate(divide="ignore", invalid="ignore"):
        out.robust_ratio[idx] = phot.rms[idx] / (out.scale[idx] * phot.expected_rms[idx])

    # Time correlation: if every star shows some (drifting seeing, clouds), judge against that, not against 2.
    usable_eta = np.where(n_pairs >= MIN_PAIRS, out.eta, np.nan)
    centre, eta_spread = 2.0, 0.0
    if np.isfinite(usable_eta).sum() >= MIN_FOR_LOCUS:
        centre = min(2.0, float(nanmedian(usable_eta)))
        eta_spread = float(mad_sigma(usable_eta))
    for s in idx:
        if np.isfinite(usable_eta[s]):
            out.z_corr[s] = (centre - usable_eta[s]) / max(eta_spread, von_neumann_sigma(int(n_pairs[s])))
            out.p_corr[s] = float(stats.norm.sf(out.z_corr[s]))
    _slow_changes(out, phot, good, idx, labels)
    return out


def block_chi(y: np.ndarray, err: np.ndarray, labels: np.ndarray, block: int) -> tuple[float, int]:
    """(sqrt of the reduced chi-square of averages over ``block`` points about their mean, number of averages). Blocks never cross a break."""
    run = np.cumsum(np.concatenate([[0], np.diff(labels) != 0]))
    start = np.searchsorted(run, run)
    _, which = np.unique(np.column_stack([run, (np.arange(y.size) - start) // block]), axis=0, return_inverse=True)
    which = which.ravel()
    w = 1 / err**2
    total = np.bincount(which, w)
    keep = np.bincount(which) > block // 2
    if keep.sum() < MIN_BLOCKS:
        return float("nan"), int(keep.sum())
    mean, weight = (np.bincount(which, w * y) / total)[keep], total[keep]
    middle = (weight * mean).sum() / weight.sum()
    return float(np.sqrt((weight * (mean - middle) ** 2).sum() / (keep.sum() - 1))), int(keep.sum())


def _slow_changes(out: StarStatistics, phot: PhotometrySet, good: np.ndarray, idx: np.ndarray, labels: np.ndarray) -> None:
    m = out.tested.size
    out.block = max(MIN_BLOCK, labels.size // BLOCK_SHARE)
    chi, dof = np.full(m, np.nan), np.ones(m)
    for s in idx:
        g = good[s]
        chi[s], k = block_chi(phot.rel_flux[s, g], phot.rel_flux_err[s, g], labels[g], out.block)
        dof[s] = max(1, k - 1)
    out.slow_ratio, out.z_slow, out.p_slow = np.full(m, np.nan), np.full(m, np.nan), np.ones(m)
    use = np.flatnonzero(np.isfinite(chi))
    if use.size < MIN_FOR_LOCUS:
        return  # too few stars to know what is usual here
    log_q = np.log(np.maximum(chi, 1e-6))
    locus = running_median(out.level, log_q, int(np.clip(use.size // 10, MIN_FOR_LOCUS, 101)))
    spread = float(mad_sigma(log_q - locus))
    out.slow_ratio[use] = np.exp(log_q - locus)[use]
    out.z_slow[use] = ((log_q - locus) / np.maximum(spread if np.isfinite(spread) else 0.0, 1 / np.sqrt(2 * dof)))[use]
    out.p_slow[use] = np.maximum(stats.norm.sf(out.z_slow[use]), stats.chi2.sf(out.slow_ratio[use] ** 2 * dof[use], dof[use]))


@dataclass(slots=True)
class Decision:
    candidate: np.ndarray  # [M] bool
    excess: np.ndarray
    correlated: np.ndarray
    strong: np.ndarray
    p_limit: float  # per-star limit of the excess test
    smooth: np.ndarray | None = None  # [M] found by its slow change alone


def decide(s: StarStatistics, false_alarm: float) -> Decision:
    """Candidate = significant excess scatter AND (time-correlated OR strong amplitude), or a slow change that passes the same limit twice.

    The excess test uses false_alarm / stars tested (Bonferroni), so pure noise yields on average at most
    false_alarm candidates per group. The second condition can only lower that number.
    """
    p_limit = false_alarm / max(1, s.n_tested)
    with np.errstate(invalid="ignore"):
        excess = s.tested & (s.p_excess < p_limit)
        correlated = s.tested & (s.p_corr < CORRELATION_P)
        strong = s.tested & (s.robust_ratio >= STRONG_RATIO)
        # Under thin cloud the scatter from one exposure to the next hides a smooth change, so that is asked for separately and strictly.
        smooth = s.tested & (s.p_slow < p_limit) & (s.p_corr < p_limit) if s.p_slow is not None else np.zeros_like(excess)
    found = excess & (correlated | strong)
    return Decision(found | smooth, excess, correlated, strong, p_limit, smooth & ~found)


# ---- dull explanations ----------------------------------------------------------------------------------
@dataclass(slots=True)
class Correlation:
    name: str
    rho: float
    p: float  # allows for slow drifts in both series; NaN when that leaves too little information
    n: int

    @property
    def severity(self) -> int:
        """2 = a plausible explanation, 1 = cannot be told apart from it, 0 = no concern.

        2: clearly significant (six quantities tested at 1 %) or an almost perfect match. 1: a strong match that
        could be coincidence because both change slowly, as any slow real variation does through one night.
        """
        r = abs(self.rho)
        if r >= RHO_PERFECT or (r >= RHO_NOTABLE and self.p < 0.01 / 6):
            return 2
        return 1 if r >= RHO_STRONG else 0


def lag1(a: np.ndarray) -> float:
    d = a - a.mean()
    total = float((d**2).sum())
    return float((d[:-1] * d[1:]).sum() / total) if total > 0 else 0.0


def spearman(name: str, a: np.ndarray, b: np.ndarray) -> Correlation | None:
    """Rank correlation with a p-value based on the effective number of independent points.

    Two slow drifts correlate by chance far more often than independent points would, so the sample size is
    reduced to n (1 - r1 r2) / (1 + r1 r2) with r the lag-1 autocorrelations (Bartlett). Inputs in time order.
    """
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 6 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return None
    ra, rb = stats.rankdata(a[ok]), stats.rankdata(b[ok])
    rho = float(np.clip(np.corrcoef(ra, rb)[0, 1], -1.0, 1.0))
    product = max(0.0, lag1(ra) * lag1(rb))
    n_eff = n * (1 - product) / (1 + product)
    if n_eff < 4:
        return Correlation(name, rho, float("nan"), n)
    t = abs(rho) * np.sqrt((n_eff - 2) / max(1e-12, 1 - rho**2))
    return Correlation(name, rho, float(2 * stats.t.sf(t, n_eff - 2)), n)


def follows_star_width(phot: PhotometrySet, star: int, good: np.ndarray) -> bool:
    """True if most of a star's changes are explained by the width of the star images.

    When focus or seeing change, light of a neighbour or of a nebula enters or leaves the aperture. Both tests must
    agree: a clearly significant rank correlation, and at least half of the variance gone after a straight-line fit.
    """
    use = good & np.isfinite(phot.rel_flux[star]) & np.isfinite(phot.fwhm)
    y, x = phot.rel_flux[star, use], phot.fwhm[use]
    c = spearman("star width (FWHM)", y, x)
    if c is None or c.severity < 2 or np.var(y) <= 0:
        return False
    return bool(np.var(y - np.polyval(np.polyfit(x - x.mean(), y, 1), x - x.mean())) < 0.5 * np.var(y))


def nuisance_correlations(
    phot: PhotometrySet, star: int, good: np.ndarray, x: np.ndarray, y: np.ndarray
) -> list[Correlation]:
    """Rank correlation of the star's brightness with everything that should not matter."""
    series = {
        "airmass": phot.airmass,
        "star width (FWHM)": phot.fwhm,
        "sky brightness": phot.sky,
        "transparency (zero point)": phot.zero_point,
        "x position on the sensor": x,
        "y position on the sensor": y,
    }
    rel = np.where(good, phot.rel_flux[star], np.nan)
    found = [spearman(name, rel, np.asarray(values, float)) for name, values in series.items()]
    return [c for c in found if c is not None]


@dataclass(slots=True)
class SplitCheck:
    kept_a: float  # scatter with half A / scatter with the full ensemble
    kept_b: float
    disagreement: float  # scatter of (A - B) / scatter with the full ensemble

    @property
    def survives(self) -> bool:
        """Seen with either half, and the halves differ by clearly less than the variation itself."""
        return min(self.kept_a, self.kept_b) >= 0.7 and self.disagreement <= 0.5


def split_check(phot: PhotometrySet, star: int, good: np.ndarray) -> SplitCheck | None:
    """Repeat the correction with two separate halves of the comparison stars. None if there are too few."""
    half_a, half_b = split_halves(phot.comp_weight, star)
    seconds = np.where(np.isfinite(phot.exptime) & (phot.exptime > 0), phot.exptime, 1.0)
    rate, rate_err = phot.flux / seconds, phot.flux_err / seconds
    present = usable(phot.flags & ~int(PhotFlag.BAD_FRAME | PhotFlag.CLOUDY), rate)
    whole_frame = int(PhotFlag.BAD_FRAME | PhotFlag.CLOUDY | PhotFlag.NOT_REGISTERED)
    frame_ok = ~((phot.flags & whole_frame) != 0).all(axis=0)
    a, _ = corrected_with(star, half_a, rate, rate_err, present, frame_ok)
    b, _ = corrected_with(star, half_b, rate, rate_err, present, frame_ok)
    use = good & np.isfinite(a) & np.isfinite(b)
    if use.sum() < 6:
        return None
    full = float(np.std(phot.rel_flux[star, use]))
    if full <= 0:
        return None
    return SplitCheck(
        float(np.std(a[use])) / full, float(np.std(b[use])) / full, float(np.std(a[use] - b[use])) / full
    )


def scatter_within_segments(values: np.ndarray, err: np.ndarray, labels: np.ndarray) -> float | None:
    """sqrt(reduced chi-square) after giving each uninterrupted stretch its own mean. None with one stretch.

    Used only as a diagnostic: if the variation vanishes, it is a step between stretches (flip, new night).
    """
    names = np.unique(labels)
    if names.size < 2 or values.size - names.size < 3:
        return None
    total = 0.0
    for k in names:
        v, w = values[labels == k], 1.0 / err[labels == k] ** 2
        total += float((w * (v - (w * v).sum() / w.sum()) ** 2).sum())
    return float(np.sqrt(total / (values.size - names.size)))


def grade(severe: list[str], minor: list[str], z_excess: float, correlated: bool, n: int) -> str:
    """Strength of evidence. Any plausible dull explanation makes it LOW; HIGH needs every test to be clean.

    HIGH also asks for z >= 6 (well beyond the detection limit), time correlation and 30 points.
    """
    if severe:
        return Quality.LOW
    if correlated and z_excess >= 6 and n >= 30 and len(minor) <= 1:
        return Quality.HIGH
    return Quality.MEDIUM
