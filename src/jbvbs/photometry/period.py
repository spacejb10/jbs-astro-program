"""Period search on real measured points: Lomb-Scargle with honest limits on what can be claimed."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.timeseries import LombScargle

MIN_POINTS = 20  # a sinusoid with a free mean and frequency has 4 parameters; fewer points fit almost anything
MIN_CYCLES = 2.0  # a pattern must be seen to repeat before it is called periodic
MIN_POINTS_PER_CYCLE = 3
MIN_PHASE_COVERAGE = 0.6  # share of ten phase bins that must hold real points
SAMPLES_PER_PEAK = 8
MAX_FREQUENCIES = 200_000
ALIAS_POWER = 0.8  # an alias reaching this share of the best power cannot be excluded
SIDEREAL_PER_DAY = 1.0027379


@dataclass(slots=True)
class PeriodResult:
    searched: bool
    reliable: bool = False
    period_d: float | None = None
    period_err_d: float | None = None
    t0: float | None = None  # first usable time, same system as the input
    power: float | None = None
    fap: float | None = None
    cycles: float | None = None  # baseline / period
    longer_than_d: float | None = None
    note: str = ""
    aliases: list[dict[str, float]] = field(default_factory=list)


def phase_fold(times: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Phase 0..1 of each real time; missing times stay NaN. No points are added or repeated."""
    if not (np.isfinite(period) and period > 0):
        raise ValueError("The period must be a positive number of days.")
    return np.mod((np.asarray(times, dtype=float) - t0) / period, 1.0)


def frequency_limits(times: np.ndarray) -> tuple[float, float, float] | None:
    """(lowest, highest, step) in cycles per day that these times can support, or None.

    Lowest: one cycle over the whole baseline. Highest: half the typical sampling rate, because faster signals
    cannot be told from slower ones on near-regular sampling. Step: SAMPLES_PER_PEAK per peak width (1/baseline).
    """
    t = np.sort(np.asarray(times, dtype=float))
    if t.size < 3:
        return None
    baseline = float(t[-1] - t[0])
    gaps = np.diff(t)
    gaps = gaps[gaps > 0]
    if baseline <= 0 or gaps.size == 0:
        return None
    low, high = 1.0 / baseline, 0.5 / float(np.median(gaps))
    if high <= low * MIN_CYCLES:
        return None
    return low, high, 1.0 / (SAMPLES_PER_PEAK * baseline)


def refined_grid(f: float, step: float, low: float, high: float) -> np.ndarray:
    """200 times finer frequencies within one step of f, inside the searched range.

    The search grid only places a peak to half a step, 1/(16 baseline). The error of a well-measured sinusoid is
    smaller (0.0055/baseline for 200 points at signal-to-noise 10), so an unrefined period would be further off
    than its stated uncertainty.
    """
    return np.linspace(max(low, f - step), min(high, f + step), 401)


def cycle_coverage(times: np.ndarray, period: float, t0: float) -> tuple[int, float]:
    """(number of separate cycles holding enough points, share of ten phase bins with points)."""
    cycle = np.floor((times - t0) / period).astype(int)
    _, counts = np.unique(cycle, return_counts=True)
    bins = np.unique(np.floor(phase_fold(times, period, t0) * 10).astype(int) % 10)
    return int((counts >= MIN_POINTS_PER_CYCLE).sum()), bins.size / 10


def alias_frequencies(f: float, cadence_d: float, multi_night: bool) -> list[tuple[str, float]]:
    """Frequencies that sampling can confuse with f."""
    out: list[tuple[str, float]] = []
    if multi_night:
        for k in (1, 2):
            out += [(f"+{k}/day", f + k), (f"-{k}/day", abs(f - k))]
    out.append(("cadence", abs(1.0 / cadence_d - f)))
    return [(name, a) for name, a in out if a > 0]


def search_period(
    times: np.ndarray, flux: np.ndarray, err: np.ndarray, false_alarm: float, trials: int = 1
) -> PeriodResult:
    """Best sinusoidal period of the usable points given, and whether it deserves to be called one.

    times in days; err are the errors after rescaling to the real noise floor. trials: how many stars are being
    searched, which multiplies the false-alarm probability.
    """
    ok = np.isfinite(times) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    t, y, dy = np.asarray(times)[ok], np.asarray(flux)[ok], np.asarray(err)[ok]
    if t.size < MIN_POINTS:
        return PeriodResult(False, note=f"No period search: {t.size} usable points, at least {MIN_POINTS} are needed.")
    limits = frequency_limits(t)
    if limits is None or np.ptp(y) == 0:
        return PeriodResult(False, note="No period search: the time span is too short for the spacing of the exposures.")
    low, high, step = limits
    baseline = 1.0 / low
    notes = []
    if (high - low) / step > MAX_FREQUENCIES:
        high = low + step * MAX_FREQUENCIES
        notes.append(f"Periods shorter than {1 / high:.4g} d were not searched.")
    freq = low + step * np.arange(int(np.floor((high - low) / step)) + 1)
    t0 = float(t.min())
    ls = LombScargle(t - t0, y, dy)
    power = np.asarray(ls.power(freq), dtype=float)
    if not np.isfinite(power).any():
        return PeriodResult(False, note="No period search: the brightness values do not constrain a sinusoid.")
    best = int(np.nanargmax(power))
    fine = refined_grid(float(freq[best]), step, low, high)
    peak = np.asarray(ls.power(fine, method="cython"), dtype=float)  # exact sums; the FFT method approximates
    top = int(np.nanargmax(peak)) if np.isfinite(peak).any() else -1
    f, p = (float(fine[top]), float(peak[top])) if top >= 0 else (float(freq[best]), float(power[best]))
    p = float(np.clip(p, 0.0, 1.0))
    # Baluev's analytic bound for the largest peak in this frequency range, then times the number of stars.
    fap = float(ls.false_alarm_probability(p, method="baluev", minimum_frequency=low, maximum_frequency=high))
    fap = min(1.0, fap * max(1, trials)) if np.isfinite(fap) else 1.0
    period, cycles = 1.0 / f, baseline * f
    result = PeriodResult(True, False, period, None, t0, p, fap, cycles)

    # Frequency error of a sinusoid in white noise (Montgomery & O'Donoghue 1999): sqrt(6/N) s / (pi T A).
    model = np.asarray(ls.model(t - t0, f))
    amplitude = float(np.ptp(np.asarray(ls.model(np.linspace(0, period, 100), f))) / 2)
    if amplitude > 0:
        sigma_f = np.sqrt(6 / t.size) * float(np.std(y - model)) / (np.pi * baseline * amplitude)
        result.period_err_d = float(sigma_f * period**2)

    if fap > false_alarm:
        result.note = " ".join([*notes, f"No significant period: false-alarm probability {fap:.2g}."])
        return result
    if cycles < MIN_CYCLES:
        result.longer_than_d = baseline / MIN_CYCLES
        result.note = " ".join(
            [*notes, f"The change is slow compared with the observations: any period is longer than about "
             f"{result.longer_than_d:.3g} d and cannot be measured from these data."]
        )  # fmt: skip
        return result
    full_cycles, coverage = cycle_coverage(t, period, t0)
    gaps = np.diff(np.sort(t))
    cadence = float(np.median(gaps[gaps > 0]))
    multi_night = bool((gaps > 0.25).any())
    rivals = []
    for name, a in alias_frequencies(f, cadence, multi_night):
        if not low <= a <= high or abs(a - f) < 1.5 / baseline:
            continue
        near = np.abs(freq - a) <= 1.0 / baseline
        strength = float(np.nanmax(power[near])) / p if near.any() and p > 0 else 0.0
        result.aliases.append({"period_d": 1.0 / a, "relative_power": strength})
        if strength >= ALIAS_POWER:
            rivals.append(f"{1.0 / a:.5g} d ({name})")
    nightly = multi_night and any(
        abs(f - k * d) < 1.0 / baseline for k in (1, 2, 3) for d in (1.0, SIDEREAL_PER_DAY)
    )
    problems = []
    if full_cycles < MIN_CYCLES:
        problems.append("fewer than two cycles contain enough points")
    if coverage < MIN_PHASE_COVERAGE:
        problems.append(f"only {coverage:.0%} of the cycle was observed")
    if rivals:
        problems.append("sampling aliases fit almost as well: " + ", ".join(rivals))
    if nightly:
        problems.append("it coincides with the daily observing rhythm")
    result.reliable = not problems
    if problems:
        notes.append("Period not reliable: " + "; ".join(problems) + ".")
    else:
        notes.append(f"{cycles:.1f} cycles covered; false-alarm probability {fap:.2g}.")
    notes.append("A star with two similar dips per orbit (an eclipsing binary) has twice this period.")
    result.note = " ".join(notes)
    return result


def as_lightcurve_period(r: PeriodResult, t0_jd_utc: float, time_system: str) -> dict[str, Any] | None:
    """The dictionary stored on LightCurve.periods, or None when nothing was searched or found."""
    if not r.searched or r.period_d is None:
        return None
    return {
        "period_d": r.period_d,
        "period_err_d": r.period_err_d,
        "t0_jd": t0_jd_utc,
        "power": r.power,
        "fap": r.fap,
        "method": f"Lomb-Scargle, one sinusoid with floating mean, times in {time_system}",
        "reliable": r.reliable,
        "note": r.note,
    }
