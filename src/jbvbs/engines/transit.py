"""Transit search: does a star fade slightly for a while and recover, as when a planet crosses it?"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy import stats

from ..core.errors import InsufficientData
from ..core.models import (
    Candidate,
    Category,
    EngineResult,
    Evidence,
    LightCurve,
    Measurement,
    Provenance,
    Quality,
)
from ..imaging.types import FrameGroup, FrameProducts, PhotFlag, PhotometrySet
from ..photometry import colours, timing
from ..photometry import lightcurve as lcmod
from ..photometry import transit_model as tm
from ..photometry import variability as var
from ..photometry.differential import corrected_with, nanmedian, split_halves, usable
from ..photometry.explanations import annotate, surroundings, transit_checks
from ..photometry.measure import MAX_STARS, rotation_deg, segments, stack_transforms
from .base import AnalysisContext, Engine, Param
from .combine import STAR_ARCSEC, arcsec_between
from .common import report_frames, star_sightings
from .variable import KEY_GRID_PX

MAX_CANDIDATES = 30  # per group
MAX_TABLE_ROWS = 500
REFERENCE_DURATION_H = 2.0  # detection limits are quoted for a dip of about this length, common for hot Jupiters
MIN_DIP_SNR = 6.0  # real noise has longer tails than a Gaussian, so the trial-corrected limit never drops below this
MAX_SATURATED_SHARE = 0.05
PRECISION_CURVES = 3
MAX_COLOUR_CHECKS = 5  # dips per group of a colour camera looked at in red and blue: every exposure must be read again for each
UNEVEN_WARN = 0.005  # differences between places on the sensor from here on can imitate the dip of a large planet
# Periodic search
MAX_PERIODIC_STARS = 30  # the period search is the slow part: it is run on the stars with the strongest single dips
MAX_PERIODS = 40_000
PERIOD_BLOCK = 2_000  # periods per call, so that cancelling works quickly
MAX_BOX_LENGTHS = 5
BLS_OVERSAMPLE = 5
EVENT_SNR = 3.0  # one dip supports a period when it alone reaches this
MIN_RELIABLE_EVENTS = 3  # two dips fix a spacing, not a period
MAX_LISTED_EVENTS = 20


def overexposed(phot: PhotometrySet) -> str:
    """A sentence when the brightest star is saturated, else "". It is often the star the exposures were taken for."""
    measured = np.maximum(1, np.isfinite(phot.flux).sum(axis=1))
    cut = ((phot.flags & int(PhotFlag.SATURATED)) != 0).sum(axis=1) > MAX_SATURATED_SHARE * measured
    level = np.where(np.isfinite(phot.flux).any(axis=1), np.nansum(phot.flux, axis=1) / measured, -np.inf)
    brightest = int(np.argmax(level))
    if not cut[brightest]:
        return ""
    x, y = lcmod.raw_position(phot, phot.x_ref[brightest], phot.y_ref[brightest])
    others = int(cut.sum()) - 1
    if not others:
        return f"the brightest star, near ({x:.0f}, {y:.0f}), is overexposed, a dip in it cannot be seen. Shorter exposures avoid that."
    return (
        f"the brightest star, near ({x:.0f}, {y:.0f}), and {others} more are overexposed, dips in them cannot be seen. "
        "Shorter exposures avoid that."
    )


@dataclass(slots=True)
class Event:
    """One predicted dip that was actually observed."""

    mid: float  # JD (UTC)
    depth: float
    err: float  # includes red noise
    n_in: int

    @property
    def supports(self) -> bool:
        return self.depth >= EVENT_SNR * self.err


@dataclass(slots=True)
class Periodic:
    period: float
    mid: float  # JD (UTC) of one dip
    duration: float
    depth: float
    snr: float
    threshold: float
    trials: float
    events: list[Event]
    bumps_as_strong: int = 0
    odd_even_sigma: float | None = None
    secondary_sigma: float | None = None

    @property
    def supporting(self) -> int:
        return sum(e.supports for e in self.events)

    @property
    def contradicting(self) -> int:
        """Events observed well enough to exclude half the expected depth."""
        return sum(e.depth + EVENT_SNR * e.err < 0.5 * self.depth for e in self.events)


@dataclass(slots=True)
class Search:
    """All arrays of one group. Rows are the tested stars; `star` gives their index in the PhotometrySet."""

    phot: PhotometrySet
    star: np.ndarray  # [K]
    t: np.ndarray  # [N] JD (UTC) minus t_ref
    t_ref: float
    y: np.ndarray  # [K,N]
    w: np.ndarray  # [K,N] 1 / rescaled error^2, 0 where the point may not be used
    labels: np.ndarray  # [N] uninterrupted stretches
    scale: np.ndarray  # [M] error rescaling of every star of the set
    durations: np.ndarray  # [D] days
    spans: list[float]  # days, one per stretch
    cover: tm.Coverage
    uneven: tm.Uneven | None = None
    threshold: float = 0.0
    trials: float = 0.0
    beta: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # [K,D]
    dips: tm.Peaks | None = None
    dip_snr: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # [K,D] red-noise corrected
    bump_snr: np.ndarray = field(default_factory=lambda: np.zeros(0))  # [K] best brightening
    limit: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # [K,D] smallest detectable depth

    @property
    def reference(self) -> int:
        """Index of the box length closest to the reference duration."""
        return int(np.argmin(np.abs(self.durations * 24 - REFERENCE_DURATION_H)))


class TransitEngine(Engine):
    key = "transit"
    version = "1.6"
    title = "Planets of other stars"
    summary = "Looks for small temporary dips in starlight like those made by a planet crossing its star."
    description = (
        "Uses the same comparison-star photometry as the variable-star module. Boxes of many lengths are slid along "
        "every light curve while the star's normal brightness around the box is fitted at the same time. The depth is "
        "judged against the real, time-correlated noise, and the limit allows for the number of places tried. The same "
        "search for brightenings shows how often noise alone makes such shapes. Data covering several possible orbits "
        "are also searched for repeating dips. Each dip is checked against clouds, comparison stars, position, focus, "
        "airmass, sky, gaps, neighbours and saturation, and its shape is measured with a trapezoid. A dip is not a planet: "
        "eclipsing binaries and artefacts look alike and are always listed as alternatives."
    )
    min_exposures = 15
    params = (
        Param("min_snr", "Faintest star to test (signal-to-noise)", 30.0,
              "Stars whose typical signal-to-noise per exposure is below this are not tested.", 5.0, 1000.0),
        Param("max_stars", "Most stars to test", 600,
              "Brightest first. More stars take longer and make the detection limit stricter.", 10, MAX_STARS),
        Param("deepest_limit", "Least useful detection limit (percent)", 3.0,
              "Stars whose expected detection limit for a two-hour dip is worse than this are left out: they could not "
              "show a planet-sized dip.", 0.1, 50.0),
        Param("max_duration_h", "Longest dip (hours)", 8.0,
              f"Also limited to {tm.LONGEST_SHARE * 100:.0f} % of the longest unbroken observing stretch.", 0.5, 48.0),
        Param("false_alarm", "False-alarm level", 0.01,
              "Average number of false dips that Gaussian noise would give in the whole run. Lower is stricter.",
              1e-6, 0.5),
        Param("search_periods", "Search for repeating dips", True,
              "Only possible when the observations cover at least two of the shortest periods."),
        Param("min_period_d", "Shortest period (days)", 0.4,
              "Shorter periods belong almost only to close binary stars.", 0.1, 100.0),
    )  # fmt: skip

    def run(self, ctx: AnalysisContext) -> EngineResult:
        result = EngineResult()
        ctx.progress(0.0, "Grouping exposures")
        groups = ctx.products.groups(ctx.exposures)
        need = self.min_exposures
        suitable: list[FrameGroup] = []
        for g in groups:
            if any(e.is_stack for e in g.exposures):
                result.notes.append(f"{g.label}: not analysed. Stacked images are not a time series.")
            elif len(g.dated) >= need:
                suitable.append(g)
            else:
                result.notes.append(f"{g.label}: not analysed, {len(g.dated)} dated exposure(s) and {need} are needed.")
        if not suitable:
            most = max((len(g.dated) for g in groups if not any(e.is_stack for e in g.exposures)), default=0)
            raise InsufficientData(
                f"A search for transits needs at least {need} exposures of one field with the same camera, filter and "
                f"size, each with a valid time, and in practice several hours of them. The largest such group here has "
                f"{most}. Stacked images do not count."
            )
        done = 0
        reasons: list[str] = []
        for i, group in enumerate(suitable):
            a, b = i / len(suitable), (i + 1) / len(suitable)
            try:
                self._group(ctx, group, result, a, b, float(ctx.params["false_alarm"]) / len(suitable))
                done += 1
            except InsufficientData as exc:
                reasons.append(f"{group.label}: {exc}")
                result.notes.append(f"{group.label}: not analysed. {exc}")
            finally:
                report_frames(ctx, group, result)
        if not done:
            raise InsufficientData(" ".join(reasons))
        self._other_filters(ctx, suitable, result)
        result.limitations += [
            "Not yet tested on real exposures of known transits.",
            "A dip alone cannot show that a planet caused it. Eclipsing binaries, faint neighbours and imperfect "
            "correction of the atmosphere give the same signature.",
            "Radii are ratios to the star and assume that the dip is a central transit of the measured star. Limb "
            "darkening is not modelled, which changes the ratio by a few percent.",
            f"Slow changes are followed by a straight line around each dip. Dips longer than {tm.LONGEST_SHARE * 100:.0f} % of an observing "
            "stretch, or seen only in part, can be missed or measured wrongly.",
            "Only the strongest dip of each star is reported by the single-dip search.",
            "The comparison with other colours needs exposures through another filter during the same dip, or a colour camera. It has not been "
            "tried on a real transit seen with a colour camera.",
        ]
        ctx.progress(1.0, "Transit search finished")
        return result

    # ---- preparation --------------------------------------------------------------------------------------
    @staticmethod
    def _prepare(ctx: AnalysisContext, phot: PhotometrySet, labels: np.ndarray, result: EngineResult, tag: str) -> Search:
        p = ctx.params
        good = var.good_points(phot)
        used = good.any(axis=0)
        if used.sum() < TransitEngine.min_exposures:
            raise InsufficientData(f"Only {int(used.sum())} exposures gave usable brightness measurements.")
        jd = phot.jd_utc_mid
        cover = tm.coverage(jd[used])
        spans = [
            float(np.ptp(jd[used & (labels == k)])) for k in np.unique(labels[used]) if (used & (labels == k)).sum() >= tm.MIN_IN + tm.MIN_OUT
        ]
        durations = tm.duration_grid(cover.cadence_d, max(spans, default=0.0), float(p["max_duration_h"]) / 24)
        if durations.size == 0:
            step = cover.cadence_d * 1440
            raise InsufficientData(
                f"The longest unbroken stretch lasts {max(spans, default=0.0) * 24:.1f} h with one exposure every {step:.1f} min. "
                f"That is too short to hold a dip of at least {tm.MIN_IN} exposures and the normal brightness around it."
            )
        chosen = var.select_stars(phot, float(p["min_snr"]), tm.MIN_IN + tm.MIN_OUT, int(p["max_stars"]))
        n_bright = int(chosen.sum())
        measured = np.maximum(1, np.isfinite(phot.flux).sum(axis=1))
        chosen &= ((phot.flags & int(PhotFlag.SATURATED)) != 0).sum(axis=1) <= MAX_SATURATED_SHARE * measured
        n_unsaturated = int(chosen.sum())
        if said := overexposed(phot):
            ctx.warn(f"{tag}: {said}")
        # Expected limit before looking at any dip: SNR limit x error of an average over the reference duration.
        scale = lcmod.error_scale(phot)
        err = np.where(good, phot.rel_flux_err * scale[:, None], np.nan)
        # The longest boxes do not count here: averaging over them would let in stars too faint to judge a dip of usual length.
        usual = durations[: max(1, int((durations <= tm.LONG_SHARE * max(spans)).sum()))]
        ref = float(usual[np.argmin(np.abs(usual * 24 - REFERENCE_DURATION_H))])
        n_ref = max(1.0, ref / cover.cadence_d)
        expected = np.full(chosen.size, np.inf)
        some = np.flatnonzero(chosen)
        if some.size:
            expected[some] = MIN_DIP_SNR * np.nanmedian(err[some], axis=1) / math.sqrt(n_ref)
        chosen &= expected <= float(p["deepest_limit"]) / 100
        star = np.flatnonzero(chosen)
        result.notes.append(
            f"{tag}: {n_bright} stars are bright enough with enough measurements; {n_bright - n_unsaturated} were left out for "
            f"saturation and {n_unsaturated - star.size} because a dip shallower than {float(p['deepest_limit']):g} % could not be seen."
        )
        if star.size == 0:
            raise InsufficientData(
                "No star was measured precisely enough to show a dip of "
                f"{float(p['deepest_limit']):g} % or less. Longer coverage or brighter stars are needed."
            )
        t_ref = float(jd[used][0])
        w = np.where(good[star], 1.0 / np.where(good[star], err[star], 1.0) ** 2, 0.0)
        return Search(
            phot, star, jd - t_ref, t_ref, phot.rel_flux[star], w, labels, scale, durations, spans, cover
        )  # fmt: skip

    @staticmethod
    def _scan(ctx: AnalysisContext, s: Search, alpha: float, start: float, end: float) -> np.ndarray:
        """Fill in the results of the single-dip search and return the rows that pass."""
        third = (end - start) / 3

        def part(k: int, text: str):
            return lambda f: ctx.progress(start + third * (k + f), text)

        found = tm.scan(s.t, s.y, s.w, s.labels, s.durations, part(0, "Searching for single dips"))
        own = tm.red_noise(s.t, s.y, s.w, s.labels, found.dips, s.durations, part(1, "Measuring slow noise"))
        up = tm.red_noise(s.t, s.y, s.w, s.labels, found.bumps, s.durations, part(2, "Checking brightenings"))
        # A star can look quiet by luck, so its factor is never below that of a typical star of the group.
        field_beta = np.median(own, axis=0)
        s.beta = np.maximum(own, field_beta)
        s.dips = found.dips
        s.dip_snr = found.dips.snr / s.beta
        s.bump_snr = (found.bumps.snr / np.maximum(up, field_beta)).max(axis=1)
        s.trials = tm.trial_count(s.star.size, s.spans, s.durations)
        s.threshold = tm.snr_threshold(alpha, s.trials, MIN_DIP_SNR)
        s.limit = s.threshold * found.typical_sigma * s.beta
        rows = np.flatnonzero(s.dip_snr.max(axis=1) >= s.threshold)
        if rows.size:
            # Around a real dip the normal brightness looks like a brightening, so take the dip out first.
            best = s.dip_snr[rows].argmax(axis=1)
            mids, depths = s.dips.mid[rows, best], s.dips.depth[rows, best]
            box = np.abs(s.t[None, :] - mids[:, None]) <= s.durations[best][:, None] / 2
            again = tm.scan(s.t, s.y[rows] + depths[:, None] * box, s.w[rows], s.labels, s.durations)
            s.bump_snr[rows] = (again.bumps.snr / s.beta[rows]).max(axis=1)
        return rows[np.argsort(-s.dip_snr[rows].max(axis=1), kind="stable")]

    # ---- repeating dips -----------------------------------------------------------------------------------
    @staticmethod
    def _period_grid(baseline: float, duration: float, shortest: float) -> tuple[np.ndarray, bool]:
        """Periods from long to short, and whether the shortest had to be raised to limit the work.

        Between neighbours the dips drift by at most a quarter of the shortest box over the whole baseline.
        """
        if baseline <= 2 * shortest:
            return np.zeros(0), False
        ratio = 1 + duration / (4 * baseline)
        n = int(math.log(baseline / shortest) / math.log(ratio)) + 1
        return baseline / ratio ** np.arange(min(n, MAX_PERIODS)), n > MAX_PERIODS

    @staticmethod
    def _box_lengths(durations: np.ndarray, period: float) -> np.ndarray:
        """A few lengths up to a quarter of the period; longer dips mean stars that nearly touch."""
        fits = durations[durations <= 0.25 * period * (1 + 1e-9)]
        return fits[np.unique(np.linspace(0, fits.size - 1, min(MAX_BOX_LENGTHS, fits.size)).astype(int))]

    def _periodic(
        self, ctx: AnalysisContext, s: Search, alpha: float, start: float, end: float, result: EngineResult, tag: str
    ) -> dict[int, Periodic]:
        """Box least squares on the stars with the strongest single dips. {row: signal}"""
        used = (s.w > 0).any(axis=0)
        baseline = float(np.ptp(s.t[used]))
        shortest = float(ctx.params["min_period_d"])
        boxes = s.durations[s.durations <= 0.25 * shortest]
        if boxes.size == 0:
            result.notes.append(f"{tag}: no search for repeating dips, the exposures are too far apart for short periods.")
            return {}
        periods, cut = self._period_grid(baseline, float(boxes[0]), shortest)
        if periods.size == 0:
            result.notes.append(
                f"{tag}: no search for repeating dips. The observations span {baseline:.2g} d, less than two of the shortest "
                f"period ({shortest:g} d), so at most one dip per star could be seen."
            )
            return {}
        if cut:
            result.notes.append(f"{tag}: periods below {periods[-1]:.3g} d were not searched, to limit the computing time.")
        rows = np.argsort(-s.dip_snr.max(axis=1), kind="stable")[:MAX_PERIODIC_STARS]
        trials = s.star.size * float((periods / boxes[0]).sum())  # every star counts, because all could be chosen
        threshold = tm.snr_threshold(alpha, trials, MIN_DIP_SNR)
        result.notes.append(
            f"{tag}: {rows.size} stars were searched for repeating dips with {periods.size} periods from {periods[-1]:.3g} to "
            f"{periods[0]:.3g} d. The brightness level of each stretch was adjusted separately."
        )
        out: dict[int, Periodic] = {}
        bump = np.zeros(rows.size)
        n_blocks = 2 * int(rows.size) * (math.ceil(periods.size / PERIOD_BLOCK))
        step = 0
        for i, k in enumerate(rows):
            ok = s.w[k] > 0
            t, y, lab = s.t[ok], s.y[k, ok].copy(), s.labels[ok]
            for name in np.unique(lab):
                y[lab == name] -= np.median(y[lab == name]) - 1.0
            err = 1.0 / np.sqrt(s.w[k, ok])
            for sign in (1.0, -1.0):
                bls = BoxLeastSquares(t, sign * (y - 1.0), err)
                best: tuple[float, float, float, float, float] | None = None  # snr, period, mid, duration, depth
                for a in range(0, periods.size, PERIOD_BLOCK):
                    ctx.progress(start + (end - start) * step / n_blocks, "Searching for repeating dips")
                    step += 1
                    block = periods[a : a + PERIOD_BLOCK]
                    r = bls.power(
                        block, self._box_lengths(s.durations, float(block.min())), objective="snr", oversample=BLS_OVERSAMPLE
                    )
                    snr = np.asarray(r.depth_snr, dtype=float)
                    snr = np.where(np.isfinite(snr) & (np.asarray(r.depth) > 0), snr, 0.0)
                    j = int(np.argmax(snr))
                    d = int(np.argmin(np.abs(s.durations - float(r.duration[j]))))
                    value = float(snr[j]) / float(s.beta[k, d])
                    if best is None or value > best[0]:
                        best = (value, float(r.period[j]), float(r.transit_time[j]), float(r.duration[j]), float(r.depth[j]))
                if best is None or best[0] <= 0:
                    continue
                if sign < 0:
                    bump[i] = best[0]
                    continue
                value, period, mid, duration, depth = best
                if value < threshold:
                    continue
                d = int(np.argmin(np.abs(s.durations - duration)))
                signal = Periodic(
                    period, mid + s.t_ref, duration, depth, value, threshold, trials,
                    self._events(s, int(k), period, mid, duration, float(s.beta[k, d])),
                )  # fmt: skip
                if signal.supporting < 2 or signal.contradicting >= signal.supporting:
                    result.notes.append(
                        f"{tag}: star {int(s.phot.star_ids[s.star[k]])}: a period of {period:.4g} d was tried and dropped, because "
                        f"{signal.supporting} of {len(signal.events)} observed dips support it and {signal.contradicting} contradict it."
                    )
                    continue
                self._compare_events(bls, signal, mid, float(s.beta[k, d]))
                out[int(k)] = signal
        for signal in out.values():
            signal.bumps_as_strong = int((bump >= signal.snr).sum())
        return out

    @staticmethod
    def _events(s: Search, k: int, period: float, mid: float, duration: float, beta: float) -> list[Event]:
        """Measure every predicted dip on its own, wherever enough exposures cover it."""
        first = math.ceil((float(s.t[0]) - mid) / period)
        last = math.floor((float(s.t[-1]) - mid) / period)
        out = []
        for n in range(first, last + 1):
            at = mid + n * period
            if int(((np.abs(s.t - at) <= duration / 2) & (s.w[k] > 0)).sum()) < tm.MIN_IN:
                continue
            f = tm.box_at(s.t, s.y[k : k + 1], s.w[k : k + 1], s.labels, at, duration)
            if np.isfinite(f.depth[0]):
                out.append(Event(at + s.t_ref, float(f.depth[0]), float(f.sigma[0]) * beta, int(f.n_in[0])))
        return out

    @staticmethod
    def _compare_events(bls: BoxLeastSquares, signal: Periodic, mid: float, beta: float) -> None:
        """Odd against even dips, and a dip half a period later, when enough dips exist."""
        cycles = [round((e.mid - signal.mid) / signal.period) for e in signal.events]
        if sum(c % 2 == 0 for c in cycles) >= 1 and sum(c % 2 for c in cycles) >= 1:
            info = bls.compute_stats(signal.period, signal.duration, mid)
            (a, da), (b, db) = info["depth_odd"], info["depth_even"]
            spread = beta * math.hypot(float(da), float(db))
            if np.isfinite(spread) and spread > 0:
                signal.odd_even_sigma = abs(float(a) - float(b)) / spread
            c, dc = info["depth_phased"]
            if np.isfinite(c) and np.isfinite(dc) and dc > 0:
                signal.secondary_sigma = float(c) / (beta * float(dc))

    # ---- one group ----------------------------------------------------------------------------------------
    def _group(
        self, ctx: AnalysisContext, group: FrameGroup, result: EngineResult, start: float, end: float, alpha: float
    ) -> None:
        span = end - start
        phot = ctx.products.photometry(group, ctx.subprogress(start, start + 0.6 * span))
        frames = ctx.products.register(group, ctx.subprogress(start + 0.6 * span, start + 0.62 * span))
        if group.reference_id is not None and group.reference_id != phot.reference_id:
            raise InsufficientData("Stored photometry belongs to a different reference exposure. Clear the cache and retry.")
        tag = group.label
        ids = [int(i) for i in phot.exposure_ids]
        rotation = rotation_deg(stack_transforms(frames, ids, phot.reference_id))
        labels, runs, flips = segments(phot.jd_utc_mid, rotation, ctx.settings.session_gap_hours)
        s = self._prepare(ctx, phot, labels, result, tag)
        wants_periods = bool(ctx.params["search_periods"])
        share = alpha / 2 if wants_periods else alpha  # two searches share the allowed number of false alarms
        rows = self._scan(ctx, s, share, start + 0.62 * span, start + 0.78 * span)
        best = np.argsort(-np.nanmedian(np.where(s.w > 0, s.w, np.nan), axis=1), kind="stable")[: tm.SHIFT_STARS]
        level = np.where(s.w[best] > 0, s.y[best], np.nan)
        s.uneven = tm.unevenness(s.t * 1440, phot.dx, phot.dy, level / np.nanmedian(level, axis=1)[:, None])
        if s.uneven is not None and s.uneven.size >= UNEVEN_WARN and s.uneven.size > s.uneven.same_place:
            ctx.warn(
                f"{tag}: the stars moved over the sensor by about {np.nanmax(np.hypot(phot.dx - np.nanmedian(phot.dx), phot.dy - np.nanmedian(phot.dy))):.0f} px, "
                f"and their brightness changes by about {s.uneven.size:.1%} from place to place. Dips of a few times that size can come from it. "
                "Guiding that keeps the stars in place avoids that."
            )
        periodic: dict[int, Periodic] = {}
        if wants_periods:
            periodic = self._periodic(ctx, s, share, start + 0.78 * span, start + 0.9 * span, result, tag)
        order = [int(k) for k in rows] + [k for k in periodic if k not in set(rows.tolist())]
        good = var.good_points(phot)
        blurred = [k for k in order if var.follows_star_width(phot, int(s.star[k]), good[s.star[k]])]
        if blurred:
            order = [k for k in order if k not in blurred]
            places = [lcmod.raw_position(phot, phot.x_ref[s.star[k]], phot.y_ref[s.star[k]]) for k in blurred]
            result.notes.append(
                f"{tag}: {len(places)} star(s) with a dip were not reported because their brightness follows the star width "
                "(focus and seeing): " + ", ".join(f"({x:.0f}, {y:.0f})" for x, y in places[:20])
                + ("." if len(places) <= 20 else " and others.")
            )
        crowded = len(order) > max(5, 0.05 * s.star.size)
        if crowded:
            ctx.warn(
                f"{tag}: {len(order)} of {s.star.size} stars show dips. That many usually means a problem shared by the images "
                "(clouds, focus, alignment), so none is rated above low."
            )
        if len(order) > MAX_CANDIDATES:
            result.notes.append(f"{tag}: {len(order)} stars passed; only the {MAX_CANDIDATES} strongest are listed.")
        listed = order[:MAX_CANDIDATES]
        for i, k in enumerate(listed):
            ctx.progress(start + span * (0.9 + 0.09 * i / len(listed)), "Checking dips")
            cand, curve = self._candidate(ctx, group, frames, s, k, periodic.get(k), crowded)
            result.candidates.append(cand)
            result.lightcurves.append(curve)
        if phot.plane in ("R", "G", "B"):
            made = result.candidates[len(result.candidates) - len(listed) :]
            todo = [(c, int(s.star[k])) for c, k in zip(made, listed, strict=True) if c.quality != Quality.LOW][:MAX_COLOUR_CHECKS]
            for i, (cand, star) in enumerate(todo):
                part = ctx.subprogress(start + span * (0.9 + 0.09 * i / len(todo)), start + span * (0.9 + 0.09 * (i + 1) / len(todo)))
                own = colours.Box(**cand.extra["box"])
                seen = colours.other_planes(
                    phot, star, own, {int(e.id): e for e in group.exposures if e.id is not None}, stack_transforms(frames, ids, phot.reference_id),
                    labels, good[star], ctx.products.planes, lambda f, part=part: part(f, "Looking for the dip in red and blue light"),
                )  # fmt: skip
                self._apply_colours(cand, {"R": "red", "G": "green", "B": "blue"}[phot.plane], own, seen)
        # The most precise curves, so the user can judge the noise by eye.
        precise = [int(k) for k in np.argsort(s.limit[:, s.reference], kind="stable") if k not in listed]
        for k in precise[:PRECISION_CURVES]:
            curve = lcmod.make_lightcurve(phot, int(s.star[k]), group, ctx.products, frames, float(s.scale[s.star[k]]))
            curve.label = f"Precision check, no dip found: {curve.label}"
            result.lightcurves.append(annotate(curve, phot, int(s.star[k])))
        self._summarise(group, s, set(order), runs, flips, result)

    # ---- other colours ------------------------------------------------------------------------------------
    def _other_filters(self, ctx: AnalysisContext, groups: list[FrameGroup], result: EngineResult) -> None:
        """Look at every dip in the exposures of the same star through other filters at the same time."""
        by_key = {g.key: g for g in groups}
        seen: dict[int, list[colours.Seen]] = {}
        for g in groups:
            times = [float(e.jd_utc_mid) for e in g.dated if e.jd_utc_mid is not None]
            ask = []
            for n, c in enumerate(result.candidates):
                own, at = by_key.get(c.extra.get("group", "")), c.extra["box"]["mid"]
                if own is None or own is g or not g.filter or not own.filter or own.filter == g.filter or c.ra_deg is None or c.dec_deg is None:
                    continue
                if min(times) < at < max(times):
                    ask.append((n, c))
            if not ask:
                continue
            ctx.progress(0.99, f"Looking for the dips through {g.filter}")
            try:
                phot = ctx.products.photometry(g)
                frames = ctx.products.register(g)
            except InsufficientData:
                continue
            ids = [int(i) for i in phot.exposure_ids]
            labels, _, _ = segments(phot.jd_utc_mid, rotation_deg(stack_transforms(frames, ids, phot.reference_id)), ctx.settings.session_gap_hours)
            good = var.good_points(phot)
            err = np.where(good, phot.rel_flux_err * lcmod.error_scale(phot)[:, None], np.nan)
            w = np.where(good, 1.0 / np.where(good, err, 1.0) ** 2, 0.0)
            bright = nanmedian(err, axis=1)
            for n, c in ask:
                apart = np.array([arcsec_between(c.ra_deg, c.dec_deg, a, d) for a, d in zip(phot.ra, phot.dec, strict=True)])  # type: ignore[arg-type]
                near = np.flatnonzero(apart <= STAR_ARCSEC)
                own_box = colours.Box(**c.extra["box"])
                depth, e = math.nan, math.nan
                if near.size:
                    star = int(near[np.argmin(apart[near])])
                    # Faint stars say little about how well a brighter one is measured.
                    alike = np.flatnonzero(bright <= 3 * bright[star])
                    rows = np.concatenate([[star], alike[alike != star]])
                    depth, e = colours.depth_at(phot.jd_utc_mid, phot.rel_flux[rows], w[rows], labels, 0, own_box)
                seen.setdefault(n, []).append(colours.compare(own_box, g.filter, depth, e))
        for n, found in seen.items():
            c = result.candidates[n]
            self._apply_colours(c, str(c.extra.get("filter") or "this filter"), colours.Box(**c.extra["box"]), found)

    @staticmethod
    def _apply_colours(c: Candidate, own_colour: str, own: colours.Box, seen: list[colours.Seen]) -> None:
        """Another colour can lower the rating, never raise it."""
        effect, text = colours.reading(own_colour, own, seen)
        c.evidence += [Evidence(t) for t in text]
        c.extra["colours"] = {
            "effect": effect, "seen": [{"colour": s.colour, "depth": _number(s.depth), "err": _number(s.err), "verdict": s.verdict} for s in seen],
        }  # fmt: skip
        for s in seen:
            if math.isfinite(s.depth):
                c.measurements.append(Measurement(f"Dip depth in {s.colour}", s.depth * 100, "%", s.err * 100, Provenance.CALCULATED,
                                                  "The same star at the same time. The error includes slow noise."))  # fmt: skip
        if effect:
            c.follow_up = [f for f in c.follow_up if not f.startswith("Rule out an eclipsing binary: observe a dip in two filters")]
        if effect == "lower":
            c.quality = Quality.LOW
            c.quality_reasons = [r for r in c.quality_reasons if not r.startswith("Seen only once, so the rating")]
            c.quality_reasons.append(f"Lowers the rating: {text[0][0].lower()}{text[0][1:]}")
            c.alternatives.insert(0, "A bad pixel, or two stars of different colours of which one is eclipsed.")
        else:
            c.quality_reasons += text

    # ---- one candidate ------------------------------------------------------------------------------------
    @staticmethod
    def _half_depths(s: Search, star: int, mid: float, duration: float) -> tuple[float, float] | None:
        """The depth measured with two separate halves of the comparison stars."""
        phot = s.phot
        seconds = np.where(np.isfinite(phot.exptime) & (phot.exptime > 0), phot.exptime, 1.0)
        rate, rate_err = phot.flux / seconds, phot.flux_err / seconds
        present = usable(phot.flags & ~int(PhotFlag.BAD_FRAME | PhotFlag.CLOUDY), rate)
        whole = int(PhotFlag.BAD_FRAME | PhotFlag.CLOUDY | PhotFlag.NOT_REGISTERED)
        frame_ok = ~((phot.flags & whole) != 0).all(axis=0)
        good = var.good_points(phot)[star]
        depths = []
        for half in split_halves(phot.comp_weight, star):
            y, e = corrected_with(star, half, rate, rate_err, present, frame_ok)
            ok = good & np.isfinite(y) & np.isfinite(e) & (e > 0)
            w = np.where(ok, 1.0 / np.where(ok, e, 1.0) ** 2, 0.0)
            f = tm.box_at(s.t, y[None, :], w[None, :], s.labels, mid, duration)
            if not np.isfinite(f.depth[0]):
                return None
            depths.append(float(f.depth[0]))
        return depths[0], depths[1]

    @staticmethod
    def _peak_share(phot: PhotometrySet, star: int, frames: dict[int, FrameProducts]) -> tuple[float | None, bool]:
        """(the star's peak in the reference exposure as a share of full scale, whether full scale is known)."""
        ref = frames.get(phot.reference_id)
        if ref is None or not (ref.saturation_adu > 0 and math.isfinite(ref.saturation_adu)):
            return None, False
        if len(ref.sources) == 0:
            return None, True
        d = np.hypot(ref.sources["x"] - phot.x_ref[star], ref.sources["y"] - phot.y_ref[star])
        i = int(np.argmin(d))
        return (float((ref.sources["peak"][i] + ref.bkg_median) / ref.saturation_adu) if d[i] <= 2.0 else None), True

    @staticmethod
    def _edges(s: Search, near: np.ndarray, mid: float, duration: float) -> tuple[bool, bool]:
        """(a flip or break between runs at the start or end of the dip, a gap in coverage there)."""
        reach = max(duration / 4, 2 * s.cover.cadence_d)
        edges = (mid - duration / 2, mid + duration / 2)
        change = np.flatnonzero(np.diff(s.labels))
        flip = any(s.t[i] - reach <= e <= s.t[i + 1] + reach for i in change for e in edges)
        limit = max(3 * s.cover.cadence_d, duration / 5)
        t = s.t[near]
        gap = any(t[i] <= e <= t[i + 1] for i in np.flatnonzero(np.diff(t) > limit) for e in edges)
        return flip, gap

    def _candidate(
        self, ctx: AnalysisContext, group: FrameGroup, frames: dict[int, FrameProducts], s: Search, k: int,
        periodic: Periodic | None, crowded: bool,
    ) -> tuple[Candidate, LightCurve]:  # fmt: skip
        phot, star = s.phot, int(s.star[k])
        assert s.dips is not None
        d = int(s.dip_snr[k].argmax())
        single = bool(s.dip_snr[k, d] >= s.threshold)
        if single or periodic is None:
            mid, duration = float(s.dips.mid[k, d]), float(s.durations[d])
        else:
            strongest = max(periodic.events, key=lambda e: e.depth / e.err)
            mid, duration = strongest.mid - s.t_ref, periodic.duration
            d = int(np.argmin(np.abs(s.durations - duration)))
        beta = float(s.beta[k, d])
        box = tm.box_at(s.t, s.y, s.w, s.labels, mid, duration)  # every tested star at this moment
        depth, sigma = float(box.depth[k]), float(box.sigma[k]) * beta
        snr = depth / sigma

        here = s.labels[int(np.argmin(np.abs(s.t - mid)))]
        around = (s.labels == here) & (np.abs(s.t - mid) <= duration / 2 + tm.pad_for(duration))
        near = around & (s.w[k] > 0)
        err = 1.0 / np.sqrt(np.where(near, s.w[k], 1.0))
        fit = tm.fit_trapezoid(s.t[near], s.y[k, near], err[near], mid, duration, depth, beta)
        scale = float(s.scale[star])
        curve = annotate(lcmod.make_lightcurve(phot, star, group, ctx.products, frames, scale), phot, star)
        xs, ys = lcmod.raw_track(phot, star, frames)

        # -- tests
        with np.errstate(invalid="ignore"):
            others = box.depth / (box.sigma * s.beta[:, d]) >= 3
            able = 3 * box.sigma * s.beta[:, d] <= tm.AS_DEEP * depth
            as_deep = others & able & (box.depth >= tm.AS_DEEP * depth)
        able &= np.isfinite(box.depth)
        others[k] = able[k] = as_deep[k] = False
        zp = phot.zero_point[None, :]
        zp_ok = np.isfinite(zp)
        transparency = tm.box_at(s.t, zp, np.where(zp_ok, 1.0, 0.0), s.labels, mid, duration).depth[0]
        window = np.flatnonzero(near)
        nuisance: dict[str, float] = {}
        for name, series in (
            ("airmass", phot.airmass), ("star width (FWHM)", phot.fwhm), ("sky brightness", phot.sky),
            ("transparency (zero point)", phot.zero_point), ("x position on the sensor", xs),
            ("y position on the sensor", ys),
        ):  # fmt: skip
            left = tm.depth_with_term(
                s.t[window], s.y[k, window], err[window], mid, duration, np.asarray(series, float)[window]
            )
            if left is not None:
                nuisance[name] = left / depth
        uneven = None
        if s.uneven is not None:
            own = phot.rel_flux_err[star, window]
            uneven = tm.depth_on_uneven_sensor(s.t[window], s.y[k, window], own, mid, duration, phot.dx[window], phot.dy[window], s.uneven)
        flags = phot.flags[star]
        measured = np.isfinite(phot.flux[star])
        width, height = group.exposures[0].width, group.exposures[0].height
        margin = float(np.nanmax(phot.aperture_px)) * phot.scale * 3
        with np.errstate(invalid="ignore"):
            close = (xs < margin) | (ys < margin) | (xs > width - 1 - margin) | (ys > height - 1 - margin)
        flip, gap = self._edges(s, near, mid, duration)
        peak, full_scale_known = self._peak_share(phot, star, frames)
        star_facts = surroundings(phot, star, around, xs, ys, (width, height), peak, full_scale_known)
        strengths = s.dip_snr.max(axis=1)
        level = periodic.snr if periodic is not None and not single else snr
        checks = tm.Checks(
            snr=level,
            threshold=periodic.threshold if periodic is not None and not single else s.threshold,
            depth=depth,
            n_in=int(box.n_in[k]),
            n_before=int((s.t[near] < mid - duration / 2).sum()),
            n_after=int((s.t[near] > mid + duration / 2).sum()),
            events=periodic.supporting if periodic else 1,
            share_of_stretch=duration / max(float(np.ptp(s.t[s.labels == here])), duration),
            beta=beta,
            ingress=fit.ingress if fit else None,
            ingress_err=fit.ingress_err if fit else None,
            others_dipping=int(others.sum()),
            others_tested=int(np.isfinite(box.depth).sum()) - 1,
            others_able=int(able.sum()),
            others_as_deep=int(as_deep.sum()),
            transparency_drop=float(transparency) if np.isfinite(transparency) else None,
            half_depths=self._half_depths(s, star, mid, duration),
            nuisance=nuisance,
            flip_near_edge=flip,
            gap_at_edge=gap,
            blended=bool((flags[measured] & int(PhotFlag.BLENDED)).any()),
            saturated=bool((flags & int(PhotFlag.SATURATED)).any()),
            near_saturation=peak is not None and peak >= 0.8,  # linearity is doubtful above that
            near_border=bool(width and height and close.any()),
            border_px=star_facts.border_px,
            bumps_as_strong=periodic.bumps_as_strong if periodic and not single else int((s.bump_snr >= snr).sum()),
            dips_as_strong=1 if periodic and not single else max(1, int((strengths >= snr).sum())),
            odd_even_sigma=periodic.odd_even_sigma if periodic else None,
            secondary_sigma=periodic.secondary_sigma if periodic else None,
            crowded=crowded,
            without_deepest=tm.without_deepest(s.t[window], s.y[k, window], err[window], mid, duration),
            uneven=uneven,
            flicker=tm.flicker(s.t[window], s.y[k, window] - fit.model(s.t[window]), mid, duration) if fit else None,
            flicker_limit=tm.flicker_limit(int((np.abs(s.t[near] - mid) <= duration / 2).sum()), int((np.abs(s.t[near] - mid) > duration / 2).sum())),
        )
        verdict = tm.judge(checks)
        evidence = self._evidence(s, checks, single, periodic, fit)
        if checks.without_deepest is not None:
            evidence.append(Evidence(f"Without its deepest exposure, {checks.without_deepest:.0%} of the dip is left."))
        if checks.flicker is not None:
            evidence.append(Evidence(f"The scatter during the dip is {checks.flicker:.1f} times the scatter outside it."))
        if checks.uneven is not None and s.uneven is not None:
            evidence.append(Evidence(
                f"Stars here differ by about {s.uneven.size:.2%} from place to place on the sensor. Allowing for that, the depth is "
                f"{checks.uneven[0]:.2%} +/- {checks.uneven[1]:.2%}."))  # fmt: skip
        for c in var.nuisance_correlations(phot, star, near, xs, ys):
            chance = f"chance {c.p:.1e}" if np.isfinite(c.p) else "significance not measurable"
            evidence.append(Evidence(f"Around the dip, rank correlation with {c.name}: {c.rho:+.2f} ({chance}, {c.n} points)."))

        # -- times, model and numbers
        mid_jd = (fit.mid if fit else mid) + s.t_ref
        mid_bjd, offset = self._bjd(ctx, group, phot, star, mid_jd)
        limit_p = tm.period_lower_limit(s.t[s.w[k] > 0], fit.mid if fit else mid, duration)
        if fit is not None:
            grid = np.linspace(float(s.t[near].min()), float(s.t[near].max()), 200)
            curve.models.append(
                {
                    "kind": "transit",
                    "label": "Trapezoid fit",
                    "jd": [float(v) for v in grid + s.t_ref],
                    "rel_flux": [float(v) for v in fit.model(grid)],
                    "params": {
                        "mid_jd_utc": mid_jd, "duration_h": fit.duration * 24, "ingress_share": fit.ingress,
                        "depth": fit.depth, "level": fit.level, "slope_per_day": fit.slope, "chi2_red": fit.chi2_red,
                        "red_noise_factor": beta,
                    },
                    "time_system": "jd_utc",
                }
            )  # fmt: skip
        measurements = self._measurements(s, k, sigma, checks, fit, mid_jd, mid_bjd, limit_p, periodic)
        follow_up = [
            "Compare the position with known transiting planets and known eclipsing binaries (NASA Exoplanet Archive, VSX).",
            "Look at archival brightness data of this star, for example from TESS (MAST archive), for earlier dips.",
            "Rule out an eclipsing binary: observe a dip in two filters. A planet's dip has nearly the same depth in both.",
            "Look at the exposures during the dip for thin cloud, trails or a neighbouring star that fades.",
        ]
        if periodic is not None:
            reliable = periodic.supporting >= MIN_RELIABLE_EVENTS and not periodic.contradicting
            false_alarm = min(1.0, periodic.trials * float(stats.norm.sf(periodic.snr)))
            note = (
                f"{len(periodic.events)} dips at this period were observed with enough exposures; {periodic.supporting} are "
                f"significant on their own and {periodic.contradicting} contradict it."
            )
            if not reliable:
                note += " Too few for a firm period: the true one may be this value divided by a whole number."
            curve.periods.append(
                {
                    "period_d": periodic.period, "t0_jd": periodic.mid, "power": periodic.snr, "fap": false_alarm,
                    "method": "Box least squares, times in JD (UTC)", "reliable": reliable, "note": note,
                }
            )  # fmt: skip
            if reliable:
                last = float(phot.jd_utc_mid[-1])
                n0 = math.floor((last - periodic.mid) / periodic.period) + 1
                upcoming = ", ".join(f"{periodic.mid + (n0 + i) * periodic.period:.3f}" for i in range(3))
                follow_up.insert(0, f"Observe again when the period predicts the next dips: JD (UTC) {upcoming}.")
            else:
                follow_up.insert(0, "Observe the star on more nights to settle the period.")
        else:
            follow_up.insert(
                0, "Observe the star again on other nights. One dip gives no period, so the time of the next cannot be predicted."
            )

        reasons = [f"The dip is {level:.1f} times its uncertainty, slow noise included (limit {checks.threshold:.1f})."]
        if not verdict.severe and checks.events < 2:
            reasons.append("Seen only once, so the rating cannot be higher than medium.")
        elif checks.events >= 2:
            reasons.append(f"{checks.events} separate dips support it.")
        reasons += [f"Lowers the rating: {x}." for x in verdict.severe] + [f"Weakness: {x}." for x in verdict.minor]
        x, y = lcmod.raw_position(phot, phot.x_ref[star], phot.y_ref[star])
        cand = Candidate(
            category=Category.TRANSIT,
            title=f"Transit-like dip in star near ({x:.0f}, {y:.0f})",
            method=(
                "Ensemble differential aperture photometry, then a box of constant depth and a straight line in time fitted "
                f"together at every start time for {s.durations.size} box lengths from {s.durations[0] * 24:.2f} to "
                f"{s.durations[-1] * 24:.2f} h. Errors are enlarged by the time-averaging red-noise factor. Limit: "
                f"{s.threshold:.1f} times the uncertainty, for about {s.trials:.0f} independent trials (stars x start times x "
                f"lengths) and never below {MIN_DIP_SNR:g}."
                + (" Repeating dips: box least squares." if periodic is not None else "")
            ),
            quality=verdict.quality,
            quality_reasons=reasons,
            sightings=star_sightings(phot, star, xs, ys),
            dedupe_key=f"star:{group.key}:{KEY_GRID_PX * round(x / KEY_GRID_PX)}:{KEY_GRID_PX * round(y / KEY_GRID_PX)}",
            measurements=measurements,
            evidence=evidence,
            alternatives=verdict.alternatives,
            follow_up=follow_up,
            ra_deg=curve.ra_deg,
            dec_deg=curve.dec_deg,
            lightcurve_key=curve.key,
            extra={
                "group": group.key,
                "star_id": int(phot.star_ids[star]),
                "plane": phot.plane,
                "filter": phot.filter,
                "box": {"mid": mid + s.t_ref, "duration": duration, "depth": depth, "err": sigma, "beta": beta},
                "checks": transit_checks(checks, verdict.concerns, star_facts),
                "transit": {
                    "mid_jd_utc": mid_jd,
                    "mid_bjd_tdb": mid_bjd,
                    "bjd_minus_jd_d": offset,
                    "duration_d": fit.duration if fit else duration,
                    "depth": fit.depth if fit else depth,
                    # From the fit, slow noise and the spacing of the exposures included. Without a fit only the depth of
                    # the box has a real error; its start and length are steps of the search.
                    "mid_err_d": fit.mid_err if fit else None,
                    "duration_err_d": fit.duration_err if fit else None,
                    "depth_err": fit.depth_err if fit else sigma,
                    "period_d": periodic.period if periodic else None,
                    "events": [
                        {"mid_jd_utc": e.mid, "depth": e.depth, "depth_err": e.err, "exposures": e.n_in}
                        for e in (periodic.events[:MAX_LISTED_EVENTS] if periodic else [])
                    ],
                },
            },
        )
        return cand, curve

    @staticmethod
    def _bjd(
        ctx: AnalysisContext, group: FrameGroup, phot: PhotometrySet, star: int, jd: float
    ) -> tuple[float | None, float | None]:
        """(BJD_TDB of this moment, its difference from JD_UTC), from the star's position or else the field centre's."""
        ra, dec = float(phot.ra[star]), float(phot.dec[star])
        site = timing.resolve_site(group.exposures, ctx.settings)
        own = timing.to_bjd_tdb(np.array([jd]), ra, dec, site)
        if own is not None and np.isfinite(own[0]):
            return float(own[0]), float(own[0]) - jd
        ok = np.isfinite(phot.bjd_tdb)
        if not ok.any():
            return None, None
        # The correction itself changes smoothly by seconds per hour; only it is read off between exposures.
        offset = float(np.interp(jd, phot.jd_utc_mid[ok], (phot.bjd_tdb - phot.jd_utc_mid)[ok]))
        return jd + offset, offset

    @staticmethod
    def _evidence(
        s: Search, c: tm.Checks, single: bool, periodic: Periodic | None, fit: tm.TrapezoidFit | None
    ) -> list[Evidence]:
        out = [
            Evidence(
                f"Box fit: depth {c.depth:.3%} with {c.n_in} exposures inside, {c.n_before} before and {c.n_after} after it in the "
                f"same stretch. Red-noise factor {c.beta:.2f}."
            ),
            Evidence(f"At the same time {c.others_dipping} of {c.others_tested} other tested stars show a 3-sigma dip. "
                     f"{c.others_able} of them are measured well enough to show one half as deep as this; {c.others_as_deep} do."),
        ]
        if single:
            out.append(Evidence(
                f"{c.bumps_as_strong} tested stars brighten and {c.dips_as_strong} dip at least as significantly as this one. "
                "Noise makes both equally often."
            ))  # fmt: skip
        elif periodic is not None:
            out.append(Evidence(f"No single dip passes the limit of {s.threshold:.1f} alone; only their repetition does."))
        if c.transparency_drop is not None:
            out.append(Evidence(f"Change of the sky's transparency during the dip: {-c.transparency_drop:+.1%}."))
        if c.half_depths is not None:
            out.append(Evidence(
                f"Depth with two separate halves of the comparison stars: {c.half_depths[0]:.3%} and {c.half_depths[1]:.3%}."
            ))  # fmt: skip
        for name, left in c.nuisance.items():
            out.append(Evidence(f"When {name} is fitted together with the dip, {left:.0%} of the depth remains."))
        if fit is not None:
            shape = "flat-bottomed" if fit.ingress < 0.25 else "V-shaped" if fit.ingress > 0.4 else "between flat and V-shaped"
            margin = f" +/- {fit.ingress_err:.2f}" if fit.ingress_err is not None else ", not well constrained"
            out.append(Evidence(
                f"Trapezoid fit to {fit.n} exposures: {shape}, with {fit.ingress:.2f}{margin} of the duration spent fading "
                f"(0 = box, 0.5 = V); reduced chi-square {fit.chi2_red:.2f}.",
                Provenance.MODELLED,
            ))  # fmt: skip
        else:
            out.append(Evidence("A trapezoid could not be fitted, so only the box values are given."))
        if periodic is not None:
            out.append(Evidence(
                f"Period {periodic.period:.5g} d: {len(periodic.events)} dips observed, {periodic.supporting} significant alone, "
                f"{periodic.contradicting} contradicting. "
                + "; ".join(f"JD {e.mid:.3f}: {e.depth:.3%} +/- {e.err:.3%} ({e.n_in} exposures)" for e in periodic.events[:MAX_LISTED_EVENTS])
                + ".",
                Provenance.MODELLED,
            ))  # fmt: skip
            if periodic.odd_even_sigma is not None:
                out.append(Evidence(f"Odd and even dips differ in depth by {periodic.odd_even_sigma:.1f} sigma.", Provenance.MODELLED))
            if periodic.secondary_sigma is not None:
                out.append(Evidence(
                    f"Depth half a period after the dips: {periodic.secondary_sigma:+.1f} sigma.", Provenance.MODELLED
                ))  # fmt: skip
        return out

    @staticmethod
    def _measurements(
        s: Search, k: int, sigma: float, c: tm.Checks, fit: tm.TrapezoidFit | None, mid_jd: float, mid_bjd: float | None,
        limit_p: float, periodic: Periodic | None,
    ) -> list[Measurement]:  # fmt: skip
        modelled = Provenance.MODELLED
        depth, depth_err = (fit.depth, fit.depth_err) if fit else (c.depth, None)
        mid_err = fit.mid_err if fit else None
        ratio, ratio_err = tm.radius_ratio(depth, depth_err)
        out = [
            Measurement("Dip depth (box average)", c.depth * 100, "%", _number(sigma * 100), Provenance.CALCULATED,
                        "Measured directly against a straight line. The error includes slow noise."),
            Measurement("Dip significance", c.snr, "sigma", note="Slow noise included."),
            Measurement("Exposures inside the dip", c.n_in),
            Measurement("Mid-time JD (UTC)", mid_jd, "d", mid_err, modelled),
            Measurement("Mid-time BJD (TDB)", mid_bjd, "d", mid_err, modelled,
                        "" if mid_bjd is not None else "No sky position, so no barycentric time."),
        ]  # fmt: skip
        if fit is not None:
            hours_err = None if fit.duration_err is None else fit.duration_err * 24
            out += [
                Measurement("Depth (trapezoid)", fit.depth * 100, "%", None if depth_err is None else depth_err * 100, modelled),
                Measurement("Duration, first to last contact", fit.duration * 24, "h", hours_err, modelled),
                Measurement("Share of the duration spent fading", fit.ingress, "", fit.ingress_err, modelled,
                            "0 = box, 0.5 = V shape."),
            ]  # fmt: skip
        out.append(Measurement(
            "Radius ratio Rp/Rs, if the dip is a transit of the measured star", _number(ratio), "", ratio_err, modelled,
            "Square root of the depth. No limb darkening, no light from neighbours.",
        ))  # fmt: skip
        if periodic is not None:
            reliable = periodic.supporting >= MIN_RELIABLE_EVENTS and not periodic.contradicting
            name = "Period" if reliable else "Spacing of the dips (period not settled)"
            out.append(Measurement(name, periodic.period, "d", None, modelled, f"From {periodic.supporting} significant dips."))
        else:
            out.append(Measurement(
                "Period longer than about", limit_p, "d", None, Provenance.CALCULATED,
                "Only a lower limit: a shorter period would have shown a second dip in the unbroken observations. One dip "
                "gives no period.",
            ))  # fmt: skip
        out.append(Measurement("Red-noise factor", c.beta, note="How much slow noise enlarges the error of the depth."))
        out.append(Measurement(
            "Smallest dip detectable in this star", _number(s.limit[k, s.reference] * 100), "%",
            note=f"For a dip of {s.durations[s.reference] * 24:.1f} h.",
        ))  # fmt: skip
        return out

    # ---- report of the group ------------------------------------------------------------------------------
    @staticmethod
    def _summarise(
        group: FrameGroup, s: Search, found: set[int], runs: int, flips: int, result: EngineResult
    ) -> None:
        phot, tag, ref = s.phot, group.label, s.reference
        limits = s.limit[:, ref] * 100
        known = limits[np.isfinite(limits)]
        length = s.durations[ref] * 24
        result.summary += [
            Measurement(f"{tag}: hours observed", round(s.cover.hours, 2), "h", note=f"{len(s.cover.gaps)} gap(s) left out."),
            Measurement(f"{tag}: stars tested", int(s.star.size)),
            Measurement(f"{tag}: smallest detectable dip, best star", _number(known.min()) if known.size else None, "%",
                        note=f"For a dip of {length:.1f} h."),
            Measurement(f"{tag}: smallest detectable dip, typical star", _number(np.median(known)) if known.size else None, "%",
                        note=f"For a dip of {length:.1f} h."),
            Measurement(f"{tag}: transit-like dips", len(found)),
        ]  # fmt: skip
        result.notes += [f"{tag}: {t}" for t in phot.notes]
        result.notes.append(f"{tag}: {phot.time_note}")
        result.notes.append(
            f"{tag}: {s.cover.hours:.1f} h observed in {runs} run(s) with {flips} meridian flip(s), one exposure every "
            f"{s.cover.cadence_d * 1440:.1f} min, longest unbroken stretch {s.cover.longest_h:.1f} h."
        )
        for a, b in sorted(s.cover.gaps, key=lambda g: g[0] - g[1])[:5]:
            result.notes.append(f"{tag}: gap of {(b - a) * 24:.1f} h after JD (UTC) {a:.4f}.")
        result.notes.append(
            f"{tag}: dips lasting {s.durations[0] * 24:.2f} to {s.durations[-1] * 24:.2f} h could be detected. The limit was "
            f"{s.threshold:.1f} times the uncertainty for about {s.trials:.0f} independent trials."
        )
        strongest_up, strongest_down = float(s.bump_snr.max()), float(s.dip_snr.max())
        result.notes.append(
            f"{tag}: noise check on the same data: the strongest brightening reaches {strongest_up:.1f} and the strongest dip "
            f"{strongest_down:.1f} times its uncertainty; {int((s.bump_snr >= s.threshold).sum())} star(s) brighten beyond the limit."
        )
        if not found and known.size:
            result.notes.append(
                f"{tag}: no transit-like dip was found. In the typical tested star a {length:.1f} h dip of "
                f"{np.median(known):.2g} % or more would have been noticed if it fell inside the observations."
            )

        lengths = result.tables.setdefault("durations", [])
        for d, hours in enumerate(s.durations * 24):
            column = s.limit[:, d] * 100
            column = column[np.isfinite(column)]
            lengths.append(
                {
                    "group": group.key,
                    "dip_length_h": round(float(hours), 3),
                    "independent_start_times": round(tm.independent_epochs(s.spans, float(s.durations[d])), 1),
                    "limit_best_star_pct": _number(column.min()) if column.size else None,
                    "limit_typical_star_pct": _number(np.median(column)) if column.size else None,
                    "stars_reaching_1_pct": int((column <= 1.0).sum()),
                }
            )
        assert s.dips is not None
        best = s.dip_snr.argmax(axis=1)
        strength = s.dip_snr[np.arange(s.star.size), best]
        order = np.argsort(-strength, kind="stable")
        order = np.concatenate([[k for k in order if k in found], [k for k in order if k not in found]]).astype(int)
        if order.size > MAX_TABLE_ROWS:
            result.notes.append(f"{tag}: the star table shows {MAX_TABLE_ROWS} of {order.size} tested stars, strongest dips first.")
        rows: list[dict[str, Any]] = result.tables.setdefault("stars", [])
        counts = (s.w > 0).sum(axis=1)
        for k in order[:MAX_TABLE_ROWS]:
            star, d = int(s.star[k]), int(best[k])
            x, y = lcmod.raw_position(phot, phot.x_ref[star], phot.y_ref[star])
            rows.append(
                {
                    "group": group.key,
                    "star": int(phot.star_ids[star]),
                    "x": round(x, 1),
                    "y": round(y, 1),
                    "ra_deg": _number(phot.ra[star]),
                    "dec_deg": _number(phot.dec[star]),
                    "points": int(counts[k]),
                    "detection_limit_pct": _number(limits[k]),
                    "best_dip_pct": _number(s.dips.depth[k, d] * 100),
                    "best_dip_snr": _number(strength[k]),
                    "best_dip_length_h": round(float(s.durations[d]) * 24, 3),
                    "best_dip_mid_jd_utc": _number(s.dips.mid[k, d] + s.t_ref),
                    "strongest_brightening_snr": _number(s.bump_snr[k]),
                    "red_noise_factor": _number(s.beta[k, d]),
                    "candidate": "yes" if int(k) in found else "no",
                }
            )


def _number(value: Any) -> float | None:
    v = float(value)
    return v if math.isfinite(v) else None
