"""Variable-star search: which stars change brightness more than their neighbours do?"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.errors import InsufficientData
from ..core.models import (
    Candidate,
    Category,
    EngineResult,
    Evidence,
    LightCurve,
    Measurement,
    Provenance,
)
from ..imaging.types import FrameGroup, FrameProducts, PhotFlag, PhotometrySet
from ..photometry import lightcurve as lcmod
from ..photometry import variability as var
from ..photometry.explanations import (
    QUANTITY,
    Cause,
    Concerns,
    annotate,
    border_text,
    surroundings,
    variable_checks,
)
from ..photometry.measure import BLEND_FRACTION, MAX_STARS, rotation_deg, segments, stack_transforms
from ..photometry.period import PeriodResult, as_lightcurve_period, search_period
from .base import AnalysisContext, Engine, Param
from .common import report_frames, star_sightings

MAX_CANDIDATES = 50  # per group; more than this means the group has a systematic problem, not 50 variables
MAX_TABLE_ROWS = 500
CHECK_CURVES = 3  # light curves of the heaviest comparison stars, saved so the user can judge the ensemble
KEY_GRID_PX = 5  # reference positions are rounded to this, so a re-run with more frames keeps its key


class VariableStarEngine(Engine):
    key = "variable_star"
    version = "1.4"
    title = "Variable stars"
    summary = "Finds stars whose brightness changes more than that of similar stars in the same exposures."
    description = (
        "Every star is measured in every exposure with a circular aperture on the original pixels. Its brightness is "
        "divided by a weighted average of steady comparison stars, never including itself. A star is reported when it "
        "scatters clearly more than other stars of similar brightness and the changes follow a pattern in time, or are "
        "very large. Each report is then checked against ordinary causes: airmass, focus, sky brightness, clouds, "
        "position on the sensor, neighbours, saturation and the choice of comparison stars."
    )
    min_exposures = 8
    params = (
        Param("min_snr", "Faintest star to test (signal-to-noise)", 20.0,
              "Stars whose typical signal-to-noise per exposure is below this are measured but not tested.", 5.0, 500.0),
        Param("max_stars", "Most stars to test", 1000,
              "Brightest first. More stars take longer and make the detection limit stricter.", 10, MAX_STARS),
        Param("false_alarm", "False-alarm level", 0.01,
              "Average number of false candidates that pure random noise would give in the whole run. Lower is stricter.",
              1e-6, 0.5),
        Param("min_points", "Fewest measurements per star", 8,
              "Stars with fewer usable exposures than this are not tested.", 8, 1000),
        Param("search_periods", "Search for periods", True,
              "Look for a repeating pattern in each candidate when there are enough measurements."),
    )  # fmt: skip

    def run(self, ctx: AnalysisContext) -> EngineResult:
        p = ctx.params
        need = max(self.min_exposures, int(p["min_points"]))
        result = EngineResult()
        ctx.progress(0.0, "Grouping exposures")
        groups = ctx.products.groups(ctx.exposures)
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
                f"A search for variable stars needs at least {need} exposures of one field with the same camera, filter "
                f"and size, each with a valid time. The largest such group here has {most}. Stacked images do not count."
            )
        done = 0
        reasons: list[str] = []
        for i, group in enumerate(suitable):
            a, b = i / len(suitable), (i + 1) / len(suitable)
            try:
                self._group(ctx, group, result, a, b, float(p["false_alarm"]) / len(suitable))
                done += 1
            except InsufficientData as exc:
                reasons.append(f"{group.label}: {exc}")
                result.notes.append(f"{group.label}: not analysed. {exc}")
            finally:
                report_frames(ctx, group, result)
        if not done:
            raise InsufficientData(" ".join(reasons))
        result.limitations += [
            "Not yet tested on real exposures of known variable stars.",
            "Brightness is relative to comparison stars in the camera's own colour response. It is not a standard "
            "magnitude, and stars of very different colour can drift slightly with airmass. Such drifts are reported, "
            "not removed.",
            "Changes slower than the observing run, or faster than the exposure time, cannot be seen.",
            "Stars that are saturated, close to the image border or fainter than the chosen limit are not tested.",
        ]
        ctx.progress(1.0, "Variable-star search finished")
        return result

    # ---- one group ----------------------------------------------------------------------------------------
    def _group(
        self, ctx: AnalysisContext, group: FrameGroup, result: EngineResult, start: float, end: float, alpha: float
    ) -> None:
        p = ctx.params
        span = end - start
        phot = ctx.products.photometry(group, ctx.subprogress(start, start + 0.8 * span))
        frames = ctx.products.register(group, ctx.subprogress(start + 0.8 * span, start + 0.82 * span))
        if group.reference_id is not None and group.reference_id != phot.reference_id:
            raise InsufficientData("Stored photometry belongs to a different reference exposure. Clear the cache and retry.")
        ids = [int(i) for i in phot.exposure_ids]
        rotation = rotation_deg(stack_transforms(frames, ids, phot.reference_id))
        labels, runs, flips = segments(phot.jd_utc_mid, rotation, ctx.settings.session_gap_hours)

        tested = var.select_stars(phot, float(p["min_snr"]), int(p["min_points"]), int(p["max_stars"]))
        if not tested.any():
            raise InsufficientData(
                f"No star had {int(p['min_points'])} usable measurements with a signal-to-noise of {p['min_snr']:g} or more."
            )
        st = var.star_statistics(phot, tested, labels)
        decision = var.decide(st, alpha)
        good = var.good_points(phot)
        blurred = np.array([bool(c) and var.follows_star_width(phot, s, good[s]) for s, c in enumerate(decision.candidate)])
        decision.candidate &= ~blurred
        chosen = np.flatnonzero(decision.candidate)
        margin = np.where(decision.smooth, st.z_slow, st.z_excess) if decision.smooth is not None and st.z_slow is not None else st.z_excess
        chosen = chosen[np.argsort(-margin[chosen], kind="stable")]
        crowded = chosen.size > max(10, 0.05 * st.n_tested)
        if chosen.size > MAX_CANDIDATES:
            result.notes.append(
                f"{group.label}: {chosen.size} stars passed the test; only the {MAX_CANDIDATES} strongest are listed."
            )
        if crowded:
            ctx.warn(
                f"{group.label}: {chosen.size} of {st.n_tested} stars appear to vary. That many usually means a problem "
                "shared by the images (clouds, focus, alignment), so none is rated above low."
            )
        listed = chosen[:MAX_CANDIDATES]
        for k, s in enumerate(listed):
            ctx.progress(start + span * (0.82 + 0.16 * k / max(1, listed.size)), "Checking candidate stars")
            cand, curve = self._candidate(
                ctx, group, phot, frames, st, decision, labels, flips, int(s), alpha, listed.size, crowded
            )
            result.candidates.append(cand)
            result.lightcurves.append(curve)
        # The ensemble itself, so that a doubtful comparison star can be spotted by eye.
        heavy = [int(i) for i in np.argsort(-phot.comp_weight, kind="stable")[:CHECK_CURVES] if phot.comp_weight[i] > 0]
        for s in heavy:
            if s not in listed:
                curve = lcmod.make_lightcurve(phot, s, group, ctx.products, frames, float(st.scale[s]))
                curve.label = f"Comparison star: {curve.label}"
                result.lightcurves.append(annotate(curve, phot, s))
        self._summarise(group, phot, st, decision, blurred, runs, flips, result)

    def _candidate(
        self, ctx: AnalysisContext, group: FrameGroup, phot: PhotometrySet, frames: dict[int, FrameProducts],
        st: var.StarStatistics, decision: var.Decision, labels: np.ndarray, flips: int, s: int, alpha: float,
        n_candidates: int, crowded: bool,
    ) -> tuple[Candidate, LightCurve]:  # fmt: skip
        good = var.good_points(phot)[s]
        scale = float(st.scale[s])
        curve = annotate(lcmod.make_lightcurve(phot, s, group, ctx.products, frames, scale), phot, s)
        xs, ys = lcmod.raw_track(phot, s, frames)
        rel, err = phot.rel_flux[s], phot.rel_flux_err[s] * scale
        n = int(good.sum())
        correlated, strong = bool(decision.correlated[s]), bool(decision.strong[s])
        evidence: list[Evidence] = []
        alternatives: list[str] = []
        against = Concerns()
        severe, minor = against.severe, against.minor
        reasons = [
            f"Scatter is {st.chi_ratio[s] / scale:.1f} times that of stars of similar brightness "
            f"({st.z_excess[s]:.1f} sigma above them)."
        ]
        evidence.append(Evidence(
            f"Reduced chi-square {st.chi2_red[s]:.1f} about a constant brightness, from {n} measurements with errors "
            f"scaled by {scale:.2f} to match real scatter. Chance per star {st.p_excess[s]:.1e}, limit {decision.p_limit:.1e} "
            f"for {st.n_tested} stars tested."
        ))  # fmt: skip
        slow = bool(decision.smooth is not None and decision.smooth[s] and st.z_slow is not None)
        margin, chance_alone = float(st.z_excess[s]), float(st.p_excess[s])
        if slow:
            margin, chance_alone = float(st.z_slow[s]), float(st.p_slow[s])
            reasons = [
                f"Averaged over {st.block} exposures at a time, it changes {st.slow_ratio[s]:.1f} times as much as stars of similar brightness "
                f"({margin:.1f} sigma above them). In single exposures the scatter of all stars hides that."
            ]
            evidence.append(Evidence(f"Chance per star for the averages {chance_alone:.1e}, limit {decision.p_limit:.1e}."))
        if np.isfinite(st.eta[s]):
            evidence.append(Evidence(
                f"Von Neumann ratio {st.eta[s]:.2f} (2 = unrelated from one exposure to the next, smaller = smooth change)."
            ))  # fmt: skip
        if correlated:
            reasons.append("Consecutive exposures agree with each other: the change is smooth in time.")
        elif strong:
            against.add(Cause.NOISE, "the change is large but does not follow a smooth pattern at this sampling")

        # -- ordinary explanations, each tested with numbers
        correlations = var.nuisance_correlations(phot, s, good, xs, ys)
        for c in correlations:
            chance = f"chance {c.p:.1e}" if np.isfinite(c.p) else "significance not measurable, both drift slowly"
            evidence.append(Evidence(f"Rank correlation with {c.name}: {c.rho:+.2f} ({chance}, {c.n} points)."))
            if c.severity == 2:
                against.add(QUANTITY[c.name], f"brightness follows {c.name} (rank correlation {c.rho:+.2f})", severe=True)
            elif c.severity == 1:
                against.add(QUANTITY[c.name], f"the change cannot be told apart from a slow drift of {c.name} ({c.rho:+.2f})")
            if c.severity:
                alternatives.append(f"An effect of {c.name} that the comparison stars do not share.")
        split = var.split_check(phot, s, good)
        if split is None:
            against.missing(
                Cause.COMPARISON, "there are too few comparison stars to repeat the measurement with separate halves"
            )
        else:
            evidence.append(Evidence(
                f"With two separate halves of the comparison stars the scatter is {split.kept_a:.2f} and {split.kept_b:.2f} "
                f"times the original; the two versions differ by {split.disagreement:.2f} times the original scatter."
            ))  # fmt: skip
            if split.survives:
                reasons.append("The change appears with two independent sets of comparison stars.")
            else:
                against.add(
                    Cause.COMPARISON, "the change depends on which comparison stars are used", severe=True,
                    why=f"two separate halves of the comparison stars show {split.kept_a:.0%} and {split.kept_b:.0%} of the "
                    f"change, and differ from each other by {split.disagreement:.0%} of it",
                )  # fmt: skip
                alternatives.append("A comparison star that varies itself.")
        within = var.scatter_within_segments(phot.rel_flux[s, good], err[good], labels[good])
        if within is not None:
            evidence.append(Evidence(f"Scatter inside uninterrupted stretches: {within:.2f} times the noise level."))
            if within < 1.5 and st.chi_ratio[s] / scale > 1.5 * within:
                why = f"inside uninterrupted stretches the scatter is only {within:.1f} times the noise, so the change is mainly a "
                if flips:
                    against.add(
                        Cause.FLIP, "the change is mainly a step across a meridian flip or between nights", severe=True,
                        why=why + "step across a meridian flip or between nights",
                    )  # fmt: skip
                else:
                    against.add(
                        Cause.FLIP, "the change is mainly a difference between nights, which can be real or an offset",
                        why=why + "difference between nights, which can be real or an offset",
                    )  # fmt: skip
                alternatives.append("A step caused by the star landing on different pixels (flat-field error).")
        if flips and within is None:
            against.missing(Cause.FLIP, "the effect of the meridian flip could not be separated")
        flags = phot.flags[s]
        measured = np.isfinite(phot.flux[s])
        if (flags[measured] & int(PhotFlag.BLENDED)).any():
            against.add(
                Cause.BLEND, "a neighbouring star contributes light to the aperture", severe=True,
                why=f"a neighbouring star adds more than {BLEND_FRACTION:.0%} to the light in the aperture",
            )  # fmt: skip
            alternatives.append("Light from a close neighbour entering the aperture as the seeing changes.")
        if (flags & int(PhotFlag.SATURATED)).any():
            clipped = int(((flags & int(PhotFlag.SATURATED)) != 0).sum())
            against.add(
                Cause.SATURATION, "the star is saturated in some exposures", severe=True,
                why=f"the star is saturated in {clipped} of {flags.size} exposures",
            )  # fmt: skip
            alternatives.append("Saturation or a non-linear response near full scale.")
        width, height = group.exposures[0].width, group.exposures[0].height
        ref = frames.get(phot.reference_id)
        full_scale_known = ref is not None and ref.saturation_adu > 0 and bool(np.isfinite(ref.saturation_adu))
        everywhere = np.ones(flags.size, dtype=bool)
        star_facts = surroundings(phot, s, everywhere, xs, ys, (width, height), None, full_scale_known)
        margin = float(np.nanmax(phot.aperture_px)) * phot.scale * 3
        with np.errstate(invalid="ignore"):
            close = (xs < margin) | (ys < margin) | (xs > width - 1 - margin) | (ys > height - 1 - margin)
        if width and height and close.any():
            against.add(
                Cause.BORDER, "the star comes close to the image border", why=border_text(star_facts.border_px)
            )
            alternatives.append("Vignetting or a flat-field error near the image border.")
        if n < 20:
            against.add(Cause.COVERAGE, f"there are only {n} usable measurements")
        if crowded:
            against.add(
                Cause.CLOUD, "an unusually large share of the stars in these images appears to vary", severe=True
            )
        alternatives += [
            "Thin cloud or haze crossing the field unevenly.",
            "A warm pixel or flat-field error on the star's path across the sensor.",
        ]

        # -- period
        found: PeriodResult | None = None
        if ctx.params["search_periods"]:
            bjd = np.array([v if v is not None else np.nan for v in curve.bjd_tdb], dtype=float)
            has_bjd = bjd.size == rel.size and bool(np.isfinite(bjd[good]).all())
            times = bjd if has_bjd else phot.jd_utc_mid
            found = search_period(times[good], rel[good], err[good], alpha, n_candidates)
            stored = as_lightcurve_period(
                found, float(phot.jd_utc_mid[good].min()), "BJD (TDB)" if has_bjd else "JD (UTC)"
            )
            if stored is not None:
                curve.periods.append(stored)
            if found.note:
                evidence.append(Evidence(f"Period search: {found.note}", Provenance.MODELLED))

        quality = var.grade(severe, minor, margin, correlated, n)
        reasons += [f"Lowers the rating: {t}." for t in severe] + [f"Weakness: {t}." for t in minor]
        measurements = self._measurements(phot, st, curve, found, s, n, scale)
        x, y = lcmod.raw_position(phot, phot.x_ref[s], phot.y_ref[s])
        # Mostly dips and little brightening is the pattern the transit module is built to examine.
        lo, mid, hi = (float(v) for v in np.percentile(rel[good], [5, 50, 95]))
        dips = (mid - lo) > 2 * (hi - mid)
        used = phot.jd_utc_mid[good]
        checks = variable_checks(
            against, star_facts, correlations=correlations, split=split, within=within,
            runs=int(np.unique(labels[good]).size), flips=flips, n=n, hours=float(np.ptp(used)) * 24,
            chance=chance_alone, limit=decision.p_limit, fades=mid - lo, brightens=hi - mid,
        )  # fmt: skip
        cand = Candidate(
            category=Category.VARIABLE_STAR,
            title=f"Possible variable star at ({x:.0f}, {y:.0f})",
            method=(
                "Ensemble differential aperture photometry. Reported because the excess scatter over stars of similar "
                f"brightness has a chance below {decision.p_limit:.1e} per star (false-alarm level divided by the stars "
                f"tested), together with a smooth change in time (chance below {var.CORRELATION_P:g}) or a robust scatter "
                f"of at least {var.STRONG_RATIO:g} times the noise."
            ),
            quality=quality,
            quality_reasons=reasons,
            sightings=star_sightings(phot, s, xs, ys),
            dedupe_key=f"star:{group.key}:{KEY_GRID_PX * round(x / KEY_GRID_PX)}:{KEY_GRID_PX * round(y / KEY_GRID_PX)}",
            measurements=measurements,
            evidence=evidence,
            alternatives=list(dict.fromkeys(alternatives)),
            follow_up=[
                "Look the position up in the AAVSO VSX catalogue of known variable stars.",
                "Observe the field again on another night and check whether the change repeats.",
                "Repeat the measurement with a different set of comparison stars.",
                "Look at the star in the brightest and faintest exposures for clouds, trails or a nearby star.",
            ],
            ra_deg=curve.ra_deg,
            dec_deg=curve.dec_deg,
            lightcurve_key=curve.key,
            suggested_engine="transit" if dips else None,
            extra={
                "group": group.key, "star_id": int(phot.star_ids[s]), "plane": phot.plane, "filter": phot.filter,
                "checks": checks,
            },
        )
        return cand, curve

    @staticmethod
    def _measurements(
        phot: PhotometrySet, st: var.StarStatistics, curve: LightCurve, found: PeriodResult | None, s: int, n: int,
        scale: float,
    ) -> list[Measurement]:  # fmt: skip
        typical = curve.stats.get("median_error")
        spread_err = float(typical) * scale * 2**0.5 if isinstance(typical, (int, float)) else None
        out = [
            Measurement("Brightness range (5th to 95th percentile)", curve.stats.get("amplitude_5_95"),
                        "of the median brightness", spread_err, note="Includes measurement noise."),
            Measurement("The same range in magnitudes", curve.stats.get("amplitude_5_95_mag"), "mag"),
            Measurement("Scatter (robust)", curve.stats.get("rms"), "of the median brightness"),
            Measurement("Scatter expected from noise", float(phot.expected_rms[s] * scale), "of the median brightness",
                        provenance=Provenance.MODELLED, note="Noise model scaled to stars of similar brightness."),
            Measurement("Typical signal-to-noise per exposure", float(st.snr[s])),
            Measurement("Measurements used", n, note=f"{int(phot.exposure_ids.size) - n} flagged or missing."),
            Measurement("Von Neumann ratio", _number(st.eta[s])),
            Measurement("Stetson J index", _number(st.stetson_j[s])),
        ]  # fmt: skip
        if found is not None and found.period_d is not None and found.reliable:
            out.append(Measurement("Period", found.period_d, "d", found.period_err_d, Provenance.MODELLED, found.note))
        elif found is not None and found.longer_than_d is not None:
            out.append(Measurement("Period longer than about", found.longer_than_d, "d", None, Provenance.MODELLED, found.note))
        return out

    @staticmethod
    def _summarise(
        group: FrameGroup, phot: PhotometrySet, st: var.StarStatistics, d: var.Decision, blurred: np.ndarray, runs: int,
        flips: int, result: EngineResult,
    ) -> None:  # fmt: skip
        idx = np.flatnonzero(st.tested)
        floor = phot.expected_rms * st.scale
        bright = idx[np.argsort(-st.level[idx], kind="stable")][: max(1, idx.size // 10)]
        used = var.good_points(phot).any(axis=0)
        tag = group.label
        result.summary += [
            Measurement(f"{tag}: exposures used", int(used.sum()), note=f"of {used.size} with a valid time"),
            Measurement(f"{tag}: stars measured", int(phot.star_ids.size)),
            Measurement(f"{tag}: stars tested", st.n_tested),
            Measurement(f"{tag}: comparison stars", int((phot.comp_weight > 0).sum())),
            Measurement(f"{tag}: noise floor of the brightest stars", float(np.nanmedian(floor[bright])),
                        "of the median brightness", note="Typical scatter of the brightest tenth of the tested stars."),
            Measurement(f"{tag}: candidates", int(d.candidate.sum())),
        ]  # fmt: skip
        result.notes += [f"{tag}: {t}" for t in phot.notes]
        result.notes.append(f"{tag}: {phot.time_note}")
        result.notes.append(
            f"{tag}: {int(d.excess.sum())} star(s) had excess scatter; {int((d.excess & ~d.candidate & ~blurred).sum())} of them were "
            "not reported because the changes were neither smooth in time nor very large."
        )
        if blurred.any():
            places = [lcmod.raw_position(phot, phot.x_ref[s], phot.y_ref[s]) for s in np.flatnonzero(blurred)]
            result.notes.append(
                f"{tag}: {len(places)} star(s) that change were not reported because their brightness follows the star width "
                "(focus and seeing), as happens beside a nebula, a neighbour or the image border: "
                + ", ".join(f"({x:.0f}, {y:.0f})" for x, y in places[:20]) + ("." if len(places) <= 20 else " and others.")
            )
        # Colour and extinction are not corrected, so say how many stars drift with airmass.
        good = var.good_points(phot)
        found = [var.spearman("airmass", np.where(good[s], phot.rel_flux[s], np.nan), phot.airmass) for s in idx]
        tests = [c for c in found if c is not None]
        if tests:
            drifting = sum(c.severity > 0 for c in tests)
            result.notes.append(
                f"{tag}: {drifting} of {len(tests)} tested stars follow airmass (colour or extinction effects). Nothing was "
                "removed."
            )
        if runs > 1 or flips:
            result.notes.append(f"{tag}: {runs} observing run(s) and {flips} meridian flip(s) were compared without adjustment.")

        order = idx[np.lexsort((-st.z_excess[idx], ~d.candidate[idx]))][:MAX_TABLE_ROWS]
        if idx.size > order.size:
            result.notes.append(f"{tag}: the star table shows {order.size} of {idx.size} tested stars, most variable first.")
        rows: list[dict[str, Any]] = result.tables.setdefault("stars", [])
        for s in order:
            x, y = lcmod.raw_position(phot, phot.x_ref[s], phot.y_ref[s])
            rows.append(
                {
                    "group": group.key,
                    "star": int(phot.star_ids[s]),
                    "x": round(x, 1),
                    "y": round(y, 1),
                    "ra_deg": _number(phot.ra[s]),
                    "dec_deg": _number(phot.dec[s]),
                    "snr": _number(st.snr[s]),
                    "points": int(st.n[s]),
                    "rms": _number(phot.rms[s]),
                    "noise_floor": _number(floor[s]),
                    "excess_sigma": _number(st.z_excess[s]),
                    "von_neumann": _number(st.eta[s]),
                    "stetson_j": _number(st.stetson_j[s]),
                    "comparison_weight": _number(phot.comp_weight[s]),
                    "candidate": "yes" if d.candidate[s] else "no, follows star width" if blurred[s] else "no",
                }
            )


def _number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None
