"""Discovery mode: a broad triage that points unusual behaviour at the right specialist module.

It works from measurements the shared products already hold (source lists, registration, photometry,
frame statistics), so it adds little processing. Its findings are deliberately never rated above
"medium": it says "look here", and the specialist module decides what the evidence supports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm, poisson

from ..core.errors import InsufficientData, JbvbsError
from ..core.models import (
    Candidate,
    Category,
    EngineResult,
    Evidence,
    Exposure,
    Measurement,
    Provenance,
    Quality,
    Sighting,
)
from ..imaging.registration import apply_transform
from ..imaging.residuals import KnownSky, flux_factors, seen_elsewhere
from ..imaging.types import FrameGroup, FrameProducts, PhotFlag, PhotometrySet
from ..photometry import variability as var
from .base import AnalysisContext, Engine, Param
from .common import report_frames

MAD_TO_SIGMA = 1.4826


def robust_z(values: np.ndarray, floor: float = 0.0) -> np.ndarray:
    """Deviation from the median in robust sigmas. NaN stays NaN; zero spread gives zeros.

    ``floor`` is the smallest spread considered meaningful, so that a very steady night does not turn
    trivial changes into large deviations.
    """
    v = np.asarray(values, float)
    good = np.isfinite(v)
    out = np.full(v.shape, np.nan)
    if good.sum() < 3:
        return out
    med = np.median(v[good])
    sigma = max(MAD_TO_SIGMA * np.median(np.abs(v[good] - med)), floor)
    out[good] = (v[good] - med) / sigma if sigma > 0 else 0.0
    return out


def repeats_needed(n_total: int, n_frames: int, area: float, radius: float, false_alarms: float = 0.01) -> int:
    """How many frames must show an unlisted source at one spot before chance is an unlikely cause.

    Treats unlisted detections as scattered at random over ``area``: each then has Poisson(mu)
    neighbours from the other frames within ``radius``. Never fewer than three frames.
    """
    if n_total <= 0 or n_frames < 2 or area <= 0:
        return 3
    mu = n_total * (n_frames - 1) / n_frames * math.pi * radius**2 / area
    k = 3
    while k < n_frames and n_total * poisson.sf(k - 2, mu) > false_alarms:
        k += 1
    return k


def cluster(points: np.ndarray, radius: float) -> list[np.ndarray]:
    """Greedy groups of points within ``radius`` of a dense centre, largest first."""
    if len(points) == 0:
        return []
    tree = cKDTree(points)
    # Only the counts are held for all points: every hot pixel neighbours itself in all other frames, so the full
    # neighbour lists of a long session would need gigabytes.
    count = tree.query_ball_point(points, radius, return_length=True)
    used = np.zeros(len(points), bool)
    groups = []
    for i in np.argsort(-count, kind="stable"):
        if used[i]:
            continue
        near = np.array(tree.query_ball_point(points[i], radius, return_sorted=True), int)
        members = near[~used[near]]
        used[members] = True
        groups.append(members)
    return sorted(groups, key=len, reverse=True)


@dataclass(slots=True)
class _Unlisted:
    """Detections in single frames with no counterpart in the group's combined image."""

    exposure: Exposure
    products: FrameProducts
    rows: np.ndarray  # SOURCE_DTYPE subset
    ref_xy: np.ndarray  # [n, 2] position on the sky, as reference analysis px


class DiscoveryEngine(Engine):
    key = "discovery"
    version = "1.2"
    title = "Discovery mode"
    summary = "Scans everything for behaviour worth a closer look and names the module to use next."
    description = (
        "Discovery mode compares every frame with the others taken of the same field. It looks for stars "
        "that vary more than similar stars, detections that repeat at one place in the sky but are missing "
        "from the combined image, detections fixed to the sensor while the field moves, unusually long "
        "structures, and frames whose sky, focus, star count or transparency differs from the rest. "
        "Each finding is a prompt for a specialist module, not a result in itself."
    )
    min_exposures = 1
    params = (
        Param("min_snr", "Minimum detection strength", 8.0, "Signal-to-noise a single detection needs.", 5.0, 50.0),
        Param("scatter_sigma", "Star scatter threshold", 5.0,
              "How far a star's scatter must exceed that of similarly bright stars, in robust sigmas. "
              "Raised automatically when many stars are tested.", 3.0, 20.0),
        Param("frame_sigma", "Frame outlier threshold", 5.0,
              "How far a frame's sky, focus or star count must differ from the group.", 3.0, 20.0),
        Param("elongation", "Minimum elongation", 4.0,
              "Length-to-width ratio at which a single-frame structure is reported.", 2.0, 20.0),
        Param("max_per_kind", "Most findings of each kind", 25,
              "Keeps the report readable. Anything left out is counted in the notes.", 1, 500),
    )  # fmt: skip

    def run(self, ctx: AnalysisContext) -> EngineResult:
        out = EngineResult(
            limitations=[
                "Discovery mode is a triage step. Its findings need the suggested specialist analysis.",
                "Objects that appear in one frame only are counted, not reported: most are cosmic rays, "
                "noise or hot pixels, which the cosmic-ray and forensics modules examine properly.",
                "Checks that compare frames need at least three registered frames of the same field.",
            ]
        )
        ctx.products.ensure(ctx.exposures, ctx.subprogress(0.0, 0.35))
        groups = ctx.products.groups(ctx.exposures)
        if not groups:
            raise InsufficientData("None of the selected frames could be measured.")
        measured = 0
        for i, group in enumerate(groups):
            sub = ctx.subprogress(0.35 + 0.65 * i / len(groups), 0.35 + 0.65 * (i + 1) / len(groups))
            sub(0.0, group.label)
            measured += self._group(ctx, group, out, sub)
        if measured == 0:
            raise InsufficientData("No single exposures could be measured. " + " ".join(out.notes))
        for group in groups:
            report_frames(ctx, group, out)
        out.summary = [
            Measurement("Frames examined", measured),
            Measurement("Fields compared", len(groups)),
            Measurement("Findings", len(out.candidates)),
        ]
        return out

    # ------------------------------------------------------------------------------------------
    def _group(self, ctx: AnalysisContext, group: FrameGroup, out: EngineResult, progress) -> int:
        if group.exposures[0].is_stack:
            out.notes.append(f"{group.label}: skipped, because stacking already averages away changes between frames.")
            return 0
        enough = len(group.exposures) >= 3
        if enough:
            try:
                products = ctx.products.register(group, lambda f, m="": progress(0.3 * f, m))
            except InsufficientData as exc:  # the other groups can still be examined
                ctx.warn(f"{group.label}: {exc}")
                return 0
        else:
            products = ctx.products.ensure(group.exposures, lambda f, m="": progress(0.3 * f, m))
            out.notes.append(f"{group.label}: fewer than three frames, so frames were not compared with each other.")
        if not products:
            return 0
        self._elongated(ctx, group, products, out)
        if not enough:
            return len(products)
        self._frames(ctx, group, products, out)
        ctx.check_cancelled()
        try:
            self._unlisted(ctx, group, products, out, lambda f, m="": progress(0.3 + 0.35 * f, m))
        except (JbvbsError, MemoryError) as exc:
            ctx.check_cancelled()
            ctx.warn(f"{group.label}: single-frame detections were not compared ({exc or 'not enough memory'})")
        try:
            phot = ctx.products.photometry(group, lambda f, m="": progress(0.65 + 0.35 * f, m))
        except (JbvbsError, MemoryError) as exc:
            ctx.check_cancelled()
            ctx.warn(f"{group.label}: star brightness was not compared ({exc or 'not enough memory'})")
        else:
            self._stars(ctx, group, products, phot, out)
        return len(products)

    def _keep(
        self, ctx: AnalysisContext, found: list[Candidate], what: str, group: FrameGroup, out: EngineResult,
        total: int | None = None,
    ) -> None:  # fmt: skip
        """``found`` must already be ordered strongest first; ``total`` counts those never built, if any."""
        limit = int(ctx.params["max_per_kind"])
        out.candidates += found[:limit]
        total = len(found) if total is None else total
        if total > limit:
            out.notes.append(f"{group.label}: {total - limit} weaker {what} not listed.")

    # ---- stars whose brightness scatters too much -----------------------------------------------
    def _stars(
        self, ctx: AnalysisContext, group: FrameGroup, products: dict[int, FrameProducts], phot: PhotometrySet,
        out: EngineResult,
    ) -> None:  # fmt: skip
        good = (phot.flags == PhotFlag.OK) & np.isfinite(phot.rel_flux)
        n_good = good.sum(axis=1)
        median_flux = np.full(len(phot.star_ids), np.nan)
        for i in np.flatnonzero(n_good >= 5):
            median_flux[i] = np.median(phot.flux[i, good[i]])
        use = np.flatnonzero((n_good >= 5) & (median_flux > 0) & np.isfinite(phot.rms) & (phot.rms > 0))
        if len(use) < 15:
            out.notes.append(f"{group.label}: only {len(use)} measurable stars, too few to judge unusual scatter.")
            return
        # Compare each star with the ~20 closest in brightness: the real noise floor, not a model.
        order = use[np.argsort(median_flux[use])]
        log_rms = np.log(phot.rms[order])
        excess = np.full(len(order), np.nan)
        half = 10
        for i in range(len(order)):
            lo = max(0, min(i - half, len(order) - 2 * half - 1))
            window = np.delete(np.arange(lo, min(len(order), lo + 2 * half + 1)), i - lo)
            ref = log_rms[window]
            med = np.median(ref)
            # The scatter estimate itself is uncertain by about 1/sqrt(2(n-1)).
            floor = 1 / math.sqrt(2 * (n_good[order[i]] - 1))
            excess[i] = (log_rms[i] - med) / max(MAD_TO_SIGMA * np.median(np.abs(ref - med)), floor)
        # One false alarm per hundred runs at most, given the number of stars tested.
        limit = max(float(ctx.params["scatter_sigma"]), float(norm.isf(0.01 / len(order))))
        above = np.flatnonzero(excess > limit)
        blurred = [i for i in above if var.follows_star_width(phot, int(order[i]), good[order[i]])]
        if blurred:
            out.notes.append(
                f"{group.label}: {len(blurred)} star(s) with extra scatter were set aside because their brightness follows "
                "the star width (focus and seeing)."
            )
        found = []
        ref_exp = next((e for e in group.exposures if e.id == phot.reference_id), group.exposures[0])
        strongest = sorted(np.setdiff1d(above, blurred), key=lambda i: -excess[i])
        for i in strongest[: int(ctx.params["max_per_kind"])]:
            s = order[i]
            k = (phot.scale - 1) / 2
            rx, ry = float(phot.x_ref[s] * phot.scale + k), float(phot.y_ref[s] * phot.scale + k)
            typical = float(np.exp(log_rms[i])) / float(np.exp(np.median(log_rms)))
            sightings = [
                Sighting(
                    int(phot.exposure_ids[j]),
                    *self._raw_in_frame(products, phot, s, j),
                    float(phot.jd_utc_mid[j]) if np.isfinite(phot.jd_utc_mid[j]) else None,
                    {
                        "relative_flux": float(phot.rel_flux[s, j]),
                        "relative_flux_error": float(phot.rel_flux_err[s, j]),
                    },
                )
                for j in np.flatnonzero(good[s])
            ]
            found.append(
                Candidate(
                    category=Category.ANOMALY,
                    title=f"Star near ({rx:.0f}, {ry:.0f}) varies more than similar stars",
                    method=(
                        "Robust scatter of differential photometry compared with the 20 stars closest in "
                        f"brightness; reported above {limit:.1f} robust sigma ({len(order)} stars tested)."
                    ),
                    quality=Quality.MEDIUM if n_good[s] >= 20 and excess[i] > 1.5 * limit else Quality.LOW,
                    quality_reasons=[
                        f"Scatter is {excess[i]:.1f} robust sigma above similar stars.",
                        f"Based on {int(n_good[s])} unflagged measurements.",
                        "Trends with time or airmass are not tested in this mode.",
                    ],
                    sightings=sightings,
                    dedupe_key=f"scatter:{group.key}:{round(rx / 4)}:{round(ry / 4)}",
                    measurements=[
                        Measurement("Scatter of relative flux", float(phot.rms[s]), "", None, Provenance.CALCULATED),
                        Measurement("Expected from noise model", float(phot.expected_rms[s]), "", None, Provenance.MODELLED),
                        Measurement("Scatter relative to a typical star in the field", typical, "x"),
                    ],
                    evidence=[
                        Evidence(f"Position is given in {ref_exp.name}.", Provenance.OBSERVED),
                        Evidence("The star may be genuinely variable, or badly measured.", Provenance.INTERPRETATION),
                    ],
                    alternatives=[
                        "Light from a close neighbour entering the aperture as focus changes",
                        "A hot pixel or sensor defect drifting through the star",
                        "Uneven illumination or passing cloud",
                    ],
                    follow_up=["Run Variable stars for a full light curve and tests against observing conditions."],
                    ra_deg=float(phot.ra[s]) if np.isfinite(phot.ra[s]) else None,
                    dec_deg=float(phot.dec[s]) if np.isfinite(phot.dec[s]) else None,
                    suggested_engine="variable_star",
                )
            )
        self._keep(ctx, found, "stars with extra scatter", group, out, len(strongest))

    @staticmethod
    def _raw_in_frame(products: dict[int, FrameProducts], phot: PhotometrySet, star: int, j: int):
        """RAW position of a star in one frame. ``products`` must come from register(): only those are aligned."""
        p = products.get(int(phot.exposure_ids[j]))
        if p is None or p.transform is None:
            return None, None
        x, y = apply_transform(np.linalg.inv(p.transform), phot.x_ref[star : star + 1], phot.y_ref[star : star + 1])
        rx, ry = p.to_raw(float(x[0]), float(y[0]))
        return rx, ry

    # ---- detections missing from the combined image ---------------------------------------------
    def _unlisted(self, ctx, group: FrameGroup, products: dict[int, FrameProducts], out: EngineResult, progress) -> None:
        master = ctx.products.master(group, progress)
        if len(master.sources) == 0:
            out.notes.append(f"{group.label}: no stars in the combined image, so nothing to compare with.")
            return
        listed = cKDTree(np.column_stack([master.sources["x"], master.sources["y"]]))
        fwhm = float(np.nanmedian([p.fwhm_px for p in products.values()] or [np.nan]))
        if not np.isfinite(fwhm):
            out.notes.append(f"{group.label}: star size could not be measured, so detections were not compared.")
            return
        radius = max(1.5, 0.75 * fwhm)
        h, w = master.mean.shape
        known = KnownSky.of(master)
        reference = next((e for e in group.exposures if e.id == master.reference_id), None)
        factors = flux_factors(group.exposures, products, reference) if reference and reference.id in products else {}
        diffuse = 0
        items: list[_Unlisted] = []
        for e in group.exposures:
            p = products.get(e.id or -1)
            if p is None or p.transform is None or len(p.sources) == 0:
                continue
            src = p.sources[(p.sources["snr"] >= ctx.params["min_snr"]) & ~p.sources["saturated"]]
            x, y = apply_transform(p.transform, src["x"], src["y"])
            xy = np.column_stack([x, y])
            inside = (x > 5) & (y > 5) & (x < w - 6) & (y < h - 6)
            # Skip places the combined image does not cover well.
            covered = np.zeros(len(src), bool)
            ix, iy = np.round(x[inside]).astype(int), np.round(y[inside]).astype(int)
            covered[inside] = master.count[iy, ix] >= 0.5 * master.n_frames
            near, _ = listed.query(xy) if len(xy) else (np.array([]), None)
            keep = covered & (near > 2 * radius)
            # Knots of a nebula are no listed source, but the combined image holds their light all the same.
            level = factors[e.id].value if e.id in factors else 1.0
            width = p.fwhm_px if np.isfinite(p.fwhm_px) else fwhm
            shines = known.shines(x, y, src["flux"] * level, src["flux_err"] * level, width)
            diffuse += int((keep & shines).sum())
            keep &= ~shines
            items.append(_Unlisted(e, p, src[keep], xy[keep]))
        if diffuse:
            out.notes.append(
                f"{group.label}: {diffuse} detections in single frames are not listed stars, but the combined image has "
                "their light at the same place (nebula or merged stars), so they were set aside."
            )
        total = sum(len(i.rows) for i in items)
        if total == 0 or len(items) < 3:
            return
        frame_of = np.concatenate([np.full(len(i.rows), n) for n, i in enumerate(items)])
        rows = np.concatenate([i.rows for i in items])
        sky_xy = np.concatenate([i.ref_xy for i in items])
        det_xy = np.column_stack([rows["x"], rows["y"]])
        need = repeats_needed(total, len(items), float(w * h), radius)
        out.notes.append(
            f"{group.label}: {total} detections in single frames had no counterpart in the combined image; "
            f"a position had to repeat in {need} frames to be reported."
        )
        shift = max(
            (float(np.hypot(*(i.products.transform[:2, 2] - items[0].products.transform[:2, 2]))) for i in items),
            default=0.0,
        )
        used: set[int] = set()
        repeated: dict[bool, list[np.ndarray]] = {True: [], False: []}
        # Sensor-fixed positions first: when the field moves, these cannot be objects in the sky.
        for xy, fixed in ((det_xy, True), (sky_xy, False)):
            if fixed and shift < 3 * radius:
                out.notes.append(
                    f"{group.label}: the field moved too little between frames to separate sensor defects from sky sources."
                )
                continue
            for members in cluster(xy, radius):
                members = np.array([m for m in members if m not in used])
                if len(members) == 0:
                    continue
                _, first = np.unique(frame_of[members], return_index=True)
                members = members[first]
                if len(members) < need:
                    continue
                used.update(members.tolist())
                repeated[fixed].append(members)
        # Listed separately: thousands of hot pixels repeat in every frame and would crowd out all sky positions.
        limit = int(ctx.params["max_per_kind"])
        for fixed, what in ((False, "detections repeating in the sky"), (True, "detections fixed to the sensor")):
            strongest = sorted(repeated[fixed], key=len, reverse=True)
            found = [
                self._repeat(group, items, frame_of, rows, m, fixed, need, len(items), shift >= 3 * radius)
                for m in strongest[:limit]
            ]
            self._keep(ctx, found, what, group, out, len(strongest))

    @staticmethod
    def _repeat(group, items, frame_of, rows, members, fixed, need, n_frames, separable) -> Candidate:
        sightings = []
        for m in members:
            it = items[frame_of[m]]
            rx, ry = it.products.to_raw(float(rows["x"][m]), float(rows["y"][m]))
            sightings.append(
                Sighting(
                    it.exposure.id, rx, ry, it.exposure.jd_utc_mid,
                    {"flux_adu": float(rows["flux"][m]), "snr": float(rows["snr"][m]), "fwhm_px": float(rows["fwhm"][m])},
                    {"type": "circle", "r": 8.0 * it.products.scale},
                )
            )  # fmt: skip
        x, y = sightings[0].x, sightings[0].y
        star_like = float(np.median(rows["fwhm"][members])) > 0.6 * float(
            np.nanmedian([items[f].products.fwhm_px for f in frame_of[members]])
        )
        where = "one sensor position" if fixed else "one sky position"
        reasons = [
            f"Seen in {len(members)} of {n_frames} frames at {where}; chance alignments predict fewer than {need}.",
            "Shape is similar to the stars." if star_like else "Sharper than the stars, which points to a pixel-level artefact.",
        ]
        if not fixed and not separable:
            reasons.append("The field barely moved, so a sensor defect cannot be excluded.")
        return Candidate(
            category=Category.SENSOR_DEFECT if fixed else Category.ANOMALY,
            title=(
                f"Detection fixed to the sensor near ({x:.0f}, {y:.0f})"
                if fixed
                else f"Source near ({x:.0f}, {y:.0f}) missing from the combined image"
            ),
            method=(
                "Single-frame detections were aligned to the reference frame and compared with stars in the "
                f"combined image; unlisted positions repeating in at least {need} frames are reported."
            ),
            quality=Quality.MEDIUM if star_like != fixed and (separable or fixed) else Quality.LOW,
            quality_reasons=reasons,
            sightings=sightings,
            dedupe_key=f"{'sensor' if fixed else 'repeat'}:{group.key}:{round(x / 6)}:{round(y / 6)}",
            measurements=[
                Measurement("Frames detected in", len(members)),
                Measurement("Median detection strength", float(np.median(rows["snr"][members])), "S/N"),
            ],
            evidence=[
                Evidence("Each detection is measured from the original frame named in the sightings.", Provenance.OBSERVED),
                Evidence(
                    "Behaves like a hot pixel or sensor defect." if fixed
                    else "Could be a source that was present for only part of the session.",
                    Provenance.INTERPRETATION,
                ),
            ],
            alternatives=(
                ["A dust or amplifier artefact", "Residual image left by an earlier bright star"]
                if fixed
                else [
                    "A star too faint for the combined image's detection limit",
                    "The edge of a bright star, galaxy or diffraction spike",
                    "A slow moving object",
                    "A hot pixel, if the field did not move between frames",
                ]
            ),
            follow_up=[
                "Run Image forensics for a sensor-defect map."
                if fixed
                else "Run Transient events and Moving objects, which test these explanations directly."
            ],
            suggested_engine="forensics" if fixed else "transient",
        )  # fmt: skip

    # ---- long thin structures ----------------------------------------------------------------------
    def _elongated(self, ctx, group: FrameGroup, products: dict[int, FrameProducts], out: EngineResult) -> None:
        found: list[tuple[float, Candidate]] = []
        ps = [products[e.id] for e in group.exposures if e.id in products]
        n_fixed = 0
        for e in group.exposures:
            p = products.get(e.id or -1)
            if p is None or len(p.sources) == 0:
                continue
            s = p.sources
            ratio = s["a"] / np.maximum(s["b"], 0.3)
            # If the whole frame is trailed, long stars are a tracking problem, not separate objects.
            if np.isfinite(p.ellipticity) and p.ellipticity > 0.4:
                continue
            long_enough = s["a"] > 3 * (p.fwhm_px / 2.355 if np.isfinite(p.fwhm_px) else 1.5)
            chosen = (ratio >= ctx.params["elongation"]) & (s["snr"] >= ctx.params["min_snr"]) & long_enough
            if chosen.any():
                # A galaxy or close pair is there in every frame; only what other frames lack is worth a look.
                n = next(k for k, q in enumerate(ps) if q is p)
                picks = {n - 1, n + 1, (n + len(ps) // 3) % len(ps), (n + len(ps) // 2) % len(ps)} - {n}
                fixed = seen_elsewhere(p, [ps[k] for k in sorted(picks) if 0 <= k < len(ps)])
                n_fixed += int((chosen & fixed).sum())
                chosen &= ~fixed
            for i in np.flatnonzero(chosen):
                # A uniform line of length L has an rms semi-axis of L / sqrt(12).
                half = float(s["a"][i]) * math.sqrt(12) / 2
                c, sn = math.cos(float(s["theta"][i])), math.sin(float(s["theta"][i]))
                x, y = float(s["x"][i]), float(s["y"][i])
                rx, ry = p.to_raw(x, y)
                x1, y1 = p.to_raw(x - half * c, y - half * sn)
                x2, y2 = p.to_raw(x + half * c, y + half * sn)
                length = 2 * half * p.scale
                found.append((float(s["snr"][i]), Candidate(
                    category=Category.ANOMALY,
                    title=f"Elongated structure near ({rx:.0f}, {ry:.0f})",
                    method=(f"Second moments of a detected source with length-to-width ratio of at least "
                            f"{ctx.params['elongation']:g} in a frame whose stars are not trailed."),
                    quality=Quality.LOW,
                    quality_reasons=["Based on the shape in one frame only.", "Not yet tested as a line."],
                    sightings=[Sighting(e.id or 0, rx, ry, e.jd_utc_mid, {"length_px": length, "elongation": float(ratio[i])},
                                        {"type": "line", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": 3})],
                    dedupe_key=f"long:{e.content_id[:12]}:{round(rx / 8)}:{round(ry / 8)}",
                    measurements=[Measurement("Approximate length", length, "px", None, Provenance.CALCULATED,
                                              "Assumes even brightness along the structure"),
                                  Measurement("Length-to-width ratio", float(ratio[i]))],
                    evidence=[Evidence(f"Stars in this frame have a median ellipticity of {p.ellipticity:.2f}.")],
                    alternatives=["An edge-on galaxy or nebula filament (would be present in every frame)",
                                  "Two or more blended stars", "A diffraction spike or reflection",
                                  "A long cosmic-ray track"],
                    follow_up=["Run Satellite trails for line fitting and comparison with neighbouring frames."],
                    suggested_engine="satellite",
                )))  # fmt: skip
        found.sort(key=lambda t: -t[0])
        self._keep(ctx, [c for _, c in found], "elongated structures", group, out)
        if n_fixed:
            out.notes.append(
                f"{group.label}: {n_fixed} elongated detections also present in other frames were taken for galaxies, "
                "nebulae or blended stars and not listed."
            )

    # ---- frames unlike the others -------------------------------------------------------------------
    def _frames(self, ctx, group: FrameGroup, products: dict[int, FrameProducts], out: EngineResult) -> None:
        exposures = [e for e in group.exposures if e.id in products]
        if len(exposures) < 5:
            out.notes.append(f"{group.label}: fewer than five frames, so unusual frames were not judged.")
            return
        ps = [products[e.id] for e in exposures if e.id is not None]
        times = np.array([e.exposure_s or np.nan for e in exposures])
        same_length = np.nanmax(times) - np.nanmin(times) < 0.01 * np.nanmax(times) if np.isfinite(times).all() else False
        # (label, values, unit, smallest spread that matters relative to the median)
        checks = [
            ("star size", np.array([p.fwhm_px for p in ps]), "px", 0.05),
            ("star elongation", np.array([p.ellipticity for p in ps]), "", None),
        ]
        if same_length:
            checks += [
                ("sky brightness", np.array([p.bkg_median for p in ps]), "ADU", 0.02),
                ("star count", np.array([float(len(p.sources)) for p in ps]), "", 0.10),
            ]
        else:
            out.notes.append(f"{group.label}: exposure times differ or are missing, so sky and star counts were not compared.")
        limit = float(ctx.params["frame_sigma"])
        reasons: dict[int, list[tuple[str, float, str, float]]] = {}
        for label, values, unit, rel in checks:
            med = float(np.nanmedian(values)) if np.isfinite(values).any() else float("nan")
            floor = 0.03 if rel is None else abs(med) * rel
            for i, z in enumerate(robust_z(values, floor)):
                if np.isfinite(z) and abs(z) > limit:
                    reasons.setdefault(i, []).append((label, float(values[i]), unit, float(z)))
        for i, p in enumerate(ps):
            if p.reg_error:
                reasons.setdefault(i, [])
        found = []
        for i, why in reasons.items():
            e, p = exposures[i], ps[i]
            text = [f"{label} is {v:.4g} {unit}".strip() + f" ({z:+.1f} robust sigma)" for label, v, unit, z in why]
            if p.reg_error:
                text.append(f"could not be aligned: {p.reg_error}")
            worst = max((abs(z) for *_, z in why), default=limit)
            found.append((worst, Candidate(
                category=Category.IMAGE_QUALITY,
                title=f"Frame differs from the rest: {e.name}",
                method=f"Frame statistics compared with the group median; reported beyond {limit:g} robust sigma.",
                quality=Quality.MEDIUM if len(text) >= 2 else Quality.LOW,
                quality_reasons=[f"{len(text)} unusual propert{'y' if len(text) == 1 else 'ies'} among {len(exposures)} frames."],
                sightings=[Sighting(e.id or 0, None, None, e.jd_utc_mid)],
                dedupe_key=f"frame:{e.content_id[:16]}",
                measurements=[Measurement(label.capitalize(), v, unit) for label, v, unit, _ in why],
                evidence=[Evidence(t[0].upper() + t[1:] + ".") for t in text],
                alternatives=["Cloud or haze", "Moonlight, twilight or a passing light", "Wind or guiding error",
                              "Focus drift", "The mount was slewing or had just flipped"],
                follow_up=["Inspect the frame, then exclude it from analysis if it is unusable."],
                suggested_engine="forensics",
            )))  # fmt: skip
        found.sort(key=lambda t: -t[0])
        self._keep(ctx, [c for _, c in found], "unusual frames", group, out)
