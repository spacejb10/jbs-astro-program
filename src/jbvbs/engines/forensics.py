"""Camera and sharpness: the defects of the sensor, and the star size, sky and rating of every frame.

Works from the shared frame measurements, the registration and one pass over the raw pixels (``imaging/detector.py``).
Lengths and shifts are given in RAW pixels throughout.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from scipy.stats import binom, norm

from ..core import paths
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
from ..imaging import detector as det
from ..imaging.registration import apply_transform, invert
from ..imaging.sources import star_like
from ..imaging.types import FrameGroup, FrameProducts
from .base import AnalysisContext, Engine, Param
from .common import report_frames

# ---- frame quality rules ---------------------------------------------------------------------------------
# (check, poor) limits. Relative to the group's median wherever the group can define what is normal. They are
# practical choices, not statistical ones: each marks where later measurements begin to suffer.
FWHM_RATIO = (1.3, 1.7)  # 1.3 times wider spreads the light over 1.7 times the sky; 1.7 times, over 2.9 times
ELLIPTICITY_EXTRA = (0.10, 0.20)  # above the group's median ...
ELLIPTICITY_FLOOR = (0.20, 0.40)  # ... and at least this: below 0.2 elongation is hard to see
ELLIPTICITY_ALWAYS = (0.40, 0.60)  # bad whatever the rest of the group looks like
SKY_RATIO = (1.5, 3.0)  # includes the camera's offset, so the true change of the sky is larger
STARS_RATIO = (0.5, 0.2)  # below this share of the group's median star count
TRANSPARENCY = (0.7, 0.4)  # star brightness relative to the group's clear frames
GRADIENT_RATIO, GRADIENT_FLOOR_PCT = 3.0, 10.0  # three times the usual gradient and at least 10 % of the level
CLIPPED_SHARE = (1e-4, 1e-2)  # pixels at exactly the lowest value. Unclipped noise leaves a handful in millions
MIN_COMPARE = 3  # frames needed before a median says what is normal

# ---- group conditions ------------------------------------------------------------------------------------
MOVED_PX = 3.0  # least shift that separates sky from sensor, or twice the star size if that is larger
BANDING = 0.10  # row or column pattern relative to the noise of one pixel: visible after stacking ~100 frames

# ---- sensor defects --------------------------------------------------------------------------------------
HOT_SIGMA = 20.0  # hot rather than warm; the split is a naming convention
UNSTABLE_SIGMA = 7.0  # A steady pixel raised in under half of the frames has a true strength below 4 sigma, and the
# frames that pass 4 sigma then average under 5. An average of 7 or more needs a pixel that jumps.
DEFECT_FALSE = 0.01  # normal pixels expected in the whole defect map
MIN_DEFECT_FRAMES = 3
LINE_WINDOW = 51
MAX_SIGHTINGS = 50

HOT, WARM, UNSTABLE, DEAD, COLD = "hot", "warm", "unstable", "dead", "cold"
SEVERITY = ("good", "check", "poor")


# ---- arithmetic on one frame --------------------------------------------------------------------------------
def level_of(value: float, limits: tuple[float, float]) -> int:
    """0 good, 1 check, 2 poor. Limits may rise (too much is bad) or fall (too little is bad). NaN is not judged."""
    check, poor = limits
    if not math.isfinite(value):
        return 0
    if poor >= check:
        return int(value >= check) + int(value >= poor)
    return int(value <= check) + int(value <= poor)


@dataclass(slots=True, frozen=True)
class SkyShape:
    """The background map of one frame, in per cent of its level (which includes the camera's offset)."""

    gradient_pct: float  # plane: change from the darkest to the brightest corner
    direction_deg: float  # towards brighter sky, from +x towards +y (higher row numbers)
    radial_pct: float  # corners relative to the centre after removing the plane; negative = vignetting-like
    corner_pct: float  # brightest minus darkest corner as measured
    residual_pct: float  # robust scatter around plane plus radial term: nebulosity or patchy cloud


def sky_shape(mesh: np.ndarray, shape: tuple[int, int]) -> SkyShape:
    """Fit level + plane + radial term to a background map whose nodes span the frame evenly, edge to edge.

    Nodes more than 3 robust sigma off are dropped twice, so that a galaxy or nebula does not steer the plane.
    """
    nan = SkyShape(*[math.nan] * 5)
    ny, nx = mesh.shape
    h, w = shape
    if ny < 3 or nx < 3 or not np.isfinite(mesh).all():
        return nan
    v, u = np.meshgrid(np.linspace(-0.5, 0.5, ny), np.linspace(-0.5, 0.5, nx), indexing="ij")
    radius2 = ((u * w) ** 2 + (v * h) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    a = np.column_stack([np.ones(mesh.size), u.ravel(), v.ravel(), radius2.ravel() - radius2.mean()])
    z = mesh.astype(float).ravel()
    keep = np.ones(len(z), bool)
    coef = np.zeros(4)
    spread = 0.0
    for _ in range(3):
        coef = np.linalg.lstsq(a[keep], z[keep], rcond=None)[0]
        res = z - a @ coef
        spread = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
        new = np.abs(res) <= 3 * spread
        if spread <= 0 or new.sum() < 0.5 * len(z):
            break
        keep = new
    level, gx, gy, q = (float(c) for c in coef)
    if level <= 0:  # sky already subtracted: percentages would mean nothing
        return nan
    j, i = max(1, ny // 8), max(1, nx // 8)
    corners = [float(np.median(c)) for c in (mesh[:j, :i], mesh[:j, -i:], mesh[-j:, :i], mesh[-j:, -i:])]
    return SkyShape(
        gradient_pct=100 * (abs(gx) + abs(gy)) / level,
        direction_deg=math.degrees(math.atan2(gy / h, gx / w)),
        radial_pct=100 * q / level,
        corner_pct=100 * (max(corners) - min(corners)) / level,
        residual_pct=100 * spread / level,
    )


def field_offset(p: FrameProducts) -> tuple[float, float, float]:
    """(x, y) movement of the star field on the sensor relative to the reference frame at the field centre, raw px,
    and the rotation in degrees. NaN if not registered."""
    if p.transform is None:
        return math.nan, math.nan, math.nan
    cx, cy = (p.shape[1] - 1) / 2, (p.shape[0] - 1) / 2
    x, y = apply_transform(invert(p.transform), cx, cy)
    rotation = math.degrees(math.atan2(p.transform[1, 0], p.transform[0, 0]))
    return float(x - cx) * p.scale, float(y - cy) * p.scale, rotation


# ---- arithmetic on a series -----------------------------------------------------------------------------------
# ---- sensor defects ------------------------------------------------------------------------------------------------
def classify_bright(count: np.ndarray, n: int, mean_snr: np.ndarray) -> np.ndarray:
    often = count >= 0.5 * n
    return np.select(
        [often & (mean_snr >= HOT_SIGMA), ~often & (mean_snr >= UNSTABLE_SIGMA)], [HOT, UNSTABLE], default=WARM
    )


def classify_dark(count: np.ndarray, n: int, value_share: np.ndarray) -> np.ndarray:
    """``value_share`` is the pixel's value relative to its surroundings, offset included. Under half means it
    hardly responds to light.

    A pixel that is dark in under half of the frames is unstable, however weak its dips: on the first real sensor
    examined the typical level over all frames was normal and jumps up were as common
    as jumps down, which is flicker noise and not a loss of light.
    """
    often = count >= 0.5 * n
    return np.select([~often, value_share < 0.5], [UNSTABLE, DEAD], default=COLD)


def bad_lines(profiles: np.ndarray, n_lines_tested: int) -> tuple[np.ndarray, np.ndarray]:
    """(indices, height in pixel sigma) of columns or rows that differ from their surroundings in the typical frame.

    ``profiles`` is [frames, lines] in units of pixel noise. The limit allows 0.01 false lines among all lines
    tested, and a line must also stand out by BANDING, below which it does no harm.
    """
    empty = np.empty(0, int), np.empty(0)
    if len(profiles) < MIN_DEFECT_FRAMES or profiles.shape[1] < LINE_WINDOW:
        return empty
    typical = np.median(profiles, axis=0)  # stars wander over the lines, a defect stays
    if not np.isfinite(typical).all():
        return empty
    d = typical - median_filter(typical, size=LINE_WINDOW, mode="nearest")
    spread = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    limit = max(BANDING, spread * float(norm.isf(0.01 / (2 * max(1, n_lines_tested)))))
    where = np.flatnonzero(np.abs(d) > limit)
    return where, d[where]


@dataclass(slots=True)
class _Defects:
    x: np.ndarray
    y: np.ndarray
    kind: np.ndarray
    share: np.ndarray  # of the frames
    excess: np.ndarray  # mean ADU, negative for dark pixels
    snr: np.ndarray


# ---- one frame's record ----------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Row:
    exposure: Exposure
    p: FrameProducts | None
    problems: list[tuple[int, str, str]] = field(default_factory=list)  # severity, kind, text
    sky: SkyShape | None = None
    dx: float = math.nan
    dy: float = math.nan
    rotation: float = math.nan
    transparency: float = math.nan

    @property
    def fwhm(self) -> float:
        return self.p.fwhm_px * self.p.scale if self.p else math.nan

    @property
    def severity(self) -> int:
        return max((s for s, _, _ in self.problems), default=0)

    def add(self, severity: int, kind: str, text: str) -> None:
        if severity:
            self.problems.append((severity, kind, text))

    def table(self) -> dict[str, Any]:
        p = self.p

        def num(v: float | None, digits: int = 3) -> float | None:
            return None if v is None or not math.isfinite(v) else round(float(v), digits)

        return {
            "exposure_id": self.exposure.id,
            "file": self.exposure.name,
            "jd_utc_mid": self.exposure.jd_utc_mid,
            "fwhm_px": num(self.fwhm),
            "ellipticity": num(p.ellipticity) if p else None,
            "sky_adu": num(p.bkg_median, 2) if p else None,
            "sky_rms": num(p.bkg_rms, 2) if p else None,
            "n_sources": len(p.sources) if p else None,
            "saturated_px": p.n_saturated_px if p else None,
            "gradient_pct": num(self.sky.gradient_pct, 2) if self.sky else None,
            "shift_x_px": num(self.dx, 2),
            "shift_y_px": num(self.dy, 2),
            "rotation_deg": num(self.rotation, 4),
            "quality": SEVERITY[self.severity],
            "problems": "; ".join(t for _, _, t in self.problems),
        }

    def sighting(self, **values: float | int | str | None) -> Sighting:
        clean = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in values.items()}
        return Sighting(self.exposure.id or 0, None, None, self.exposure.jd_utc_mid, clean)


def _values(rows: Sequence[_Row], name: str) -> np.ndarray:
    return np.array([getattr(r, name) for r in rows], float)


def _median(v: np.ndarray) -> float:
    good = v[np.isfinite(v)]
    return float(np.median(good)) if len(good) else math.nan


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


# (title, meaning, alternatives, what to do) of problems that single frames can have
class ForensicsEngine(Engine):
    key = "forensics"
    version = "1.4"
    title = "Camera and sharpness"
    summary = "Maps the defects of the sensor and measures star size, sky and shifts of every frame."
    description = (
        "Each frame is measured for sky level and gradient, star size and shape, saturation, dimming, position and "
        "rotation, and is rated against the others of its group in the table of frames. The raw pixels of all frames from one camera are "
        "compared at fixed sensor positions: a pixel that is brighter or darker than its surroundings in frame after "
        "frame is a sensor defect, not a star. Only sensor defects are reported as findings."
    )
    min_exposures = 1
    params = (
        Param("check_pixels", "Map sensor defects", True,
              "Reads every raw pixel. Turn off if only the table of frames is wanted."),
        Param("strictness", "Strictness of frame comparison", 1.0,
              "Above 1 flags smaller differences from the group, below 1 only larger ones.", 0.5, 2.0),
    )  # fmt: skip

    def run(self, ctx: AnalysisContext) -> EngineResult:
        out = EngineResult(
            limitations=[
                "Tried on one night of one camera so far.",
                "Percentages of the sky level include the camera's offset, so true sky changes are larger.",
                "Camera firmware may already hide some defects, so the defect map can be incomplete.",
                f"Pixels within {det.EDGE} px of the border are not tested.",
            ]
        )
        single = [e for e in ctx.exposures if not e.is_stack]
        stacked = [e for e in ctx.exposures if e.is_stack]
        if stacked:
            out.notes.append(
                f"{_plural(len(stacked), 'stacked image')} skipped: stacking averages or rejects defects and mixes many frames."
            )
        if not single:
            raise InsufficientData("Camera and sharpness needs original single exposures; this selection holds only stacks.")
        ctx.progress(0.0, "Grouping exposures")
        groups = ctx.products.groups(single)
        measured: dict[int, FrameProducts] = {}
        for i, g in enumerate(groups):
            part = ctx.subprogress(0.35 * i / len(groups), 0.35 * (i + 1) / len(groups))
            if len(g.exposures) >= 2:
                try:
                    measured.update(ctx.products.register(g, part))
                except InsufficientData as exc:
                    ctx.warn(str(exc))
            else:
                measured.update(ctx.products.ensure(g.exposures, part))
        rows = {e.id: _Row(e, measured.get(e.id or -1)) for e in single}
        for g in groups:
            report_frames(ctx, g, out)
        for e in single:
            if e.id not in measured:
                why = ctx.products.failures.get(e.id or -1, "unknown problem")
                rows[e.id].add(2, "unreadable", f"not measured: {why}")
        if not measured:
            raise InsufficientData("None of the selected frames could be measured.")

        if ctx.params["check_pixels"]:
            self._pixels(ctx, single, groups, measured, rows, out)
        else:
            out.notes.append("The defect map, clipping and damaged-block checks were switched off.")
        for i, g in enumerate(groups):
            ctx.progress(0.9 + 0.1 * i / len(groups), f"Comparing frames of {g.label}")
            self._group(ctx, g, [rows[e.id] for e in g.exposures], out)

        table = [r.table() for r in rows.values()]
        for e in stacked:
            r = _Row(e, None)
            r.add(1, "stacked", "stacked image, not examined")
            table.append(r.table())
        order = {e.id: i for i, e in enumerate(ctx.exposures)}
        out.tables["frames"] = sorted(table, key=lambda t: order[t["exposure_id"]])
        out.notes.append("Star sizes and shifts are in raw pixels. Shifts are the movement of the stars on the sensor.")
        tally = [r.severity for r in rows.values()]
        out.summary = [
            Measurement("Frames examined", len(measured)),
            *[Measurement(f"Frames rated {name}", tally.count(i)) for i, name in enumerate(SEVERITY)],
            Measurement("Median star size (FWHM)", _median(_values(list(rows.values()), "fwhm")), "raw px"),
            *out.summary,
        ]
        rank = {Quality.HIGH: 0, Quality.MEDIUM: 1, Quality.LOW: 2}
        out.candidates.sort(key=lambda c: rank[Quality(c.quality)])
        return out

    # ---- raw pixels -----------------------------------------------------------------------------------------------
    def _pixels(
        self, ctx: AnalysisContext, single: list[Exposure], groups: list[FrameGroup], measured: dict[int, FrameProducts],
        rows: dict[int | None, _Row], out: EngineResult,
    ) -> None:  # fmt: skip
        sensors: dict[tuple, list[Exposure]] = {}
        for e in single:
            if e.id in measured and e.channels == 1:
                sensors.setdefault(det.sensor_key(e), []).append(e)
        cubes = sum(e.channels != 1 for e in single)
        if cubes:
            out.notes.append(f"{_plural(cubes, 'colour-converted image')} left out of the pixel checks (interpolated pixels).")
        library = det.PixelLibrary(paths.cache_dir(), ctx.settings.cache_limit_gb)
        for i, frames in enumerate(sensors.values()):
            part = ctx.subprogress(0.35 + 0.5 * i / len(sensors), 0.35 + 0.5 * (i + 0.9) / len(sensors))
            try:
                survey = library.survey(frames, measured, part, ctx.check_cancelled)
            except JbvbsError as exc:
                ctx.check_cancelled()
                ctx.warn(f"The raw pixels were not examined: {exc}")
                continue
            for eid, why in survey.failures.items():
                ctx.warn(f"{rows[eid].exposure.name}: the raw pixels were not examined ({why})")
            for e in survey.exposures:
                self._frame_pixels(rows[e.id], survey.frames[e.id or -1])
            # Done at once, so that the count maps of one camera are released before the next is examined.
            self._defects(ctx, i, survey, library, groups, measured, out)

    @staticmethod
    def _frame_pixels(r: _Row, f: det.FramePixels) -> None:
        e = r.exposure
        assert r.p is not None
        share = f.n_minimum / (e.width * e.height)
        # With noise under 1.5 digital steps the lowest value is naturally common, unless it is zero.
        if f.minimum == 0 or f.sky_sigma >= 1.5 * r.p.adu_step:
            r.add(level_of(share, CLIPPED_SHARE), "clipped",
                  f"{share:.2%} of the pixels sit at the lowest value ({f.minimum:.0f} ADU)")  # fmt: skip
        if f.flat_box is not None:
            x0, y0, x1, y1 = f.flat_box
            r.add(2, "corrupt", f"{max(f.flat_share, 1e-4):.2%} of the image has identical values, within x {x0}-{x1}, y {y0}-{y1}")
        if f.n_missing:
            r.add(1, "corrupt", f"{f.n_missing} pixels have no value")

    # ---- frames of one field ------------------------------------------------------------------------------------------
    def _group(self, ctx: AnalysisContext, g: FrameGroup, rows: list[_Row], out: EngineResult) -> None:
        good = [r for r in rows if r.p is not None]
        for r in good:
            assert r.p is not None
            r.sky = sky_shape(r.p.bkg_mesh, r.p.shape)
            if len(g.exposures) >= 2:
                r.dx, r.dy, r.rotation = field_offset(r.p)
        self._transparency(g, good)
        self._judge(good, float(ctx.params["strictness"]), len(g.exposures) >= 2)
        if len(good) < MIN_COMPARE:
            out.notes.append(f"{g.label}: {_plural(len(good), 'measured frame')}, too few to say what is normal. "
                             "Only checks within each frame were made.")  # fmt: skip

    @staticmethod
    def _transparency(g: FrameGroup, rows: list[_Row]) -> None:
        """Star brightness per second relative to the group's clear frames (their 90th percentile = 1)."""
        ref = next((r for r in rows if r.exposure.id == g.reference_id), None)
        if ref is None or ref.p is None or len(rows) < MIN_COMPARE:
            return
        b = ref.p.sources
        b = b[star_like(b, 20.0) & ~b["saturated"]]
        if len(b) < 10:
            return
        tree = cKDTree(np.column_stack([b["x"], b["y"]]))
        for r in rows:
            assert r.p is not None
            if r.p.transform is None or not r.exposure.exposure_s or not ref.exposure.exposure_s:
                continue
            if r.exposure.gain != ref.exposure.gain:  # the ADU scale differs, so brightness cannot be compared
                continue
            a = r.p.sources
            a = a[star_like(a, 20.0) & ~a["saturated"]]
            if len(a) < 10:
                continue
            distance, partner = tree.query(np.column_stack(apply_transform(r.p.transform, a["x"], a["y"])))
            near = distance <= 2.0
            if near.sum() >= 10:
                ratio = float(np.median(a["flux"][near] / b["flux"][partner[near]]))
                r.transparency = ratio * ref.exposure.exposure_s / r.exposure.exposure_s
        v = _values(rows, "transparency")
        v = v[np.isfinite(v)]
        if len(v) >= MIN_COMPARE and (top := float(np.percentile(v, 90))) > 0:
            for r in rows:
                r.transparency /= top
        else:
            for r in rows:
                r.transparency = math.nan

    @staticmethod
    def _judge(rows: list[_Row], strictness: float, registered: bool) -> None:
        """Apply the documented limits. ``strictness`` scales the allowed distance from normal, not the ratio itself."""

        def scaled(limits: tuple[float, float], normal: float = 1.0) -> tuple[float, float]:
            a, b = (normal + (v - normal) / strictness for v in limits)
            return a, b

        compare = len(rows) >= MIN_COMPARE
        fwhm, usual_e = _median(_values(rows, "fwhm")), _median(np.array([r.p.ellipticity for r in rows if r.p]))
        gradient = _median(np.array([r.sky.gradient_pct for r in rows if r.sky]))
        settings: dict[tuple, list[_Row]] = {}
        for r in rows:  # sky and star counts mean something only between equal exposures
            e = r.exposure
            settings.setdefault((round(e.exposure_s, 1) if e.exposure_s else None, e.gain, e.offset), []).append(r)
        for r in rows:
            p, e = r.p, r.exposure
            assert p is not None
            if compare and fwhm > 0:
                ratio = r.fwhm / fwhm
                r.add(level_of(ratio, scaled(FWHM_RATIO)), "focus", f"stars {ratio:.1f} times wider than usual ({r.fwhm:.1f} px)")
            grade = level_of(p.ellipticity, ELLIPTICITY_ALWAYS)
            if compare:
                extra = level_of(p.ellipticity - usual_e, scaled(ELLIPTICITY_EXTRA, 0.0))
                grade = max(grade, min(extra, level_of(p.ellipticity, ELLIPTICITY_FLOOR)))
            r.add(grade, "elongation", f"stars elongated (ellipticity {p.ellipticity:.2f})")
            same = settings[(round(e.exposure_s, 1) if e.exposure_s else None, e.gain, e.offset)]
            if len(same) >= MIN_COMPARE and e.exposure_s:
                sky = _median(np.array([q.p.bkg_median for q in same if q.p]))
                stars = _median(np.array([float(len(q.p.sources)) for q in same if q.p]))
                if sky > 0:
                    r.add(level_of(p.bkg_median / sky, scaled(SKY_RATIO)), "sky", f"sky {p.bkg_median / sky:.1f} times the usual level")
                if stars >= 20:
                    r.add(level_of(len(p.sources) / stars, scaled(STARS_RATIO)), "stars",
                          f"{len(p.sources)} stars found, usually {stars:.0f}")  # fmt: skip
            r.add(level_of(r.transparency, scaled(TRANSPARENCY)), "transparency", f"stars at {r.transparency:.0%} of their clear-sky brightness")
            if compare and r.sky and gradient > 0 and r.sky.gradient_pct > max(GRADIENT_RATIO * gradient, GRADIENT_FLOOR_PCT):
                r.add(1, "gradient", f"background changes by {r.sky.gradient_pct:.0f} % across the field, usually {gradient:.0f} %")
            if registered and p.transform is None:
                r.add(1, "alignment", p.reg_error or "could not be aligned")

    # ---- sensor defects ----------------------------------------------------------------------------------------------------
    def _defects(
        self, ctx: AnalysisContext, number: int, s: det.SensorSurvey, library: det.PixelLibrary,
        groups: list[FrameGroup], measured: dict[int, FrameProducts], out: EngineResult,
    ) -> None:  # fmt: skip
        if not s.exposures:
            return
        first = s.exposures[0]
        name = f"{first.camera or 'Unknown camera'}, {first.width}x{first.height}"
        usable = s.usable
        if len(s.exposures) < MIN_DEFECT_FRAMES:
            out.notes.append(
                f"{name}: a defect map needs at least {MIN_DEFECT_FRAMES} frames, because one frame cannot tell a "
                "defect from a cosmic-ray hit."
            )
            return
        moved = self._moved(s, groups, measured)
        n_px = s.width * s.height
        parts: list[_Defects] = []
        false = 0.0
        limits: list[str] = []
        untested: set[str] = set()  # kinds that must not be reported as zero
        for counts, frames, p, field_name in (
            (s.bright, usable, det.noise_tail(det.LOW_SIGMA), "bright"),
            (s.dark, s.exposures, float(norm.sf(det.LOW_SIGMA)), "dark"),
        ):
            n = len(frames)
            need = det.repeats_needed(n, p, n_px, DEFECT_FALSE) if n >= MIN_DEFECT_FRAMES else None
            if need is None:
                out.notes.append(f"{name}: {_plural(n, 'usable frame')} cannot separate {field_name} defects from noise.")
                untested |= {HOT, WARM, UNSTABLE} if field_name == "bright" else {DEAD, COLD}
                continue
            need = max(need, 2)
            false += n_px * float(binom.sf(need - 1, n, p))
            limits.append(f"{field_name} in {need} of {n}")
            index = np.flatnonzero(counts >= need)
            parts.append(self._measure(ctx, s, library, measured, frames, index, counts, field_name))
        if not parts:
            return
        if len(parts) == 2:  # a flickering pixel can be in both lists: count it once
            bright, dark = parts
            new = ~np.isin(dark.y * s.width + dark.x, bright.y * s.width + bright.x)
            parts[1] = _Defects(*(getattr(dark, a)[new] for a in _Defects.__slots__))
        d = _Defects(*(np.concatenate([getattr(q, a) for q in parts]) for a in _Defects.__slots__))
        rows, cols = self._lines(s)
        self._save(ctx, number, d, rows, cols, name)
        kinds = {k: int(np.count_nonzero(d.kind == k)) for k in (HOT, WARM, UNSTABLE, DEAD, COLD)}
        n_bad = len(np.unique(d.y * s.width + d.x))
        out.summary += [
            *[Measurement(f"{k.capitalize()} pixels ({name})", v) for k, v in kinds.items() if k not in untested],
            Measurement(f"Defective share of the sensor ({name})", 100 * n_bad / n_px, "%"),
            Measurement(f"Bad columns and rows ({name})", len(cols[0]) + len(rows[0])),
        ]
        out.notes.append(
            f"{name}: a pixel had to stand out by {det.LOW_SIGMA:g} sigma ({'; '.join(limits)} frames). Pure noise "
            f"would put about {false:.2g} normal pixels into the map."
        )
        out.notes.append(f"{name}: {det.gain_note(first, measured[first.id or -1])}")
        if not moved:
            out.notes.append(
                f"{name}: the field hardly moved between frames, so bright defects rest on being sharper than stars alone. "
                "Dithering would confirm them."
            )
        if len({(e.exposure_s, e.gain) for e in s.exposures}) > 1:
            out.notes.append(f"{name}: exposure times or gains differ, so some steady warm pixels may be listed as unstable.")
        n = len(s.exposures)
        common = (
            f"Raw pixels compared with their same-colour surroundings in {n} frames ({'; '.join(limits)} frames "
            f"at {det.LOW_SIGMA:g} sigma or more), allowing {DEFECT_FALSE:g} false entries among {n_px:,} pixels."
        )
        specs = (
            ("bright", (HOT, WARM), "Hot and warm pixels", "They add false light at fixed places. A star drifting over one appears to brighten.",
             ["A star, if the field did not move"] if not moved else ["Residual image of a very bright star"]),
            ("unstable", (UNSTABLE,), "Unstable pixels", "They look normal in most frames and jump to another level in some. Jumps up can imitate cosmic-ray hits, flashes or faint "
             "moving objects.",
             ["Several cosmic-ray hits on one pixel (very unlikely)", "Changed exposure settings"]),
            ("dark", (DEAD, COLD), "Dead and cold pixels", "They swallow light. A star drifting over one appears to fade, which can imitate a transit.",
             ["Dust directly on the sensor"]),
        )  # fmt: skip
        for key, members, title, meaning, others in specs:
            pick = np.flatnonzero(np.isin(d.kind, members))
            if len(pick) == 0:
                continue
            worst = pick[np.argsort(-d.snr[pick], kind="stable")][:MAX_SIGHTINGS]
            counts_text = ", ".join(f"{kinds[k]:,} {k}" for k in members)
            sightings = [
                Sighting(first.id or 0, float(d.x[i]), float(d.y[i]), first.jd_utc_mid,
                         {"kind": str(d.kind[i]), "share_of_frames": round(float(d.share[i]), 3),
                          "mean_excess_adu": round(float(d.excess[i]), 1), "strength_sigma": round(float(d.snr[i]), 1)},
                         {"type": "circle", "r": 6.0})
                for i in worst
            ]  # fmt: skip
            out.candidates.append(self._defect_candidate(
                key, number, f"{title}: {len(pick):,}", first, sightings, common, n, moved or key == "dark", meaning, others,
                [Measurement("Pixels", len(pick), "", None, Provenance.CALCULATED, counts_text),
                 Measurement("Share of the sensor", 100 * len(pick) / n_px, "%")],
                f"The {len(worst)} strongest are marked. The full map is in defects-{number + 1}.csv and .npz in this run's folder.",
            ))  # fmt: skip
        if len(rows[0]) or len(cols[0]):
            middle = ((s.width - 1) / 2, (s.height - 1) / 2)
            lines = [("column", int(i), float(v)) for i, v in zip(*cols, strict=True)]
            lines += [("row", int(i), float(v)) for i, v in zip(*rows, strict=True)]
            lines.sort(key=lambda q: -abs(q[2]))
            sightings = [
                Sighting(first.id or 0, *((float(i), middle[1]) if what == "column" else (middle[0], float(i))), first.jd_utc_mid,
                         {"line": f"{what} {i}", "height_sigma": round(v, 3)},
                         {"type": "box", "w": 3.0 if what == "column" else float(s.width),
                          "h": float(s.height) if what == "column" else 3.0})
                for what, i, v in lines[:MAX_SIGHTINGS]
            ]  # fmt: skip
            out.candidates.append(self._defect_candidate(
                "lines", number, f"Bad columns or rows: {len(lines)}", first, sightings,
                f"Median of each column and row in {n} frames against its {LINE_WINDOW} neighbours, allowing 0.01 false lines, "
                f"and at least {BANDING:g} of the pixel noise.",
                n, moved, "A line with its own level shifts the sky under every star it crosses.",
                ["A diffraction spike or satellite trail repeated in most frames (only if the field did not move)"],
                [Measurement("Columns", len(cols[0])), Measurement("Rows", len(rows[0]))],
                f"The {len(sightings)} strongest are marked.",
            ))  # fmt: skip

    @staticmethod
    def _defect_candidate(
        key: str, number: int, title: str, first: Exposure, sightings: list[Sighting], method: str, n: int, separated: bool,
        meaning: str, alternatives: list[str], measurements: list[Measurement], where: str,
    ) -> Candidate:  # fmt: skip
        reasons = [f"The same sensor positions stood out in {n} frames compared."]
        reasons.append(
            "Stars moved between frames or cannot look like this, so the sky is ruled out."
            if separated
            else "The field hardly moved, so a fixed source in the sky is not fully excluded."
        )
        quality = Quality.HIGH if n >= 10 and separated else Quality.MEDIUM if n >= 5 else Quality.LOW
        camera = "-".join(str(v) for v in det.sensor_key(first) if v)
        return Candidate(
            category=Category.SENSOR_DEFECT,
            title=title,
            method=method,
            quality=quality,
            quality_reasons=reasons,
            sightings=sightings,
            dedupe_key=f"forensics:defects-{key}:{camera}",
            measurements=measurements,
            evidence=[
                Evidence(f"Positions are raw pixels, equal in every frame; {first.name} is shown as an example."),
                Evidence(where),
                Evidence(meaning, Provenance.INTERPRETATION),
            ],
            alternatives=[*alternatives, "A setting of the camera software that changes single pixels"],
            follow_up=[
                "Subtract dark frames of equal exposure, gain and temperature, and dither between exposures.",
                "Check any candidate elsewhere in this program against these positions.",
            ],
            extra={"map": f"defects-{number + 1}.npz"},
        )

    @staticmethod
    def _moved(s: det.SensorSurvey, groups: list[FrameGroup], measured: dict[int, FrameProducts]) -> bool:
        """True if the sky moved on the sensor by clearly more than a star's width."""
        ids = {e.id for e in s.exposures}
        seen = [g for g in groups if any(e.id in ids for e in g.exposures)]
        if det.fields_differ(seen):
            return True
        size = _median(np.array([measured[i].fwhm_px * measured[i].scale for i in ids if i in measured]))
        limit = max(MOVED_PX, 2 * size) if math.isfinite(size) else 10.0
        for g in seen:  # offsets count from each group's own reference frame, so groups cannot be mixed
            points = np.array([field_offset(measured[e.id])[:2] for e in g.exposures if e.id in ids and e.id in measured])
            points = points[np.isfinite(points).all(axis=1)] if len(points) else points
            if len(points) >= 2 and float(np.hypot(*np.ptp(points, axis=0))) >= limit:
                return True
        return False

    @staticmethod
    def _measure(
        ctx: AnalysisContext, s: det.SensorSurvey, library: det.PixelLibrary, measured: dict[int, FrameProducts],
        frames: list[Exposure], index: np.ndarray, counts: np.ndarray, which: str,
    ) -> _Defects:  # fmt: skip
        """Second pass over the stored lists: average strength of the pixels already known to repeat."""
        total = np.zeros((3, len(index)))  # excess, snr, value
        for e in frames:
            ctx.check_cancelled()
            assert e.id is not None
            rows = getattr(library.lists(s, e, measured[e.id], ctx.check_cancelled), which)
            if len(index) == 0 or len(rows) == 0:
                continue
            at = np.minimum(np.searchsorted(index, rows["index"]), len(index) - 1)
            hit = index[at] == rows["index"]
            for k, name in enumerate(("excess", "snr", "value")):
                total[k, at[hit]] += rows[name][hit]  # each pixel occurs once per frame
        n_seen = counts[index].astype(float)
        excess, snr, value = total / np.maximum(n_seen, 1)
        n = len(frames)
        if which == "bright":
            kind = classify_bright(n_seen, n, snr)
        else:
            level = value + excess  # for dark pixels ``excess`` is the deficit
            kind = classify_dark(n_seen, n, np.divide(value, level, out=np.ones_like(value), where=level > 0))
            excess = -excess
        return _Defects(index % s.width, index // s.width, np.asarray(kind, "U8"), n_seen / n, excess, snr)

    @staticmethod
    def _lines(s: det.SensorSurvey) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        frames = [f for f in s.frames.values() if f.sky_sigma > 0]
        if len(frames) < MIN_DEFECT_FRAMES:
            none = np.empty(0, int), np.empty(0)
            return none, none
        n = s.width + s.height
        return (
            bad_lines(np.array([f.row_profile / f.sky_sigma for f in frames]), n),
            bad_lines(np.array([f.col_profile / f.sky_sigma for f in frames]), n),
        )

    @staticmethod
    def _save(ctx: AnalysisContext, number: int, d: _Defects, rows, cols, name: str) -> None:
        """The complete map, for use outside this program as well."""
        stem = ctx.artifact_dir / f"defects-{number + 1}"
        try:
            with open(stem.with_suffix(".npz"), "wb") as fh:
                np.savez_compressed(
                    fh, x=d.x, y=d.y, kind=d.kind, share_of_frames=d.share, mean_excess_adu=d.excess, strength_sigma=d.snr,
                    bad_rows=rows[0], bad_columns=cols[0], sensor=np.array(name),
                )  # fmt: skip
            with open(stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["type", "x", "y", "share_of_frames", "mean_excess_adu", "strength_sigma"])
                for i in range(len(d.x)):
                    w.writerow([d.kind[i], d.x[i], d.y[i], f"{d.share[i]:.3f}", f"{d.excess[i]:.1f}", f"{d.snr[i]:.1f}"])
                w.writerows(["bad column", i, "", "", "", f"{v:.3f}"] for i, v in zip(*cols, strict=True))
                w.writerows(["bad row", "", i, "", "", f"{v:.3f}"] for i, v in zip(*rows, strict=True))
        except OSError as exc:
            ctx.warn(f"The defect map could not be saved: {exc}")
