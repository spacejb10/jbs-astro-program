"""Image forensics: what is wrong with the sensor, the frames and the session, before any science is done.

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
from scipy.stats import binom, kendalltau, norm, theilslopes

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
from ..imaging.sources import clean_stars, star_like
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
MIN_TREND = 8  # frames in one uninterrupted run
TREND_P = 1e-3  # Kendall rank test; strict because neighbouring frames are not independent
FOCUS_CHANGE = 0.10  # share of the median star size
DRIFT_PX = 10.0
JUMP_PX, JUMP_FACTOR = 30.0, 10.0  # a step this long and this many times the usual step
ROTATION_PX = 2.0  # movement of the corners caused by field rotation
MOVED_PX = 3.0  # least shift that separates sky from sensor, or twice the star size if that is larger
TRAIL_ELLIPTICITY, PATTERN_SIGMA = 0.10, 5.0  # common elongation that counts, and its significance
FIELD_SHAPE = 0.05  # elongation tied to the direction of the field centre
FIELD_FWHM = 0.20  # star size difference between corners, or corners and centre
BANDING = 0.10  # row or column pattern relative to the noise of one pixel: visible after stacking ~100 frames
SATURATED_PIXELS, SATURATED_STARS = 1e-3, 0.02
TEMPERATURE_SPREAD = 2.0  # C. Dark current doubles about every 6 C, so 2 C changes it by a quarter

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


@dataclass(slots=True, frozen=True)
class StarPattern:
    uniform: float  # strength of the elongation all stars share
    angle_deg: float  # its direction, 0..180 from +x towards +y
    radial: float  # what is left: > 0 stars point at the field centre, < 0 they lie around it
    error: float  # 1 sigma of either number
    n: int


def star_pattern(x: np.ndarray, y: np.ndarray, ellipticity: np.ndarray, theta: np.ndarray, centre: tuple[float, float]) -> StarPattern:
    """Split star elongation into a common part (tracking, wind) and a part tied to the field centre (optics).

    An axis repeats every 180 degrees, so directions are averaged with doubled angles.
    """
    n = len(x)
    if n < 10:
        return StarPattern(math.nan, math.nan, math.nan, math.nan, n)
    e = ellipticity * np.exp(2j * theta)
    mean = complex(e.mean())
    rest = e - mean
    phi = np.arctan2(y - centre[1], x - centre[0])
    radial = float(np.mean((rest * np.exp(-2j * phi)).real))
    error = float(np.sqrt(np.mean(np.abs(rest) ** 2) / 2 / n))
    return StarPattern(abs(mean), math.degrees(np.angle(mean)) / 2 % 180, radial, error, n)


def corner_sizes(x: np.ndarray, y: np.ndarray, fwhm: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Median star size at the centre, then top left, top right, bottom left, bottom right ("top" = row 0)."""
    h, w = shape
    u, v = x / w - 0.5, y / h - 0.5
    masks = [(np.abs(u) < 0.2) & (np.abs(v) < 0.2)]
    masks += [(a * u > 0.25) & (b * v > 0.25) for b in (-1, 1) for a in (-1, 1)]
    return np.array([np.median(fwhm[m]) if m.sum() >= 5 else np.nan for m in masks])


def banding(profile: np.ndarray, sigma: float, n_averaged: int) -> float:
    """Extra line-to-line scatter of row (or column) medians, in units of the noise of one pixel.

    The median of n noisy pixels itself scatters by 1.2533 sigma / sqrt(n); only the excess is a pattern.
    """
    if not sigma > 0 or len(profile) < LINE_WINDOW or not np.isfinite(profile).all():
        return math.nan
    d = profile - median_filter(profile, size=LINE_WINDOW, mode="nearest")
    seen = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    expected = 1.2533 * sigma / math.sqrt(max(1, n_averaged))
    return math.sqrt(max(0.0, seen**2 - expected**2)) / sigma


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
def runs_between_gaps(jd: np.ndarray, gap_hours: float) -> list[np.ndarray]:
    """Indices of stretches of time-ordered frames without a break longer than ``gap_hours``."""
    if len(jd) == 0:
        return []
    return np.split(np.arange(len(jd)), np.flatnonzero(np.diff(jd) * 24 > gap_hours) + 1)


def trend(hours: np.ndarray, values: np.ndarray) -> tuple[float, float, float] | None:
    """(slope per hour, change over the run, chance of such an ordering without a trend). None if too few points.

    Theil-Sen slope and Kendall's rank test: a few bad frames do not matter and no noise model is assumed.
    """
    ok = np.isfinite(hours) & np.isfinite(values)
    t, v = hours[ok], values[ok]
    if len(t) < MIN_TREND or np.ptp(t) <= 0:
        return None
    if np.ptp(v) == 0:
        return 0.0, 0.0, 1.0
    slope = float(theilslopes(v, t)[0])
    return slope, slope * float(np.ptp(t)), float(kendalltau(t, v)[1])


def cadence_gaps(jd: np.ndarray, exposure_s: np.ndarray) -> list[tuple[int, float]]:
    """(index of the frame before the gap, minutes lost). A gap is three times the usual spacing and at least two
    minutes longer than it: dithering, focusing and plate solving normally fit in that."""
    if len(jd) < 5:
        return []
    spacing = np.diff(jd) * 1440
    usual = float(np.median(spacing))
    # Longer exposures later in the session are not a gap.
    usual_here = np.maximum(usual, np.nan_to_num(exposure_s[1:]) / 60)
    return [(int(i), float(spacing[i] - usual)) for i in np.flatnonzero((spacing > 3 * usual_here) & (spacing > usual + 2))]


def jumps(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Indices of frames that landed far from the one before, compared with the usual step (dithering included)."""
    step = np.hypot(np.diff(x), np.diff(y))
    known = step[np.isfinite(step)]
    if len(known) < 4:
        return np.empty(0, int)
    limit = max(JUMP_PX, JUMP_FACTOR * float(np.median(known)))
    with np.errstate(invalid="ignore"):
        return np.flatnonzero(step > limit) + 1


def duplicates(products: Sequence[FrameProducts]) -> list[list[int]]:
    """Exposure ids of frames whose measurements agree to the last digit, which noise never allows."""
    seen: dict[tuple, list[int]] = {}
    for p in products:
        head = tuple(float(v) for v in p.sources["flux"][:5])
        if len(head) == 5:
            seen.setdefault((p.bkg_median, p.bkg_rms, len(p.sources), head), []).append(p.exposure_id)
    return [ids for ids in seen.values() if len(ids) > 1]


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
    pattern: StarPattern | None = None
    corners: np.ndarray | None = None
    row_band: float = math.nan
    col_band: float = math.nan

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
_FRAME_KINDS: dict[str, tuple[str, str, list[str], str]] = {
    "focus": ("Stars are unusually wide in {n}", "Light is spread over more sky, so faint objects are lost and star brightness is less exact.",
              ["Poor focus", "Turbulent air", "Dew on the optics", "Low altitude"], "Leave these frames out of stacks; keep them for time series only if brightness stays steady."),
    "elongation": ("Stars are elongated in {n}", "Stretched stars are harder to measure and can imitate moving objects or trails.",
                   ["Wind or a bump", "Guiding or tracking error", "Cable drag"], "Leave the worst frames out."),
    "sky": ("The sky is unusually bright in {n}", "A bright sky adds noise and hides faint objects.",
            ["Twilight", "Moonlight", "Thin cloud lit from below", "A passing light"], "Check the time against twilight and moonrise; leave the brightest frames out."),
    "stars": ("Few stars were found in {n}", "Something dimmed or blurred the stars.",
              ["Cloud or haze", "Dew", "Poor focus", "Something in front of the telescope"], "Look at the frames and leave out those that are clouded."),
    "transparency": ("Stars are dimmed in {n}", "Cloud or haze absorbed light. Differential photometry corrects even dimming, but not patchy cloud.",
                     ["Cloud or haze", "Dew", "Low altitude", "A changed exposure setting that was not recorded"], "Do not trust brightness dips that fall in these frames."),
    "gradient": ("The background is unusually uneven in {n}", "A strong gradient shifts faint measurements across the field.",
                 ["Moonlight or a street lamp", "Twilight", "Thin cloud"], "Leave these frames out of stacks of faint objects."),
    "alignment": ("{n} could not be aligned", "These frames cannot be compared with the others star by star.",
                  ["Cloud", "Strong trailing", "The telescope pointed elsewhere"], "Inspect them; they take no part in comparisons."),
    "clipped": ("The darkest pixels are cut off in {n}", "Values below the limit were lost, so sky level and noise are wrong.",
                ["Camera offset set too low", "Processing that subtracted too much"], "Raise the camera's offset in later sessions; do not use these frames for exact photometry."),
    "corrupt": ("Blocks of identical or missing values in {n}", "Real sky always has noise, so part of the picture is missing or damaged.",
                ["Interrupted download from the camera", "A damaged file or memory card", "Masking by processing software"], "Compare with the original on the ASIAIR and leave damaged frames out."),
    "unreadable": ("{n} could not be measured", "They take no part in any analysis.", ["Damaged file", "Covered or closed telescope", "Heavy cloud"], "Inspect the files."),
}  # fmt: skip


class ForensicsEngine(Engine):
    key = "forensics"
    version = "1.2"
    title = "Image forensics"
    summary = "Maps sensor defects and checks every frame for focus, tracking, sky, damage and setting changes."
    description = (
        "Each frame is measured for sky level and gradient, star size and shape, saturation, dimming, position and "
        "rotation, and is compared with the others of its group. The raw pixels of all frames from one camera are "
        "compared at fixed sensor positions: a pixel that is brighter or darker than its surroundings in frame after "
        "frame is a sensor defect, not a star. Slow changes over the session are tested with a rank test that "
        "ignores single bad frames. One finding is reported per condition, with all frames it concerns."
    )
    min_exposures = 1
    params = (
        Param("check_pixels", "Map sensor defects", True,
              "Reads every raw pixel. Turn off for a quicker look at frame quality only."),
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
            raise InsufficientData("Image forensics needs original single exposures; this selection holds only stacks.")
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
            out.notes.append("The defect map, banding, clipping and damaged-block checks were switched off.")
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
        r.row_band = banding(f.row_profile, f.sky_sigma, e.width)
        r.col_band = banding(f.col_profile, f.sky_sigma, e.height // 4)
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
            s = r.p.sources[clean_stars(r.p.sources)]
            x, y = s["x"].astype(float), s["y"].astype(float)
            centre = ((r.p.shape[1] - 1) / 2, (r.p.shape[0] - 1) / 2)
            r.pattern = star_pattern(x, y, 1 - s["b"] / s["a"], s["theta"].astype(float), centre)
            r.corners = corner_sizes(x, y, s["fwhm"], r.p.shape)
        self._transparency(g, good)
        self._judge(good, float(ctx.params["strictness"]), len(g.exposures) >= 2)
        if len(good) < MIN_COMPARE:
            out.notes.append(f"{g.label}: {_plural(len(good), 'measured frame')}, too few to say what is normal. "
                             "Only checks within each frame were made.")  # fmt: skip
        self._frame_conditions(g, rows, out)
        if good:
            self._optics(g, good, out)
            self._levels(g, good, out)
        self._metadata(g, [r.exposure for r in rows], out)
        self._copies(g, good, out)
        self._time(ctx, g, good, out)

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

    @staticmethod
    def _candidate(
        g: FrameGroup, kind: str, title: str, meaning: str, sightings: list[Sighting], method: str, quality: str,
        reasons: list[str], alternatives: list[str], advice: str, measurements: Sequence[Measurement] = (),
        facts: Sequence[str] = (), engine: str | None = None,
    ) -> Candidate:  # fmt: skip
        return Candidate(
            category=Category.IMAGE_QUALITY,
            title=title,
            method=method,
            quality=quality,
            quality_reasons=[*reasons, "Applies to: " + g.label + "."],
            sightings=sightings,
            dedupe_key=f"forensics:{kind}:{g.key}",
            measurements=list(measurements),
            evidence=[*(Evidence(t) for t in facts), Evidence(meaning, Provenance.INTERPRETATION)],
            alternatives=alternatives,
            follow_up=[advice],
            suggested_engine=engine,
        )

    def _frame_conditions(self, g: FrameGroup, rows: list[_Row], out: EngineResult) -> None:
        """One finding per kind of problem, listing every frame that has it."""
        for kind, (title, meaning, alternatives, advice) in _FRAME_KINDS.items():
            hit = [(max(s for s, k, _ in r.problems if k == kind), r) for r in rows if any(k == kind for _, k, _ in r.problems)]
            if not hit:
                continue
            hit.sort(key=lambda t: -t[0])
            poor = sum(s == 2 for s, _ in hit)
            texts = [next(t for _, k, t in r.problems if k == kind) for _, r in hit]
            direct = kind in ("corrupt", "unreadable", "clipped", "alignment")  # seen in the frame itself
            quality = Quality.HIGH if direct or (poor and len(rows) >= 10) else Quality.MEDIUM if poor or len(hit) >= 3 else Quality.LOW
            out.candidates.append(
                self._candidate(
                    g, kind, title.format(n=_plural(len(hit), "frame")), meaning,
                    [r.sighting(problem=t, severity=SEVERITY[s]) for (s, r), t in zip(hit, texts, strict=True)],
                    "Limits for each frame property are set relative to the group's median where at least "
                    f"{MIN_COMPARE} frames exist; see the frames table for every value.",
                    quality,
                    [f"{len(hit)} of {len(rows)} frames, {poor} of them badly.",
                     "Read directly from the frame." if direct else "Compared with the other frames of the group."],
                    alternatives, advice,
                    facts=[f"{r.exposure.name}: {t}." for (_, r), t in list(zip(hit, texts, strict=True))[:5]],
                )
            )  # fmt: skip

    def _optics(self, g: FrameGroup, rows: list[_Row], out: EngineResult) -> None:
        """Star shapes: shared by the whole field (tracking) or changing across it (optics)."""
        shown = [r for r in rows if r.pattern and math.isfinite(r.pattern.uniform)]
        if not shown:
            return
        trailed = [r for r in shown if r.pattern and r.pattern.uniform >= max(TRAIL_ELLIPTICITY, PATTERN_SIGMA * r.pattern.error)]
        if trailed and len(trailed) >= 0.5 * len(shown):
            mean = np.mean([np.exp(2j * math.radians(r.pattern.angle_deg)) for r in trailed if r.pattern])
            steady = abs(mean)
            angle = math.degrees(float(np.angle(mean))) / 2 % 180
            size = _median(np.array([r.pattern.uniform for r in trailed if r.pattern]))
            same = steady > 0.8 and len(trailed) >= MIN_COMPARE
            out.candidates.append(
                self._candidate(
                    g, "trailing", f"Stars across the field are stretched in one direction in {_plural(len(trailed), 'frame')}",
                    "The whole field is affected alike, which points to motion during the exposure rather than to the optics.",
                    [r.sighting(common_elongation=r.pattern.uniform, direction_deg=r.pattern.angle_deg) for r in trailed if r.pattern],
                    f"Average of star elongations as vectors; reported from {TRAIL_ELLIPTICITY:g} and {PATTERN_SIGMA:g} sigma in at least half of the frames.",
                    Quality.HIGH if len(trailed) >= 10 else Quality.MEDIUM,
                    [f"Present in {len(trailed)} of {len(shown)} frames.",
                     "The direction is the same in all of them." if same else "The direction changes from frame to frame."],
                    ["Periodic error or drift of the mount" if same else "Wind or guiding corrections",
                     "Polar misalignment", "Atmospheric dispersion at low altitude", "Astigmatism or decollimation"],
                    "Check guiding, balance and polar alignment; shorter exposures reduce the effect.",
                    [Measurement("Shared elongation", size), Measurement("Direction", angle, "deg", None, Provenance.CALCULATED,
                                                                         "From the row direction towards higher rows")],
                )
            )  # fmt: skip
        radial = np.array([r.pattern.radial for r in shown if r.pattern])
        error = np.array([r.pattern.error for r in shown if r.pattern])
        middle = float(np.median(radial))
        aligned = abs(middle) >= FIELD_SHAPE and np.mean(np.sign(middle) * radial > PATTERN_SIGMA * error) >= 0.5
        corners = np.array([r.corners for r in shown if r.corners is not None])
        ratio = np.full(5, np.nan)
        for i in range(5):
            ratio[i] = _median(corners[:, i] / corners[:, 0])
        full = bool(np.isfinite(ratio).all())
        spread = float(np.ptp(ratio[1:])) if full else 0.0
        soft = float(np.median(ratio[1:]) - 1) if full else 0.0
        if not (aligned or spread >= FIELD_FWHM or soft >= FIELD_FWHM):
            return
        facts, causes = [], []
        if aligned:
            facts.append("Towards the edges stars point " + ("at the field centre." if middle > 0 else "around the field centre."))
            causes.append("Wrong distance between flattener and sensor" if middle > 0 else "Field rotation or flattener distance")
        if spread >= FIELD_FWHM:
            facts.append("Star size differs between corners: " + ", ".join(
                f"{n} {v:.2f}" for n, v in zip(("top left", "top right", "bottom left", "bottom right"), ratio[1:], strict=True)
            ) + " times the centre (top = first stored row).")  # fmt: skip
            causes.append("Sensor tilt or a sagging focuser")
        if soft >= FIELD_FWHM:
            facts.append(f"Corner stars are typically {1 + soft:.2f} times as wide as central ones.")
            causes.append("Field curvature")
        out.candidates.append(
            self._candidate(
                g, "field", "Star shape changes across the field",
                "Stars near the edges are measured less well, and a star that drifts across the field appears to change size.",
                [r.sighting(radial_elongation=r.pattern.radial, fwhm_px=r.fwhm) for r in shown if r.pattern],
                "Elongation left after removing the shared direction, projected on the direction of the field centre; "
                "median star size in the corners against the centre.",
                Quality.MEDIUM if len(shown) >= 5 else Quality.LOW,
                [f"Median over {_plural(len(shown), 'frame')}."],
                [*causes, "Coma of the telescope", "Uneven numbers of galaxies or blended stars"],
                "Prefer comparison stars close to the target; check tilt and flattener spacing.",
                [Measurement("Elongation tied to the field centre", middle, "", _median(error))], facts,
            )
        )  # fmt: skip

    def _levels(self, g: FrameGroup, rows: list[_Row], out: EngineResult) -> None:
        """Background shape, banding and saturation common to the group."""
        skies = [r for r in rows if r.sky and math.isfinite(r.sky.gradient_pct)]
        if skies:
            slope, dark = (_median(np.array([getattr(r.sky, n) for r in skies])) for n in ("gradient_pct", "radial_pct"))
            corner = _median(np.array([r.sky.corner_pct for r in skies if r.sky]))
            if slope >= GRADIENT_FLOOR_PCT or dark <= -GRADIENT_FLOOR_PCT:
                falls = dark <= -GRADIENT_FLOOR_PCT
                out.candidates.append(self._candidate(
                    g, "background", "The background is uneven" + (" and darker towards the corners" if falls else ""),
                    "Local sky subtraction removes most of it for star brightness, but uneven illumination also dims the stars themselves.",
                    [r.sighting(gradient_pct=r.sky.gradient_pct, direction_deg=r.sky.direction_deg, corners_vs_centre_pct=r.sky.radial_pct)
                     for r in skies if r.sky],
                    f"Plane plus radial term fitted to the background map; reported from {GRADIENT_FLOOR_PCT:g} % of the level.",
                    Quality.HIGH if len(skies) >= 10 else Quality.MEDIUM,
                    [f"Median over {_plural(len(skies), 'frame')}."],
                    ["Vignetting without a flat field", "Light pollution or moonlight", "Nebulosity filling part of the field",
                     "Amplifier glow or a light leak"],
                    "Apply flat fields before measuring faint or widely separated objects.",
                    [Measurement("Gradient across the field", slope, "%"), Measurement("Corners relative to centre", dark, "%", None, Provenance.MODELLED),
                     Measurement("Difference between corners", corner, "%")],
                ))  # fmt: skip
        for name, word, cause in (("row_band", "row", "Read-out pattern noise of the sensor"), ("col_band", "column", "Column amplifiers of the sensor")):
            v = _values(rows, name)
            typical = _median(v)
            if typical >= BANDING:
                known = [r for r in rows if math.isfinite(getattr(r, name))]
                out.candidates.append(self._candidate(
                    g, name, f"Faint {word} banding",
                    f"A pattern along each {word} does not average out like noise and can appear in deep stacks.",
                    [r.sighting(banding_sigma=float(getattr(r, name))) for r in known],
                    f"Scatter of {word} medians beyond what pixel noise explains, reported from {BANDING:g} of the pixel noise.",
                    Quality.MEDIUM if len(known) >= 5 else Quality.LOW, [f"Median over {_plural(len(known), 'frame')}."],
                    [cause, "Electrical interference from other equipment", "Rows crossed by bright nebulosity or many stars"],
                    "Dither between exposures and subtract dark or bias frames.",
                    [Measurement(f"Banding per {word}", typical, "of pixel noise")],
                ))  # fmt: skip
        pixels = _median(np.array([r.p.n_saturated_px / (r.p.shape[0] * r.p.shape[1]) for r in rows if r.p]))
        stars = _median(np.array([float(r.p.sources["saturated"].mean()) for r in rows if r.p and len(r.p.sources)]))
        if pixels >= SATURATED_PIXELS or stars >= SATURATED_STARS:
            out.candidates.append(self._candidate(
                g, "saturation", "Many stars are saturated",
                "The brightness of saturated stars cannot be measured, and they cannot serve as comparison stars.",
                [r.sighting(saturated_px=r.p.n_saturated_px, saturated_stars=int(r.p.sources["saturated"].sum())) for r in rows if r.p],
                f"Reported when over {SATURATED_PIXELS:.1%} of the pixels or {SATURATED_STARS:.0%} of the stars reach the limit.",
                Quality.HIGH, ["Counted directly in every frame."], ["A very bright object in the field"],
                "Use shorter exposures or lower gain if bright stars matter.",
                [Measurement("Saturated stars", 100 * stars, "%"), Measurement("Saturated pixels", 100 * pixels, "%")],
            ))  # fmt: skip

    def _metadata(self, g: FrameGroup, exposures: list[Exposure], out: EngineResult) -> None:
        facts = []
        for name, label, unit in (("exposure_s", "Exposure time", " s"), ("gain", "Gain", ""), ("offset", "Offset", ""), ("egain", "Electronic gain", "")):
            values = [getattr(e, name) for e in exposures]
            known = sorted({round(v, 4) for v in values if v is not None})
            if len(known) > 1:
                facts.append(f"{label} changes: " + ", ".join(f"{v:g}{unit}" for v in known[:8]) + ".")
            if known and None in values:
                facts.append(f"{label} is missing in {values.count(None)} of {len(values)} frames.")
        temperature = [e.ccd_temp for e in exposures if e.ccd_temp is not None]
        if temperature and max(temperature) - min(temperature) > TEMPERATURE_SPREAD:
            facts.append(f"Sensor temperature runs from {min(temperature):.1f} to {max(temperature):.1f} C.")
        off = [e for e in exposures if e.ccd_temp is not None and e.set_temp is not None and abs(e.ccd_temp - e.set_temp) > TEMPERATURE_SPREAD]
        if off:
            facts.append(f"{_plural(len(off), 'frame')} more than {TEMPERATURE_SPREAD:g} C from the set temperature.")
        if not facts:
            return
        out.candidates.append(self._candidate(
            g, "metadata", "Camera settings are not the same in all frames",
            "Frames with different settings have different noise and brightness scales, and need their own dark frames.",
            [Sighting(e.id or 0, None, None, e.jd_utc_mid,
                      {"exposure_s": e.exposure_s, "gain": e.gain, "offset": e.offset, "sensor_c": e.ccd_temp}) for e in exposures],
            f"Header values compared across the group; temperature from a spread of {TEMPERATURE_SPREAD:g} C.",
            Quality.HIGH, ["Read from the file headers."], ["Settings changed on purpose", "Header values that are wrong or defaults"],
            "Analyse each setting separately where brightness matters.", facts=facts,
        ))  # fmt: skip

    def _copies(self, g: FrameGroup, rows: list[_Row], out: EngineResult) -> None:
        by_id = {r.exposure.id: r for r in rows}
        same = duplicates([r.p for r in rows if r.p])
        if same:
            names = [" = ".join(by_id[i].exposure.name for i in ids) for ids in same]
            out.candidates.append(self._candidate(
                g, "duplicates", f"{_plural(len(same), 'exposure')} present more than once",
                "Copies count the same photons twice, which makes results look more certain than they are.",
                [by_id[i].sighting(copy_of=by_id[ids[0]].exposure.name) for ids in same for i in ids],
                "Sky level, noise, number of stars and the five brightest fluxes agree to the last digit.",
                Quality.HIGH, ["Noise makes such agreement impossible for two real exposures."],
                ["The same file with an edited header or name"], "Exclude all but one of each.", facts=[n + "." for n in names[:10]],
            ))  # fmt: skip

    def _time(self, ctx: AnalysisContext, g: FrameGroup, rows: list[_Row], out: EngineResult) -> None:
        """Changes over the session: focus, pointing, rotation, gaps."""
        dated = sorted((r for r in rows if r.exposure.jd_utc_mid is not None), key=lambda r: r.exposure.jd_utc_mid or 0.0)
        if len(dated) < MIN_COMPARE:
            return
        jd = np.array([r.exposure.jd_utc_mid for r in dated], float)
        runs = [[dated[i] for i in run] for run in runs_between_gaps(jd, ctx.settings.session_gap_hours)]
        if max(len(r) for r in runs) < MIN_TREND:
            out.notes.append(f"{g.label}: fewer than {MIN_TREND} frames in one run, so slow changes were not tested.")
        focus, drift, turning = [], [], []
        jumped: list[tuple[_Row, float]] = []
        gaps: list[tuple[_Row, float]] = []
        for run in runs:
            t = np.array([r.exposure.jd_utc_mid for r in run], float)
            hours = (t - t[0]) * 24
            size = _values(run, "fwhm")
            found = trend(hours, size)
            if found and found[2] < TREND_P and abs(found[1]) >= FOCUS_CHANGE * _median(size):
                focus.append((abs(found[1]), found, run))
            x, y, turn = (_values(run, n) for n in ("dx", "dy", "rotation"))
            # A meridian flip turns the image by half a turn: compare only frames on the same side.
            flipped = np.abs(turn) > 90
            side = flipped == (np.count_nonzero(flipped) > 0.5 * np.count_nonzero(np.isfinite(turn)))
            x, y, turn = (np.where(side & np.isfinite(turn), v, np.nan) for v in (x, y, turn))
            turn = np.where(turn > 90, turn - 180, np.where(turn < -90, turn + 180, turn))
            tx, ty = trend(hours, x), trend(hours, y)
            if tx and ty and min(tx[2], ty[2]) < TREND_P and math.hypot(tx[1], ty[1]) >= DRIFT_PX:
                drift.append((math.hypot(tx[1], ty[1]), (tx, ty), run))
            e = run[0].exposure
            found = trend(hours, turn)
            corner = math.hypot(e.width, e.height) / 2
            if found and found[2] < TREND_P and math.radians(abs(found[1])) * corner >= ROTATION_PX:
                turning.append((abs(found[1]), found, run))
            for i in jumps(x, y):
                jumped.append((run[i], float(math.hypot(x[i] - x[i - 1], y[i] - y[i - 1]))))
            lengths = np.array([r.exposure.exposure_s or math.nan for r in run], float)
            gaps += [(run[i], lost) for i, lost in cadence_gaps(t, lengths)]
        ranking = f"Theil-Sen slope and Kendall rank test (chance below {TREND_P:g}) within runs of at least {MIN_TREND} frames."
        if focus:
            change, found, run = max(focus, key=lambda f: f[0])
            facts, causes = self._focus_context(run)
            word = "grow" if found[1] > 0 else "shrink"
            out.candidates.append(self._candidate(
                g, "focus-drift", f"Focus drifts: stars {word} by {change:.1f} px over the session",
                "Slow changes of star size alter how much light falls inside a measuring circle and can imitate slow brightness changes.",
                [r.sighting(fwhm_px=r.fwhm) for r in run], ranking,
                Quality.HIGH if len(run) >= 20 else Quality.MEDIUM,
                [f"{len(run)} frames in one run follow the trend; chance {found[2]:.1g}.", f"Change is {change / _median(_values(run, 'fwhm')):.0%} of the typical size."],
                [*causes, "Seeing that changes with altitude or time of night"],
                "Refocus during the session, or test brightness trends against star size.",
                [Measurement("Change of FWHM", found[1], "raw px"), Measurement("Rate", found[0], "raw px per hour")], facts, "variable_star",
            ))  # fmt: skip
        if drift:
            total, (tx, ty), run = max(drift, key=lambda f: f[0])
            out.candidates.append(self._candidate(
                g, "drift", f"The field drifts by {total:.0f} px across the sensor",
                "Stars pass over different pixels, so uncorrected pixel differences turn into slow brightness trends and stacks can show streaky noise.",
                [r.sighting(shift_x_px=r.dx, shift_y_px=r.dy) for r in run], ranking,
                Quality.HIGH if len(run) >= 20 else Quality.MEDIUM,
                [f"{len(run)} registered frames in one run.", f"Chance without a trend: {min(tx[2], ty[2]):.1g}."],
                ["Polar misalignment without guiding", "Flexure between guide scope and telescope", "Atmospheric refraction"],
                "Use flat fields and dark frames, and dither. On the positive side, drift separates sensor defects from stars.",
                [Measurement("Drift in x", tx[0], "raw px per hour"), Measurement("Drift in y", ty[0], "raw px per hour")],
            ))  # fmt: skip
        if turning:
            total, found, run = max(turning, key=lambda f: f[0])
            out.candidates.append(self._candidate(
                g, "rotation", f"The field rotates by {total:.2f} degrees during the session",
                "Stars near the corners move more than those in the centre. The registration corrects positions, not the blur inside long exposures.",
                [r.sighting(rotation_deg=r.rotation) for r in run], ranking,
                Quality.HIGH if len(run) >= 20 else Quality.MEDIUM, [f"Chance without a trend: {found[2]:.1g}."],
                ["Polar misalignment", "An altazimuth mount", "A camera slowly turning in its holder"],
                "Improve polar alignment.", [Measurement("Rotation rate", found[0], "deg per hour")],
            ))  # fmt: skip
        if jumped:
            out.candidates.append(self._candidate(
                g, "jumps", f"The field jumps {_plural(len(jumped), 'time')}",
                "Stars land on other pixels after a jump, which can put a step into a light curve.",
                [r.sighting(jump_px=s) for r, s in jumped],
                f"Steps between frames of at least {JUMP_PX:g} px and {JUMP_FACTOR:g} times the usual step, which includes dithering.",
                Quality.HIGH, ["Measured from the star pattern."],
                ["Re-centring by the software", "The mount was bumped or slipped", "Lost guide star"], "Test brightness steps against these times.",
            ))  # fmt: skip
        turns = _values(dated, "rotation")
        turns = turns[np.isfinite(turns)]
        n_flips = int(np.count_nonzero(np.diff(np.abs(turns) > 90)))
        if n_flips:
            out.notes.append(f"{g.label}: the image turns by half a turn {_plural(n_flips, 'time')}, as after a meridian flip.")
        if gaps:
            out.candidates.append(self._candidate(
                g, "gaps", f"{_plural(len(gaps), 'gap')} in the sequence of exposures",
                "Nothing is known about what happened in a gap. Short events may have been missed and are never filled in.",
                [r.sighting(minutes_lost=round(m, 1)) for r, m in gaps],
                "Pauses of over three times the usual spacing and two minutes longer than it, within one session.",
                Quality.HIGH, ["Read from the recorded times."],
                ["Autofocus, meridian flip or re-centring", "Cloud", "Frames deleted or not imported"],
                "Check whether frames are missing from the import.",
                [Measurement("Time lost", sum(m for _, m in gaps), "min")], [f"After {r.exposure.name}: {m:.0f} minutes." for r, m in gaps[:10]],
            ))  # fmt: skip

    @staticmethod
    def _focus_context(run: list[_Row]) -> tuple[list[str], list[str]]:
        """What the headers say about temperature and focuser position alongside the change of star size."""
        facts, causes = [], ["Cooling of the telescope tube"]
        size = _values(run, "fwhm")

        def header(*keys: str) -> np.ndarray:
            def one(e: Exposure) -> float:
                for k in keys:
                    v = e.header.get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        return float(v)
                return math.nan

            return np.array([one(r.exposure) for r in run])

        air = header("AMBTEMP", "AMB-TEMP", "AMBIENT", "FOCTEMP", "FOCUSTEM")
        sensor = np.array([r.exposure.ccd_temp if r.exposure.ccd_temp is not None else math.nan for r in run], float)
        for name, v in (("Air or focuser temperature", air), ("Sensor temperature", sensor)):
            ok = np.isfinite(v) & np.isfinite(size)
            if ok.sum() >= MIN_TREND and np.ptp(v[ok]) >= 0.5:
                tau, p = (float(q) for q in kendalltau(v[ok], size[ok])[:2])
                linked = "goes with" if p < TREND_P else "shows no clear link to"
                facts.append(f"{name} spans {np.ptp(v[ok]):.1f} C and {linked} star size (rank correlation {tau:+.2f}).")
        if not facts:
            facts.append("No changing temperature is recorded, so a link to temperature could not be tested.")
        steps = header("FOCUSPOS", "FOCPOS")
        if np.isfinite(steps).any():
            if np.nanmax(steps) > np.nanmin(steps):
                facts.append("The focuser moved during the run.")
            else:
                facts.append("The focuser stayed at one position.")
        return facts, causes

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
