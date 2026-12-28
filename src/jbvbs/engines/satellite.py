"""Satellite trails, and the other things that draw straight lines across an exposure."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.stats import norm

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
from ..imaging import background, lines
from ..imaging.lines import Segment, Trace, angle_between
from ..imaging.registration import invert
from ..imaging.residuals import Factor, SkyMap, flux_factors, seen_elsewhere, star_discs
from ..imaging.sources import star_like
from ..imaging.types import FrameGroup, FrameProducts
from .base import AnalysisContext, Engine, Param
from .common import report_frames

SEARCH_SIDE = 1024  # longest side of the averaged image that is searched; doubled by the fine search
MIN_ROWS = 16  # shortest strip searched, in averaged pixels: with single pixels limited to 3 sigma, a couple of
# star remnants in line cannot reach the threshold
TRACE_SNR = 5.0  # a line found in the averaged image must also stand out when measured on the real pixels
MAX_CHECKED = 1000  # lines per group that are looked up in other frames
STRUCTURED = 2.0  # parallels beside the line differ by this many times the pixel noise: a nebula or galaxy lies there
CLEAR_CONTRAST = 5.0  # a line must exceed the ridges beside it by this factor to count without proof from other frames
SAFE_CONTRAST = 10.0
UNLIKELY_TRAILS, UNLIKELY_SHARE = 10, 0.2  # more trails than both of these are probably something else
PRESENT_SHARE, ABSENT_SHARE = 0.5, 0.3  # brightness left at the same place in another frame
SAME_ANGLE_DEG = 1.0
MAX_TABLE_ROWS = 1000


# ---- relations between lines (geometry only) --------------------------------------------------------------
def shared_length(a: Segment, b: Segment) -> float:
    """Overlap of two roughly collinear segments as a share of the shorter one; negative if there is a gap."""
    s, _ = a.coordinates(np.array([b.x1, b.x2]), np.array([b.y1, b.y2]))
    low, high = float(s.min()), float(s.max())
    return (min(a.length, high) - max(0.0, low)) / min(a.length, high - low) if high > low else -1.0


def same_line(a: Segment, b: Segment, tolerance: float) -> bool:
    """Do both segments lie on one straight line? Each middle must be close to the other line."""
    if angle_between(a.angle, b.angle) > SAME_ANGLE_DEG:
        return False
    return abs(float(a.coordinates(*b.middle)[1])) <= tolerance and abs(float(b.coordinates(*a.middle)[1])) <= tolerance


@dataclass(slots=True, frozen=True)
class Seen:
    """What the continuation test needs to know about one trail, in reference px."""

    segment: Segment
    exposure_s: float
    jd_mid: float
    complete: bool  # both ends lie inside the frame


def continuation(a: Seen, b: Seen, tolerance: float) -> float | None:
    """Speed in px/s if ``b`` is where the object of trail ``a`` went next (or came from), else None.

    The trails must lie on one line without overlapping. If both are complete, each gives its own speed (length over
    exposure time) and the distance between the middles gives a third; all must agree within 20 %, which allows for
    end points blurred by fading. A trail cut by the border gives only a lower limit, and then the distance between
    the middles is no longer the distance travelled, so the match is accepted only if both speeds are possible.
    """
    dt = abs(b.jd_mid - a.jd_mid) * 86400.0
    if dt <= 0 or a.exposure_s <= 0 or b.exposure_s <= 0:
        return None
    if not same_line(a.segment, b.segment, tolerance) or shared_length(a.segment, b.segment) > 0.1:
        return None
    (xa, ya), (xb, yb) = a.segment.middle, b.segment.middle
    between = math.hypot(xb - xa, yb - ya) / dt
    va, vb = a.segment.length / a.exposure_s, b.segment.length / b.exposure_s
    if a.complete and b.complete:
        speeds = (va, vb, between)
        return between if max(speeds) <= 1.2 * min(speeds) else None
    # A cut trail shows less than the full path, so its middle is displaced by up to half of the missing part.
    if a.complete or b.complete:
        v = va if a.complete else vb
        cut = b if a.complete else a
        missing = max(0.0, v * cut.exposure_s - cut.segment.length)
        ok = v * cut.exposure_s >= 0.8 * cut.segment.length and abs(between - v) * dt <= missing / 2 + 0.2 * v * dt
        return v if ok else None
    return None


def compared_with(i: int, n: int) -> list[int]:
    """Which of ``n`` frames in time order are compared with frame i: two on each side and three spread over the rest.

    Next door the sky is most alike, but one cloud or one more trail there would mislead. The distant ones are independent.
    """
    picks = {i - 2, i - 1, i + 1, i + 2} & set(range(n))
    return sorted((picks | {(i + k * n // 4) % n for k in (1, 2, 3)}) - {i})


def unlikely_number(n_trails: int, n_frames: int) -> bool:
    """More trails than a night normally has. Satellites can be that many shortly after dusk with a wide field."""
    return n_trails >= UNLIKELY_TRAILS and n_trails > UNLIKELY_SHARE * n_frames


# ---- what kind of line is it? ---------------------------------------------------------------------------------
@dataclass(slots=True)
class Features:
    """Measured properties the interpretation rests on. None means "could not be tested"."""

    edges: int  # how many ends reach the border of the frame
    length_in_star_widths: float
    chord_share: float  # length relative to the full line across the frame
    width_ratio: float = math.nan  # width relative to the stars
    tapered: bool = False  # clearly fainter towards both ends
    parallel: int = 0  # other lines in the same frame at the same angle
    visible: float = math.nan  # share of the length that is lit
    periodic: bool = False
    blinking_partner: bool = False  # a parallel line in the same frame blinks regularly
    axis_angle: float = 90.0  # degrees from the nearest sensor axis
    on_sensor: bool | None = None  # present at the same sensor position in another frame
    on_sky: bool | None = None  # present at the same sky position in another frame
    field_moved: bool = False  # enough to tell the two apart
    bright_star: bool = False  # passes through a bright star near its middle
    trailed_stars: float = 0.0  # share of the stars stretched in the same direction
    continues: bool = False  # goes on along the same line in another frame
    structured: bool = False  # nebula, galaxy or the like beside the line
    contrast: float = math.nan  # light of the line relative to the ridges beside it


# Kinds that are not objects crossing the field. They are counted and tabulated instead of reported.
SET_ASIDE = {
    "trailed stars": "stars stretched by tracking errors",
    "sensor line": "a defective column or row, or another line fixed to the sensor",
    "sky structure": "a structure that is at the same sky position in another frame (galaxy, nebula, bright-star halo)",
    "diffraction spike": "a diffraction spike or bleeding from a bright star",
}


def classify(f: Features) -> str:
    """The reading that fits the tests best. Order matters: explanations that need no moving object come first."""
    if f.trailed_stars > 0.3 and f.edges == 0:
        return "trailed stars"
    # A line at the same sensor position AND the same sky position (field did not move) is a defect only if it also
    # runs exactly along a row or column.
    if f.on_sensor and ((f.field_moved and not f.on_sky) or f.axis_angle < 0.3):
        return "sensor line"
    if f.on_sky:
        return "diffraction spike" if f.bright_star else "sky structure"
    if f.bright_star and f.on_sky is None:
        return "diffraction spike"
    # Starlight cannot be narrower than the star images; charged particles are not blurred by the optics.
    if f.width_ratio < 0.6 and f.edges == 0 and f.length_in_star_widths < 100:
        return "particle track"
    if f.continues:
        return "satellite"
    if f.width_ratio > 3 or (f.parallel and (f.periodic or f.blinking_partner or f.visible < 0.7)):
        return "aircraft"
    if f.tapered and f.edges == 0:
        return "meteor"
    return "satellite"


TITLES = {
    "satellite": "Possible satellite trail",
    "aircraft": "Broad or multiple trail, possibly an aircraft",
    "meteor": "Trail fading at both ends, possibly a meteor or satellite flare",
    "particle track": "Straight track narrower than the stars",
}


def uncertain(f: Features, significance: float, threshold: float) -> bool:
    """Too weak to be listed. ``on_sky`` None means that the other frames could not decide whether the line is always there.

    Such a line has to convince by itself: as wide as the stars, clear of whatever lies beside it, and either across
    half of the frame, which no knot of a nebula is, or both long and strong.
    """
    if f.continues:
        return False
    clear = f.contrast >= CLEAR_CONTRAST  # NaN is not clear
    if f.on_sky is False:
        return f.structured and not clear
    width_ok = 0.6 <= f.width_ratio <= (2 if f.structured else 3)
    far = f.chord_share >= 0.5 or (f.chord_share >= 0.3 and significance >= 1.5 * threshold)
    return not (clear and width_ok and far and not f.bright_star)


def why_uncertain(f: Features, compared: int) -> str:
    """In one plain sentence."""
    if f.on_sky is False:
        return "The nebula or galaxy beside it has ridges that are almost as strong."
    if compared == 0:
        return "There was no other exposure to compare it with, and it is too weak or too short to stand alone."
    return "The other exposures do not show clearly whether it is always there, as a nebula or galaxy would be."


def grade(f: Features, significance: float, threshold: float, compared: bool, stack: bool) -> tuple[str, list[str]]:
    """Strength of the evidence that something crossed the field, with the reasons.

    High needs a wide margin, a long trail with a star-like width, and proof of absence in other frames.
    """
    strong = significance >= 1.5 * threshold
    long_trail = f.chord_share >= 0.3 or f.continues
    width_ok = 0.6 <= f.width_ratio <= 3
    reasons = [f"The line stands out by {significance:.0f} sigma; {threshold:.1f} was required."]
    weak: list[str] = []
    if not strong:
        weak.append("the margin over the detection limit is small")
    if not long_trail:
        weak.append(f"it covers only {100 * f.chord_share:.0f} % of the possible path across the frame")
    if not width_ok:
        weak.append("its width is unlike that of the stars" if math.isfinite(f.width_ratio) else "its width could not be measured")
    if f.continues:
        reasons.append("It continues along the same line in another frame, at a matching speed.")
    if compared:
        reasons.append("Nothing is visible at the same place on the sky in other frames.")
    else:
        weak.append("other frames could not show whether it is always there")
    if f.structured and not f.contrast >= SAFE_CONTRAST:
        weak.append("the nebula or galaxy beside it has similar ridges")
    if f.bright_star:
        weak.append("it passes through a bright star")
    if stack:
        weak.append("the image is a stack, so the trail cannot be tied to one exposure")
    reasons += [f"Weakness: {t}." for t in weak]
    if stack or len(weak) >= 3 or (not strong and not long_trail):
        return Quality.LOW, reasons
    return (Quality.HIGH if not weak else Quality.MEDIUM), reasons


def required_sigma(false_alarms: float, trials: int, minimum: float) -> float:
    """Threshold at which pure Gaussian noise gives ``false_alarms`` lines in ``trials`` attempts."""
    return max(minimum, float(norm.isf(min(0.5, false_alarms / max(1, trials)))))


# ---- working data ---------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Trail:
    exposure: Exposure
    products: FrameProducts
    trace: Trace
    significance: float
    threshold: float
    trials: int
    sky: Segment | None  # reference px
    neighbours: list[dict[str, Any]] = field(default_factory=list)
    contrast: float = math.nan  # see lines.surroundings
    structure: float = math.nan
    features: Features | None = None
    kind: str = ""
    uncertain: bool = False


@dataclass(slots=True)
class _Prepared:
    """One frame ready for line work."""

    sub: np.ndarray  # background-subtracted analysis plane
    stars: np.ndarray  # bool, averaged pixels hidden by known stars
    block: int

    def hidden(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        h, w = self.stars.shape
        ix, iy = np.floor((x + 0.5) / self.block).astype(np.intp), np.floor((y + 0.5) / self.block).astype(np.intp)
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        out = np.zeros(x.shape, bool)
        out[inside] = self.stars[iy[inside], ix[inside]]
        return out


def _width(p: FrameProducts) -> float:
    return p.fwhm_px if np.isfinite(p.fwhm_px) else 3.0


class SatelliteEngine(Engine):
    key = "satellite"
    version = "1.2"
    title = "Satellite trails"
    summary = "Finds straight trails in single exposures and tests what could have made them."
    description = (
        "Known stars are hidden and the light along every possible straight line is added up, so trails too faint to "
        "see in single pixels are found as well. The threshold takes the very large number of lines tried into "
        "account. Each trail is then followed to both ends on the original pixels and its width, brightness, fading "
        "and flashing are measured. The same place is checked in up to seven other frames, near and far in time, which "
        "separates a passing object from sensor defects, diffraction spikes, nebulae and galaxies. Weak lines that stay "
        "undecided are counted but not listed. Width, shape and parallel lines help to tell "
        "satellites, aircraft, meteors and cosmic-ray tracks apart."
    )
    min_exposures = 1
    params = (
        Param("min_sigma", "Detection threshold (sigma)", 7.0,
              "How far a line must stand out from all other lines in the frame. Raised automatically when needed for "
              "the number of lines tried.", 5.0, 50.0),
        Param("false_alarms", "Accepted false lines per run", 0.01,
              "Average number of lines that pure random noise would give in the whole run. Lower is stricter.", 1e-6, 1.0),
        Param("min_length", "Shortest trail (raw pixels)", 200.0,
              "Shorter tracks are mostly cosmic rays, galaxies and stars in a row; the cosmic-ray module covers them.",
              50.0, 10000.0),
        Param("max_per_frame", "Most trails per frame", 8,
              "Each additional trail needs another search of the frame.", 1, 50),
        Param("fine_search", "Fine search (slower)", False,
              "Searches at twice the resolution. Finds slightly fainter narrow trails and takes about four times as long."),
    )  # fmt: skip

    def run(self, ctx: AnalysisContext) -> EngineResult:
        out = EngineResult(
            limitations=[
                "Tried on one night of one camera so far.",
                "A weak trail in front of a bright nebula or galaxy may be counted as uncertain instead of being listed.",
                "The satellite is not identified. That needs its orbital elements for the date, an accurate observing "
                "site and a clock good to about a second.",
                "Trails that follow a pixel row or column to within a few hundredths of a degree over most of the frame "
                "are removed together with sensor banding.",
                "Curved, very short and very wide (strongly out of focus) trails can be missed.",
                "Brightness is in the camera's own units and leaves out parts of the trail hidden by stars.",
            ]
        )
        ctx.products.ensure(ctx.exposures, ctx.subprogress(0.0, 0.3))
        groups = ctx.products.groups(ctx.exposures)
        if not groups:
            raise InsufficientData("None of the selected frames could be measured.")
        total = max(1, sum(len(g.exposures) for g in groups))
        done = 0
        limits: list[float] = []
        aside: Counter[str] = Counter()
        doubtful = out.tables.setdefault("uncertain", [])
        searched = 0
        for group in groups:
            start, end = 0.3 + 0.7 * done / total, 0.3 + 0.7 * (done + len(group.exposures)) / total
            searched += self._group(ctx, group, out, start, end, total, limits, aside)
            done += len(group.exposures)
            report_frames(ctx, group, out)
        if searched == 0:
            raise InsufficientData("None of the selected frames could be searched. " + " ".join(ctx.warnings[:3]))
        for kind, n in aside.items():
            out.notes.append(f"{n} line(s) set aside as {SET_ASIDE[kind]}. They are listed in the table of lines.")
        if doubtful:
            out.notes.append(
                f"{len(doubtful)} weak line(s) could not be decided and are not listed as candidates. \"Show uncertain ones\" on "
                "the Candidates page shows them."
            )
        if unlikely_number(len(out.candidates), searched):
            ctx.warn(
                f"{len(out.candidates)} trails in {searched} frame(s) is an unlikely number. Many of them are probably not trails "
                "but a nebula, a galaxy or the edges of bright stars. Look at a few before you trust the list. Only wide fields "
                "shortly after dusk or before dawn really show this many satellites."
            )
        if limits:
            depth = float(np.median(limits))
            text = f"a trail crossing the whole frame needed about {depth:.3g} ADU per raw pixel of its length to be found"
            if not out.candidates:
                out.notes.insert(0, f"No trail was found in {searched} frame(s); {text}.")
            else:
                out.notes.append(f"Sensitivity in a typical frame: {text}.")
        with_trail = {s.exposure_id for c in out.candidates for s in c.sightings}
        out.summary = [
            Measurement("Frames searched", searched),
            Measurement("Trails reported", len(out.candidates)),
            Measurement("Frames with a reported trail", len(with_trail)),
            Measurement("Uncertain lines, not listed", len(doubtful)),
            Measurement("Lines set aside", sum(aside.values()), note="Repeating or instrumental, see notes."),
            Measurement(
                "Faintest full-length trail detectable", float(np.median(limits)) if limits else None,
                "ADU per raw px of length", note="Median over the frames, at the threshold used.",
            ),
        ]  # fmt: skip
        ctx.progress(1.0, "Trail search finished")
        return out

    # ---- one group ------------------------------------------------------------------------------------------
    def _group(
        self, ctx: AnalysisContext, group: FrameGroup, out: EngineResult, start: float, end: float, n_total: int,
        limits: list[float], aside: Counter[str],
    ) -> int:  # fmt: skip
        span = end - start
        stack = group.exposures[0].is_stack
        early = ctx.subprogress(start, start + 0.05 * span)
        try:
            if len(group.exposures) >= 2:
                frames = ctx.products.register(group, early)
            else:
                frames = ctx.products.ensure(group.exposures, early)
        except InsufficientData as exc:
            out.notes.append(f"{group.label}: not searched. {exc}")
            return 0
        if stack:
            out.notes.append(
                f"{group.label}: these are stacked images. Stacking removes or weakens trails, and those left cannot be "
                "tied to one exposure, so no speeds are given."
            )
        if len(group.exposures) < 2:
            out.notes.append(f"{group.label}: only one frame, so nothing could be compared with another frame.")
        exposures = [e for e in group.exposures if e.id in frames]
        ps = [frames[e.id] for e in exposures if e.id is not None]
        trails: list[_Trail] = []
        searched = 0
        for i, (e, p) in enumerate(zip(exposures, ps, strict=True)):
            ctx.progress(start + span * (0.05 + 0.75 * i / len(exposures)), f"Searching {e.name} for trails")
            try:
                prepared = self._prepare(ctx, e, p, self._others(ps, i))
                found, limit, capped = self._search(ctx, e, p, prepared, n_total)
            except JbvbsError as exc:
                ctx.check_cancelled()
                ctx.warn(f"{e.name} was not searched for trails: {exc}")
                continue
            except MemoryError:
                ctx.warn(f"{e.name} was not searched for trails: there was not enough memory.")
                continue
            searched += 1
            trails += found
            if np.isfinite(limit):
                limits.append(limit)
            if capped:
                ctx.warn(f"{e.name}: the search stopped after {ctx.params['max_per_frame']} trails; there may be more.")
        if not trails:
            return searched
        factors: dict[int, Factor] = {}
        reference = next((e for e in exposures if e.id == group.reference_id), None)
        if reference is not None:
            factors = flux_factors(exposures, frames, reference)
        self._check_neighbours(ctx, exposures, ps, trails, factors, out, group.label,
                               ctx.subprogress(start + 0.8 * span, start + 0.98 * span))  # fmt: skip
        self._interpret(exposures, trails)
        self._report(ctx, group, frames, exposures, trails, out, aside, stack)
        return searched

    @staticmethod
    def _others(ps: list[FrameProducts], i: int) -> list[FrameProducts]:
        """Up to four frames that tell which sources of frame i are fixed: its neighbours and two distant ones."""
        n = len(ps)
        picks = {i - 1, i + 1, (i + n // 3) % n, (i + n // 2) % n}
        return [ps[j] for j in sorted(picks) if 0 <= j < n and j != i]

    @staticmethod
    def _prepare_block(p: FrameProducts, side: int) -> int:
        """Averaging factor: the star width, or more where the image would still be too large to search quickly."""
        block = max(1, math.ceil(max(p.shape) / side), round(_width(p)))
        return max(1, min(block, min(p.shape) // 128))

    def _prepare(self, ctx: AnalysisContext, e: Exposure, p: FrameProducts, others: list[FrameProducts]) -> _Prepared:
        frame = ctx.products.frame(e, p.plane)
        sub = background.full_map(p.bkg_mesh, p.shape)
        np.subtract(frame.data, sub, out=sub)  # reuses the map; the shared frame stays untouched
        block = self._prepare_block(p, SEARCH_SIDE * (2 if ctx.params["fine_search"] else 1))
        s = p.sources
        if any(q.transform is not None for q in others) and p.transform is not None:
            chosen = seen_elsewhere(p, others)
        else:
            # Nothing to compare with: round sources are taken to be stars, stretched ones may be pieces of a trail.
            chosen = star_like(s, 5.0) & (s["a"] < 2 * s["b"])
        x, y, r = star_discs(p, chosen)
        shape = (p.shape[0] // block, p.shape[1] // block)
        middle = (block - 1) / 2
        stars = lines.mask_discs(shape, (x - middle) / block, (y - middle) / block, r / block + 0.7)
        return _Prepared(sub, stars, block)

    def _search(
        self, ctx: AnalysisContext, e: Exposure, p: FrameProducts, image: _Prepared, n_total: int
    ) -> tuple[list[_Trail], float, bool]:
        """(trails, faintest detectable light per px of length, whether the cap was reached)."""
        noise, block = p.bkg_rms, image.block
        # Limiting single pixels to 5 sigma before averaging keeps hot pixels and cosmic rays from dominating a cell.
        z = lines.block_mean(image.sub, block, -5 * noise, 5 * noise)
        good = np.isfinite(z) & ~image.stars
        if good.mean() < 0.2:
            raise JbvbsError("stars and missing pixels hide more than 80 % of the frame")
        z[~good] = 0
        local = background.full_map(p.rms_mesh, (z.shape[0], z.shape[1]))
        z /= np.maximum(local, 0.1 * noise) / block
        z -= np.float32(np.median(z[good]))
        lines.destripe(z, good)
        spread = lines.robust_sigma(z[good])  # 1 for independent pixels; more where resampling linked them
        if not np.isfinite(spread) or spread <= 0:
            raise JbvbsError("the frame has no measurable noise")
        z /= np.float32(spread)
        z[~good] = 0
        shortest = float(ctx.params["min_length"]) / p.scale  # analysis px
        # A trail always contains a complete strip of at least a quarter of its length.
        rows = max(MIN_ROWS, 2 ** max(0, math.floor(math.log2(max(1.0, shortest / block / 2)))))
        found: list[_Trail] = []
        cap = int(ctx.params["max_per_frame"])
        limit = float("nan")
        for _ in range(2 * cap):
            ctx.check_cancelled()
            hit = lines.strongest_line(z, good, rows)
            if hit is None:
                break
            threshold = required_sigma(float(ctx.params["false_alarms"]) / n_total, hit.trials, float(ctx.params["min_sigma"]))
            if not np.isfinite(limit):
                limit = threshold * spread * noise / math.sqrt(min(z.shape)) / p.scale
            if hit.significance < threshold:
                break
            c = [lines.binned_to_full(v, block) for v in (hit.segment.x1, hit.segment.y1, hit.segment.x2, hit.segment.y2)]
            t = lines.trace(image.sub, Segment(*c), noise, 1.5 * block + 2, _width(p), image.hidden)
            known = t is not None and any(
                same_line(u.trace.segment, t.segment, 3 * _width(p)) and shared_length(u.trace.segment, t.segment) > 0.5
                for u in found
            )  # the wings of a bright trail can raise a second alarm that leads back to the same trail
            if t is not None and not known and t.snr >= TRACE_SNR and t.segment.length >= shortest:
                sky = None if p.transform is None else t.segment.mapped(p.transform)
                core = int(np.clip(round(1.2 * (t.fwhm if np.isfinite(t.fwhm) else _width(p))), 1, 40))
                contrast, structure = lines.surroundings(image.sub, t.segment, core, image.hidden, noise)
                found.append(_Trail(e, p, t, hit.significance, threshold, hit.trials, sky, contrast=contrast, structure=structure))
                blocked = self._to_binned(lines.lengthen(t.segment, 2.0 * block), block)
                wide = max(1.5, 1.5 * (t.fwhm if np.isfinite(t.fwhm) else _width(p)) / block + 1)
                good &= ~lines.mask_segment(z.shape, blocked, wide)
            # Also hide the strip that raised the alarm, so that the next search finds something else.
            good &= ~lines.mask_segment(z.shape, hit.segment, 2.0)
            if len(found) >= cap:
                return found, limit, True
        return found, limit, False

    @staticmethod
    def _to_binned(seg: Segment, block: int) -> Segment:
        middle = (block - 1) / 2
        return Segment(*((v - middle) / block for v in (seg.x1, seg.y1, seg.x2, seg.y2)))

    # ---- comparison with other frames ------------------------------------------------------------------------
    def _check_neighbours(
        self, ctx: AnalysisContext, exposures: list[Exposure], ps: list[FrameProducts], trails: list[_Trail],
        factors: dict[int, Factor], out: EngineResult, label: str, progress: Callable[[float, str], None],
    ) -> None:  # fmt: skip
        """Measure the light at the same sky and sensor position in other frames, near and far in time."""
        index = {e.id: i for i, e in enumerate(exposures)}
        chosen = sorted(trails, key=lambda t: -t.significance)
        if len(chosen) > MAX_CHECKED:
            out.notes.append(f"{label}: only the {MAX_CHECKED} strongest of {len(chosen)} lines were checked in other frames.")
        jobs: dict[int, list[_Trail]] = {}
        for t in chosen[:MAX_CHECKED]:
            i = index[t.exposure.id]
            for j in compared_with(i, len(ps)):
                jobs.setdefault(j, []).append(t)
        for n, (j, wanted) in enumerate(sorted(jobs.items())):
            e, p = exposures[j], ps[j]
            progress(n / len(jobs), f"Comparing with {e.name}")
            try:
                image = self._prepare(ctx, e, p, self._others(ps, j))
            except (JbvbsError, MemoryError) as exc:
                ctx.check_cancelled()
                ctx.warn(f"{e.name} could not be used for comparison: {exc or 'not enough memory'}")
                continue
            for t in wanted:
                self._look_up(t, e, p, image, factors)
            del image

    @staticmethod
    def _look_up(t: _Trail, e: Exposure, p: FrameProducts, image: _Prepared, factors: dict[int, Factor]) -> None:
        width = t.trace.fwhm if np.isfinite(t.trace.fwhm) else _width(p)
        core = int(np.clip(round(1.2 * width), 1, 40))
        fa, fb = factors.get(t.exposure.id or -1), factors.get(e.id or -1)
        scale = fb.value / fa.value if fa and fb else 1.0
        entry: dict[str, Any] = {"exposure_id": e.id, "name": e.name}
        places: dict[str, Segment | None] = {"sensor": t.trace.segment}
        if t.sky is not None and p.transform is not None:
            places["sky"] = there = t.sky.mapped(invert(p.transform))
            # How far the field moved between the two frames at the trail, across its direction.
            (xm, ym) = t.trace.segment.middle
            entry["moved"] = abs(float(there.coordinates(xm, ym)[1]))
            entry["resolution"] = 2.0 * core
        for name, seg in places.items():
            got = None if seg is None else lines.light_along(image.sub, seg, core, image.hidden)
            if got is not None and got[2] >= 0.5:
                share, err = got[0] * scale / t.trace.per_length, got[1] * scale / t.trace.per_length
                entry[name], entry[f"{name}_err"] = share, err
        t.neighbours.append(entry)

    @staticmethod
    def _verdict(neighbours: list[dict[str, Any]], place: str, margin: float = math.inf, structured: bool = False) -> bool | None:
        """True: present in other frames. False: shown to be absent. None: not decided.

        ``margin`` is the share of its light the line can lose before it falls below the detection limit. When
        another frame certainly shows more than that, the line stands out only because of light that is always there,
        such as a nebula. With three or more frames their middle value counts, and its uncertainty comes from how much
        they differ: beside a nebula the errors of the single values are not to be trusted. With fewer frames one is
        enough to show presence; absence needs two where the background is ``structured``.
        """
        got = [(n[place], n[f"{place}_err"]) for n in neighbours if place in n]
        if not got:
            return None

        def present(share: float, err: float) -> bool:
            return (share >= PRESENT_SHARE and share >= 5 * err) or (share > margin and share >= 3 * err)

        shown = sum(present(*g) for g in got)
        if len(got) < 3:
            absent = sum(share + 2 * err < ABSENT_SHARE for share, err in got)
            return True if shown else False if absent >= (2 if structured else 1) else None
        values = np.array([g[0] for g in got])
        middle = float(np.median(values))
        spread = lines.MAD_TO_SIGMA * float(np.median(np.abs(values - middle)))
        err = 1.25 * max(spread, float(np.median([g[1] for g in got]))) / math.sqrt(len(got))
        if shown >= 2 or middle >= 3 * err and middle >= min(PRESENT_SHARE, margin):
            return True
        return False if middle + 2 * err < ABSENT_SHARE else None

    def _interpret(self, exposures: list[Exposure], trails: list[_Trail]) -> None:
        for t in trails:
            t.features = self._features(t, trails)
            t.kind = classify(t.features)

    def _features(self, t: _Trail, trails: list[_Trail]) -> Features:
        p, seg = t.products, t.trace.segment
        star = _width(p)
        full = lines.chord(seg, p.shape[1], p.shape[0])
        near = max(4.0, 2 * star)
        structured = bool(t.structure >= STRUCTURED)
        # Only frames in which the sky lies elsewhere on the sensor can tell a defect from the sky.
        moved = [n for n in t.neighbours if n.get("moved", 0.0) > n.get("resolution", math.inf)]
        on_sensor = self._verdict(moved or t.neighbours, "sensor", structured=structured)
        on_sky = self._verdict(t.neighbours, "sky", 1 - t.threshold / t.significance, structured)
        parallel, partner = 0, False
        blinks = 1e-3 / max(1, len(trails))
        for u in trails:
            if u is t:
                continue
            other = u.trace.segment
            if u.exposure.id == t.exposure.id:
                beside = angle_between(other.angle, seg.angle) <= 1.5 and not same_line(seg, other, near)
                parallel += beside
                partner |= bool(beside and u.trace.period_fap < blinks)
                continue
            # The same line found independently in any other frame is as good as a measurement next door.
            sky_too = bool(t.sky and u.sky and same_line(t.sky, u.sky, near) and shared_length(t.sky, u.sky) > 0.3)
            if sky_too:
                on_sky = True
            if same_line(seg, other, near) and shared_length(seg, other) > 0.3 and not (sky_too and moved):
                on_sensor = True
        s = p.sources
        good = s["snr"] >= 20
        stretched = good & (s["a"] > 1.5 * s["b"]) & (np.abs((np.degrees(s["theta"]) - seg.angle + 90) % 180 - 90) <= 10)
        a, b = t.trace.taper
        ea, eb = t.trace.taper_err
        flaps = seg.angle % 90
        return Features(
            edges=sum(state == "edge" for state in t.trace.end_states),
            length_in_star_widths=seg.length / star,
            chord_share=min(1.0, seg.length / full.length) if full else 1.0,
            width_ratio=t.trace.fwhm / star,
            tapered=bool(a + 2 * ea < 0.6 and b + 2 * eb < 0.6),
            parallel=parallel,
            visible=t.trace.visible,
            periodic=bool(t.trace.period_fap < blinks),
            blinking_partner=partner,
            axis_angle=min(flaps, 90 - flaps),
            on_sensor=on_sensor,
            on_sky=on_sky,
            field_moved=bool(moved),
            structured=structured,
            contrast=t.contrast,
            bright_star=self._through_bright_star(p, seg, near),
            trailed_stars=float(stretched.sum() / good.sum()) if good.sum() >= 5 else 0.0,
        )

    @staticmethod
    def _through_bright_star(p: FrameProducts, seg: Segment, near: float) -> bool:
        """Does the line run through a saturated star, or one of the five brightest, in the middle part of its length?

        Where so many bright stars exist that any line would meet one, the coincidence means nothing.
        """
        s = p.sources
        bright = np.zeros(len(s), bool)
        bright[:5] = True  # sorted by brightness
        bright |= s["saturated"]
        if not bright.any():
            return False
        chance = bright.sum() * 2 * near * 0.6 * seg.length / (p.shape[0] * p.shape[1])
        along, across = seg.coordinates(s["x"][bright], s["y"][bright])
        middle = (along >= 0.2 * seg.length) & (along <= 0.8 * seg.length)
        return bool(chance < 0.1 and (middle & (np.abs(across) <= near)).any())

    # ---- report ----------------------------------------------------------------------------------------------
    def _chains(self, trails: list[_Trail]) -> list[tuple[list[_Trail], float | None]]:
        """Trails joined where one continues another in a later frame, with the speed in reference px per second."""
        usable = sorted(trails, key=lambda t: (t.exposure.jd_utc_mid or 0.0, -t.significance))
        chains: list[tuple[list[_Trail], float | None]] = []
        taken: set[int] = set()
        for i, t in enumerate(usable):
            if i in taken:
                continue
            chain, speed, last = [t], None, t
            for j in range(i + 1, len(usable)):
                u = usable[j]
                if j in taken or u.exposure.id == last.exposure.id:
                    continue
                a, b = self._seen(last), self._seen(u)
                v = continuation(a, b, 3.0 + 2 * _width(last.products)) if a and b else None
                if v is not None:
                    chain.append(u)
                    taken.add(j)
                    speed, last = v, u
            chains.append((chain, speed))
        return chains

    @staticmethod
    def _seen(t: _Trail) -> Seen | None:
        e = t.exposure
        if t.sky is None or e.jd_utc_mid is None or not e.exposure_s or e.is_stack:
            return None
        return Seen(t.sky, e.exposure_s, e.jd_utc_mid, t.trace.end_states == ("inside", "inside"))

    def _report(
        self, ctx: AnalysisContext, group: FrameGroup, frames: dict[int, FrameProducts], exposures: list[Exposure],
        trails: list[_Trail], out: EngineResult, aside: Counter[str], stack: bool,
    ) -> None:  # fmt: skip
        table = out.tables.setdefault("lines", [])
        kept = [t for t in trails if t.kind not in SET_ASIDE]
        aside.update(t.kind for t in trails if t.kind in SET_ASIDE)
        chains = self._chains(kept)
        sky = SkyMap(ctx.products, exposures, frames, group.reference_id)
        for chain, speed in chains:
            for t in chain:
                assert t.features is not None
                t.uncertain = uncertain(t.features, t.significance, t.threshold)
            if all(t.uncertain for t in chain):  # two doubtful lines do not prove each other
                out.tables["uncertain"] += [self._doubtful(t) for t in chain]
                continue
            if len(chain) > 1:
                for t in chain:
                    assert t.features is not None
                    t.features.continues, t.uncertain = True, False
                    t.kind = classify(t.features)
            out.candidates.append(self._candidate(ctx, chain, speed, sky, stack))
        for t in sorted(trails, key=lambda t: -t.significance):
            if len(table) >= MAX_TABLE_ROWS:
                out.notes.append(f"The table of lines is limited to {MAX_TABLE_ROWS} rows.")
                break
            x1, y1, x2, y2 = self._raw_ends(t)
            table.append(
                {
                    "file": t.exposure.name,
                    "reading": SET_ASIDE.get(t.kind, t.kind),
                    "reported": "no" if t.kind in SET_ASIDE else "uncertain" if t.uncertain else "yes",
                    "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                    "length_px": round(t.trace.segment.length * t.products.scale, 1),
                    "angle_deg": round(t.trace.segment.angle, 3),
                    "width_px": None if not np.isfinite(t.trace.fwhm) else round(t.trace.fwhm * t.products.scale, 2),
                    "sigma": round(t.significance, 1),
                    "required_sigma": round(t.threshold, 2),
                }
            )  # fmt: skip

    def _doubtful(self, t: _Trail) -> dict[str, Any]:
        """One row of the table of uncertain lines, with all that the Candidates page needs to show it."""
        assert t.features is not None
        x1, y1, x2, y2 = self._raw_ends(t)
        shares = [n["sky"] for n in t.neighbours if "sky" in n]
        width = (t.trace.fwhm if np.isfinite(t.trace.fwhm) else _width(t.products)) * t.products.scale
        return {
            "file": t.exposure.name,
            "exposure_id": t.exposure.id,
            "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
            "length_px": round(t.trace.segment.length * t.products.scale, 1),
            "width_px": round(width, 2),
            "sigma": round(t.significance, 1),
            "required_sigma": round(t.threshold, 2),
            "share_in_other_exposures": round(float(np.median(shares)), 2) if shares else None,
            "why": why_uncertain(t.features, len(shares)),
        }  # fmt: skip

    @staticmethod
    def _raw_ends(t: _Trail) -> tuple[float, float, float, float]:
        s = t.trace.segment
        return *t.products.to_raw(s.x1, s.y1), *t.products.to_raw(s.x2, s.y2)

    def _sighting(self, t: _Trail) -> Sighting:
        x1, y1, x2, y2 = self._raw_ends(t)
        width = t.trace.fwhm if np.isfinite(t.trace.fwhm) else _width(t.products)
        return Sighting(
            exposure_id=t.exposure.id or 0,
            x=(x1 + x2) / 2,
            y=(y1 + y2) / 2,
            jd_utc_mid=t.exposure.jd_utc_mid,
            values={
                "length_px": t.trace.segment.length * t.products.scale,
                "angle_deg": t.trace.segment.angle,
                "significance_sigma": t.significance,
                "light_adu_per_px": t.trace.per_length / t.products.scale,
                "first_end": t.trace.end_states[0],
                "second_end": t.trace.end_states[1],
            },
            shape={"type": "line", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": width * t.products.scale},
        )

    def _candidate(
        self, ctx: AnalysisContext, chain: list[_Trail], speed: float | None, sky: SkyMap, stack: bool
    ) -> Candidate:
        t = max(chain, key=lambda t: t.significance)
        f, tr, p, e = t.features, t.trace, t.products, t.exposure
        assert f is not None
        seg, k = tr.segment, p.scale
        # Sky position: the frame's own solution if it has one, otherwise through the aligned frame that does.
        own = SkyMap(ctx.products, [e], {e.id or -1: replace(p, transform=None)}, e.id)
        where, path = (own, seg) if own.wcs is not None else (sky, t.sky)
        ra = dec = angle_sky = None
        if where.wcs is not None and path is not None:
            r, d = where.radec(*path.middle)
            ra, dec = float(r[0]), float(d[0])
            pa = where.position_angle(path.x1, path.y1, path.x2, path.y2)
            angle_sky = None if pa is None else pa % 180.0
        per_px = where.arcsec_per_px or sky.arcsec_per_px  # arcsec per analysis px
        compared = f.on_sky is False
        quality, reasons = grade(f, t.significance, t.threshold, compared, stack)
        category = Category.SATELLITE
        if t.kind == "particle track":
            category, quality = Category.COSMIC_RAY, Quality.LOW
            reasons.append("It is sharper than the stars, which light that came through the telescope cannot be.")
        x1, y1, x2, y2 = self._raw_ends(t)
        whole = tr.end_states == ("inside", "inside")
        return Candidate(
            category=category,
            title=f"{TITLES[t.kind]} in {e.name}" + (f" and {len(chain) - 1} more" if len(chain) > 1 else ""),
            method=(
                f"Known stars hidden, pixels averaged {self._block_text(ctx, p)}, light added along every straight line "
                f"(fast Radon transform). Lines above {t.threshold:.1f} sigma are kept: {t.trials:.2g} overlapping lines "
                f"were tried in this frame, and {ctx.params['false_alarms']:g} false lines are accepted per run. The trail "
                "was then traced on the unaveraged pixels; its ends are where the light drops to half of its mean."
            ),
            quality=quality,
            quality_reasons=reasons,
            sightings=[self._sighting(u) for u in chain],
            dedupe_key=f"trail:{chain[0].exposure.content_id[:12]}:{round(seg.angle)}:{round((x1 + x2) / 80)}:{round((y1 + y2) / 80)}",
            measurements=self._measurements(t, chain, speed, per_px, angle_sky, whole, stack),
            evidence=self._evidence(t, chain, f),
            alternatives=self._alternatives(t.kind, f),
            follow_up=[
                "Look at the trail in the viewer: dashes, colour changes or parallel lines point to an aircraft.",
                "To identify a satellite, compare with orbital elements from the same date (for example from "
                "Heavens-Above or Space-Track), using your site and the exact start time of the exposure.",
                "Exclude or clip the affected frame when stacking.",
            ],
            ra_deg=ra,
            dec_deg=dec,
            suggested_engine="cosmic_ray" if t.kind == "particle track" else None,
            extra={
                "reading": t.kind,
                "ends_raw": [x1, y1, x2, y2],
                "end_states": list(tr.end_states),
                "profile_adu_per_px": [None if v is None else v / k for v in tr.profile],
                "sky_solution_from": where.source,
                "neighbouring_frames": t.neighbours,
            },
        )

    def _block_text(self, ctx: AnalysisContext, p: FrameProducts) -> str:
        n = p.scale * self._prepare_block(p, SEARCH_SIDE * (2 if ctx.params["fine_search"] else 1))
        return f"over {n} x {n} raw pixels"

    @staticmethod
    def _measurements(
        t: _Trail, chain: list[_Trail], speed: float | None, per_px: float | None, angle_sky: float | None, whole: bool,
        stack: bool,
    ) -> list[Measurement]:  # fmt: skip
        tr, k, e = t.trace, t.products.scale, t.exposure
        x1, y1, x2, y2 = SatelliteEngine._raw_ends(t)
        length = tr.segment.length
        err = tr.end_err * math.sqrt(2)
        cut = "" if whole else "The trail leaves the frame or is hidden at an end, so this is only the visible part."
        out = [
            Measurement("First end (x, y)", f"{x1:.1f}, {y1:.1f}", "raw px", note=f"End state: {tr.end_states[0]}."),
            Measurement("Second end (x, y)", f"{x2:.1f}, {y2:.1f}", "raw px", note=f"End state: {tr.end_states[1]}."),
            Measurement("Length", length * k, "raw px", err * k, note=cut),
        ]  # fmt: skip
        if per_px:
            out.append(Measurement("Angular length", length * per_px, "arcsec", err * per_px, note=cut))
        out.append(
            Measurement("Angle in the image", tr.segment.angle, "deg", note="From the +x axis towards +y (downwards on screen).")
        )
        if angle_sky is not None:
            out.append(Measurement("Position angle on the sky", angle_sky, "deg",
                                   note="From north towards east. The direction of travel along the line is unknown."))  # fmt: skip
        if np.isfinite(tr.fwhm):
            star = _width(t.products)
            out += [
                Measurement("Width (FWHM)", tr.fwhm * k, "raw px", tr.fwhm_err * k if np.isfinite(tr.fwhm_err) else None, Provenance.MODELLED),
                Measurement("Width relative to the stars", tr.fwhm / star, "x"),
                Measurement("Peak brightness of the ridge", tr.peak, "ADU per analysis px", None, Provenance.MODELLED),
            ]  # fmt: skip
        out += [
            Measurement("Light per pixel of length", tr.per_length / k, "ADU per raw px of length", tr.per_length_err / k,
                        note="In the analysis plane (green pixels of a colour camera)."),
            Measurement("Total light", tr.flux, "ADU", tr.flux_err, note="Visible parts only."),
        ]  # fmt: skip
        if np.isfinite(tr.modulation):
            out.append(Measurement("Brightness variation along the trail", tr.modulation, "of the mean", note="Beyond the noise."))
        if e.exposure_s and not stack:
            if speed is not None:
                rate = speed * 60
                out.append(Measurement("Speed", rate * (per_px or k), "arcsec/min" if per_px else "raw px/min",
                                       note=f"From the positions in {len(chain)} frames."))  # fmt: skip
            else:
                rate = length / e.exposure_s
                note = "Lower limit: length divided by the exposure time."
                if whole:
                    note += " Equal to the speed if the object was lit during the whole exposure."
                out.append(Measurement("Speed at least", rate * (per_px or k), "arcsec/s" if per_px else "raw px/s", note=note))
            if tr.period_fap < 1e-3:
                out.append(Measurement("Repeating brightness changes: at most", e.exposure_s * tr.period_px / length, "s",
                                       note=f"Spacing {tr.period_px * k:.0f} raw px, chance {tr.period_fap:.1e}. Upper "
                                            "limit, because the crossing may have been shorter than the exposure."))  # fmt: skip
        return out

    @staticmethod
    def _evidence(t: _Trail, chain: list[_Trail], f: Features) -> list[Evidence]:
        tr = t.trace
        out = [Evidence(f"Measured on the original pixels of {t.exposure.name}.", Provenance.OBSERVED)]
        reach = {0: "Neither end reaches", 1: "One end reaches", 2: "Both ends reach"}[min(2, f.edges)]
        out.append(Evidence(f"{reach} the border of the frame; the trail covers {100 * f.chord_share:.0f} % of the possible path."))
        if np.isfinite(f.width_ratio):
            out.append(Evidence(f"Its width is {f.width_ratio:.2f} times that of the stars."))
        for n in t.neighbours:
            for place, text in (("sky", "sky position"), ("sensor", "sensor position")):
                if place in n:
                    out.append(Evidence(
                        f"In {n['name']} the same {text} shows {100 * n[place]:.0f} +/- {100 * n[place + '_err']:.0f} % of this light."
                    ))  # fmt: skip
        if f.on_sensor is None and f.on_sky is None:
            out.append(Evidence("No other frame could be used to test whether the line repeats."))
        if all(np.isfinite(v) for v in tr.taper):
            out.append(Evidence(
                f"Brightness of the outer sixths relative to the middle: {tr.taper[0]:.2f} and {tr.taper[1]:.2f}."
            ))  # fmt: skip
        if np.isfinite(f.visible):
            out.append(Evidence(f"Light is detected along {100 * f.visible:.0f} % of the length."))
        if f.periodic:
            out.append(Evidence(f"The brightness repeats along the trail (chance {tr.period_fap:.1e})."))
        if f.parallel:
            out.append(Evidence(f"{f.parallel} other line(s) in this frame run in the same direction."))
        if f.bright_star:
            out.append(Evidence("The line passes through one of the brightest stars, as a diffraction spike would."))
        if len(chain) > 1:
            out.append(Evidence(f"Collinear trails with matching speed in {', '.join(u.exposure.name for u in chain)}."))
        return out

    @staticmethod
    def _alternatives(kind: str, f: Features) -> list[str]:
        texts = {
            "satellite": "A satellite, rocket body or piece of debris (the most common cause of such trails)",
            "aircraft": "An aircraft: broad because it is out of focus, or several parallel lines from its lights",
            "meteor": "A meteor: brightens and fades within one exposure",
            "particle track": "A cosmic-ray or radioactivity track in the sensor",
        }
        out = [v for k, v in texts.items() if k != kind and (k != "particle track" or f.edges == 0)]
        if f.edges == 0:
            out.append("A fast near-Earth asteroid, if the same motion continues in the next frames")
        if f.parallel:
            out.append("Several satellites of one launch travelling together")
        if f.on_sky is None:
            out.append("A diffraction spike, a galaxy seen edge-on or a sensor defect, because no comparison was possible")
        return out
