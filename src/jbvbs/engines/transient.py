"""Sources that are there for part of the time: within one night, or on one night and not on another."""

from __future__ import annotations

import gc
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import sep
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import norm

from ..core import hardware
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
from ..imaging import background
from ..imaging.registration import RegistrationError, apply_transform, invert, match_stars
from ..imaging.residuals import (
    KnownSky,
    Leftovers,
    SkyMap,
    flux_factors,
    leftovers,
    limiting_flux,
    match_radius,
    near_bright,
    optional,
    typical_fwhm,
)
from ..imaging.sources import THRESHOLD_SIGMA, detect, registration_list, shape_summary, star_like
from ..imaging.types import FrameGroup, FrameProducts
from ..imaging.warp import warp_to_reference
from ..photometry.measure import clipped_sky, gather, ring_offsets
from .base import AnalysisContext, Engine, Param
from .common import report_frames
from .discovery import cluster, repeats_needed
from .moving import fit_motion, split_sessions

MIN_ON = MIN_OFF = 3  # frames with and without the source: fewer are cosmic rays, flashes and lost detections
SAFE_SNR = 12.0  # a star this strong should never be missed, so its absence means something
MAX_TESTED = 5000  # stars of the combined image tested for disappearing, brightest first
MAX_MEASURED = 40  # positions per night measured again on the pixels
GONE_SHARE = 0.3  # brightness left while "absent"; with more it is a variable star, not a transient
MIN_NIGHT_FRAMES = 3  # with fewer, the average cannot reject a satellite trail or cosmic ray
MAX_NIGHTS = 10  # other nights compared with the deepest one
MIN_CALIBRATORS = 8  # stars that set the relative brightness of two nights
WIDTH = "Width relative to the stars"
TOO_SHARP = 0.5  # times the width of the stars: the air and the telescope blur every real source as much as a star
MAX_WIDTH_RATIO = 2.0  # nights whose star widths differ by more cannot be matched without large residuals
RESIDUAL_SHARE = 0.10  # imperfect matching of star images leaves up to this share of a star's light


# ---- presence in time -----------------------------------------------------------------------------------------
def block_chance(n: int, k: int, span: int) -> float:
    """Chance that ``k`` frames picked at random among ``n`` all fall within some run of ``span`` frames.

    Sum over the n - span + 1 possible runs, hence an upper limit.
    """
    if not 0 < k <= span <= n:
        return 1.0
    return min(1.0, (n - span + 1) * math.comb(span, k) / math.comb(n, k))


@dataclass(slots=True, frozen=True)
class Pattern:
    """How the sightings are arranged among the frames that should show the source."""

    on: np.ndarray  # frames of the source's active block in which it was seen
    off: np.ndarray  # frames outside the block
    chance: float
    kind: str  # "present for part" | "missing for part"


def time_pattern(seen: np.ndarray, expected: np.ndarray) -> Pattern | None:
    """Is a source seen, or missing, in one block of the session? None with too few frames of either sort.

    ``expected`` marks the frames in which it should be visible; all others carry no information.
    """
    frames = np.flatnonzero(expected | seen)
    state = seen[frames]
    n = len(frames)
    on, off = np.flatnonzero(state), np.flatnonzero(~state)
    if len(on) < MIN_ON or len(off) < MIN_OFF:
        return None
    present = block_chance(n, len(on), int(on[-1] - on[0]) + 1)
    absent = block_chance(n, len(off), int(off[-1] - off[0]) + 1)
    if present <= absent:
        outside = off[(off < on[0]) | (off > on[-1])]
        if len(outside) < MIN_OFF:
            return None
        return Pattern(frames[on], frames[outside], min(1.0, 2 * present), "present for part")
    outside = on[(on < off[0]) | (on > off[-1])]
    if len(outside) < MIN_ON:
        return None
    return Pattern(frames[outside], frames[off], min(1.0, 2 * absent), "missing for part")


def mean_level(values: np.ndarray, errors: np.ndarray) -> tuple[float, float, int]:
    """Weighted mean, its error (enlarged if the values scatter more than their errors) and the number used."""
    ok = np.isfinite(values) & np.isfinite(errors) & (errors > 0)
    n = int(ok.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    w = 1.0 / errors[ok] ** 2
    mean = float((w * values[ok]).sum() / w.sum())
    err = float(1.0 / math.sqrt(w.sum()))
    if n > 1:
        err *= max(1.0, math.sqrt(float((w * (values[ok] - mean) ** 2).sum()) / (n - 1)))
    return mean, err, n


def forced_flux(data: np.ndarray, x: np.ndarray, y: np.ndarray, radius: float, fwhm: float) -> tuple[np.ndarray, np.ndarray]:
    """(light, error) within ``radius`` of given places, whether or not anything is there. NaN near the border."""
    h, w = data.shape
    inner = max(2.5 * fwhm, radius + 1)
    outer = math.sqrt(inner**2 + 300 / math.pi)  # about 300 sky pixels
    flux, err = np.full(len(x), np.nan), np.full(len(x), np.nan)
    ok = (x >= radius + 1) & (y >= radius + 1) & (x <= w - 2 - radius) & (y <= h - 2 - radius)
    if not ok.any():
        return flux, err
    sky, scatter, count = clipped_sky(gather(data, x[ok], y[ok], *ring_offsets(inner, outer), np.nan))
    # subpix=0 is the exact overlap. The sky is still in this image, so an area that is wrong by a fraction of a pixel
    # would add that fraction of the sky level, differently at every position.
    total, _, _ = sep.sum_circle(data, x[ok], y[ok], radius, subpix=0)
    area = math.pi * radius**2
    flux[ok] = total - sky * area
    err[ok] = scatter * np.sqrt(area + area**2 / np.maximum(count, 1))
    return flux, err


# ---- comparing two averaged images --------------------------------------------------------------------------------
@dataclass(slots=True)
class Difference:
    """Night B minus night A on A's pixels, brightness on A's scale. Sources that appeared are positive."""

    image: np.ndarray
    invalid: np.ndarray
    rms: np.ndarray
    fwhm: float  # common star width after matching
    radius: float  # aperture
    aperture_sigma: float  # noise of aperture sums on empty sky, where rms has its median value
    typical_rms: float
    scale: float  # B's fluxes were multiplied by this
    scale_scatter: float  # star-to-star scatter of that factor
    n_calibrators: int

    def faintest(self, limit: float) -> float:
        """Flux that is both ``limit`` sigma in the aperture and certain to pass the detection step."""
        return max(limit * self.aperture_sigma, detection_flux(self.typical_rms, self.fwhm))


@dataclass(slots=True)
class Residual:
    x: float  # px of night A's reference
    y: float
    flux: float  # always positive
    err: float
    snr: float
    fwhm: float
    host: str = ""  # what lies at the same place in the image without the source


def detection_flux(rms: float, fwhm: float) -> float:
    """Flux of a Gaussian star whose five brightest pixels all exceed the detection threshold.

    Detection needs five touching pixels above the threshold, which is often stricter than the aperture limit. In the
    worst case, a star centred on a pixel corner, the fifth pixel lies sqrt(2.5) px from the centre. The smoothing
    inside SEP helps faint stars and is ignored, so fainter ones may be found too.
    """
    variance = (fwhm / 2.3548) ** 2
    return THRESHOLD_SIGMA * rms * 2 * math.pi * variance * math.exp(2.5 / (2 * variance))


def broaden(image: np.ndarray, invalid: np.ndarray, fwhm: float, target: float) -> None:
    """Blur in place to a larger star width. Widths of Gaussian images add in quadrature."""
    if target**2 - fwhm**2 < 0.1:  # less than 0.3 px of blur changes nothing measurable
        return
    image[invalid] = 0
    gaussian_filter(image, math.sqrt(target**2 - fwhm**2) / 2.3548, output=image)


def isolated(x: np.ndarray, y: np.ndarray, flux: np.ndarray, distance: float, share: float) -> np.ndarray:
    """True for sources without a neighbour of at least ``share`` of their light within ``distance``."""
    if len(x) < 2:
        return np.ones(len(x), bool)
    k = min(4, len(x))
    d, j = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=k)
    return ~((d[:, 1:] < distance) & (flux[j[:, 1:]] > share * flux[:, None])).any(axis=1)


def judge_residual(flux: float, host_a: float, host_b: float, wings: float, host_width: float) -> str:
    """What a residual is, from the light of the stars at (host) and around (wings) its place.

    host_a / host_b: flux of the source at the same place in the image without / with the extra light, 0 if none.
    wings: flux of the brightest neighbour within three star widths. host_width: width relative to the stars.
    """
    brightest = max(host_a, host_b)
    if host_a > 0 and flux < RESIDUAL_SHARE * brightest:
        return "star residual"
    if wings > 0 and flux < 0.3 * RESIDUAL_SHARE * wings:
        return "star residual"
    if host_a > 0.2 * flux:
        # Something was there already. A star that brightened is a variable star; an extended source may be a galaxy
        # with something new in front of it or inside it.
        return "on extended source" if host_width > 1.5 else "brightness change"
    return "new"


# ---- rating -------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Finding:
    """Everything the rating uses. NaN or None means "not measured"."""

    snr: float  # difference between present and absent, in sigma
    limit: float
    n_on: int  # frames in which it was detected individually
    left_share: float = 0.0  # brightness while absent, relative to while present
    width_ratio: float = 1.0
    sensor_separable: bool = True  # the field moved enough to exclude a defect
    moving: bool = False
    opposite: int = 0  # findings of the opposite sign in the same comparison
    same: int = 1
    on_extended: bool = False
    weak_night: bool = False  # one of the averages has very few frames


def grade(f: Finding) -> tuple[str, list[str]]:
    """High needs a wide margin, detection in several single frames and no unresolved ordinary explanation."""
    reasons = [f"The change in brightness is {f.snr:.0f} sigma; {f.limit:.1f} was required."]
    weak: list[str] = []
    if f.snr < 1.5 * f.limit:
        weak.append("the margin over the detection limit is small")
    if f.n_on >= MIN_ON:
        reasons.append(f"It was detected separately in {f.n_on} exposures.")
    else:
        weak.append("it was not detected in at least three single exposures")
    if not 0.6 <= f.width_ratio <= 1.6:
        weak.append(f"its width is {f.width_ratio:.2f} times that of the stars")
    if not f.sensor_separable:
        weak.append("the field hardly moved on the sensor, so a hot or flickering pixel is not excluded")
    if f.moving:
        weak.append("its position shifts with time, which points to a slowly moving object")
    if f.opposite:
        weak.append(f"the same comparison gave {f.opposite} source(s) of the opposite sign, which hints at false detections")
    if f.on_extended:
        weak.append("it lies on an extended source, where subtraction is less reliable")
    if f.weak_night:
        weak.append("one of the averaged images has fewer than ten frames")
    reasons += [f"Weakness: {t}." for t in weak]
    if f.moving or len(weak) >= 3 or f.opposite > f.same:
        return Quality.LOW, reasons
    return (Quality.HIGH if not weak else Quality.MEDIUM), reasons


# ---- working data ---------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Night:
    number: int  # 1-based, for the user
    group: FrameGroup
    frames: dict[int, FrameProducts] = field(default_factory=dict)

    @property
    def date(self) -> str:
        return (self.group.exposures[0].date_obs or "unknown date")[:10]

    @property
    def text(self) -> str:
        return f"night {self.number} ({self.date})"


@dataclass(slots=True)
class _Match:
    """Single-frame detections at one place."""

    exposures: list[Exposure]
    products: list[FrameProducts]
    rows: list[np.void | None]  # the detection, or None
    x: np.ndarray  # expected position in each frame, analysis px
    y: np.ndarray
    ref_xy: np.ndarray  # [detections, 2] measured positions, reference px
    drift: float  # how far the place moved across the sensor, px

    @property
    def n_seen(self) -> int:
        return sum(r is not None for r in self.rows)

    def moving(self) -> bool:
        """Does the position change with time by more than its errors?"""
        seen = [i for i, r in enumerate(self.rows) if r is not None]
        t = np.array([(self.exposures[i].jd_utc_mid or np.nan) * 1440.0 for i in seen])
        if len(seen) < 4 or not np.isfinite(t).all() or np.ptp(t) <= 0:
            return False
        rows = [self.rows[i] for i in seen]
        err = np.array([math.hypot(0.6 * float(r["fwhm"]) / max(float(r["snr"]), 1.0), 0.2) for r in rows])  # type: ignore[index]
        m = fit_motion(t, self.ref_xy[:, 0], self.ref_xy[:, 1], err)
        inflate = max(1.0, math.sqrt(m.chi2 / (2 * len(seen) - 4)))
        return m.speed > 5 * m.v_err * inflate and m.speed * float(np.ptp(t)) > 1.0


def look_in_frames(
    exposures: Sequence[Exposure], frames: dict[int, FrameProducts], x: float, y: float, radius: float
) -> _Match:
    """The nearest detection to one reference position in every aligned frame."""
    use = [e for e in exposures if e.id in frames and frames[e.id].transform is not None]
    products = [frames[e.id] for e in use if e.id is not None]
    rows: list[np.void | None] = []
    xs, ys, found = [], [], []
    for p in products:
        assert p.transform is not None
        px, py = apply_transform(invert(p.transform), x, y)
        xs.append(float(px))
        ys.append(float(py))
        s = p.sources
        hit = None
        if len(s):
            d = np.hypot(s["x"] - px, s["y"] - py)
            i = int(np.argmin(d))
            if d[i] <= radius:
                hit = s[i]
                found.append(apply_transform(p.transform, float(s["x"][i]), float(s["y"][i])))
        rows.append(hit)
    ax, ay = np.array(xs), np.array(ys)
    drift = float(np.hypot(np.ptp(ax), np.ptp(ay))) if len(ax) else 0.0
    return _Match(use, products, rows, ax, ay, np.array(found, float).reshape(-1, 2), drift)


ALTERNATIVES = [
    "A variable star that is fainter than the detection limit most of the time",
    "An asteroid near its stationary point, which hardly moves for hours",
    "A reflection of a bright star inside the telescope; it shifts when the pointing changes and is usually out of focus",
    "A hot or flickering pixel, if the field did not move on the sensor",
    "Sunlight glinting off a distant, slowly moving satellite",
]
FOLLOW_UP = [
    "Look at the original exposures at this place, with and without the source.",
    "Check the place in a sky survey image (for example Pan-STARRS or DSS) and in Gaia, VSX and SIMBAD.",
    "Check MPChecker or SkyBoT for a known asteroid, and take new exposures an hour later to see whether it moved.",
    "Check the Transient Name Server for reported objects. Report nothing before all of these have been ruled out.",
]


class TransientEngine(Engine):
    key = "transient"
    version = "1.2"
    title = "Flashes and new sources"
    summary = "Finds star-like sources that are visible for only part of a session, or on one night and not on another."
    description = (
        "Within a night, every source is followed from exposure to exposure. One that is seen in a single block of frames "
        "and missing in the others, although it should have been visible, is measured again on the pixels of every frame. "
        "Between nights, the exposures of each night are averaged, aligned, brought to the same star width and brightness "
        "scale and subtracted. Star-like remains that are not explained by a star at the same place are reported. Sources "
        "of the opposite sign show how many of them could be false."
    )
    min_exposures = 2
    params = (
        Param("min_snr", "Faintest detection in one exposure (signal-to-noise)", 7.0,
              "Used when following sources from frame to frame within a night.", 5.0, 50.0),
        Param("diff_sigma", "Threshold for differences (sigma)", 6.0,
              "How strongly a source must stand out in the subtracted image, or between frames with and without it. Raised "
              "automatically for the number of places tested.", 5.0, 50.0),
        Param("false_alarms", "Accepted false findings per comparison", 0.01,
              "Average number of findings that pure random noise may give. Lower is stricter.", 1e-6, 1.0),
        Param("compare_nights", "Compare nights", True, "Subtract the averages of different nights of the same field."),
        Param("max_candidates", "Most findings to list per field", 30, "The strongest come first.", 1, 500),
    )  # fmt: skip

    def run(self, ctx: AnalysisContext) -> EngineResult:
        out = EngineResult(
            limitations=[
                "Not yet tested on real exposures of known transients.",
                "Only the user's own images are compared. A new object that is present in all of them, such as a supernova "
                "photographed on a single night, cannot be told from a normal star. That needs a catalogue or an older image.",
                "Events shorter than three exposures are not reported: in single frames they cannot be told from cosmic "
                "rays, satellites and noise.",
                "Nothing can be found close to saturated stars, and changes of less than about a tenth of a star's light "
                "are left to the variable-star module.",
                "Fields taken with different cameras, filters or image sizes are not compared with each other.",
            ]
        )
        ctx.progress(0.0, "Grouping exposures")
        groups = ctx.products.groups(ctx.exposures)
        done = 0
        reasons: list[str] = []
        for i, group in enumerate(groups):
            sub = ctx.subprogress(i / len(groups), (i + 1) / len(groups))
            try:
                done += self._group(ctx, group, out, sub)
            except InsufficientData as exc:
                reasons.append(f"{group.label}: {exc}")
                out.notes.append(f"{group.label}: not analysed. {exc}")
            finally:
                report_frames(ctx, group, out)
        if not done:
            raise InsufficientData(
                "This search needs either at least six dated exposures of one field in one night, or the same field on "
                "two nights with the same equipment. " + " ".join(reasons or out.notes[:3])
            )
        out.summary.insert(0, Measurement("Sources reported", len(out.candidates)))
        out.summary.insert(1, Measurement("Comparisons made", done, note="Nights followed frame by frame plus pairs of nights."))
        ctx.progress(1.0, "Search for transient events finished")
        return out

    # ---- one group ---------------------------------------------------------------------------------------------------
    def _group(
        self, ctx: AnalysisContext, group: FrameGroup, out: EngineResult, progress: Callable[[float, str], None]
    ) -> int:
        dated = group.dated
        if len(dated) < len(group.exposures):
            out.notes.append(f"{group.label}: {len(group.exposures) - len(dated)} frame(s) without a valid time were not used.")
        if not dated:
            raise InsufficientData("No exposure has a valid time.")
        stack = group.exposures[0].is_stack
        parts = split_sessions(np.array([e.jd_utc_mid for e in dated], float), ctx.settings.session_gap_hours)
        nights: list[_Night] = []
        for n, members in enumerate(parts):
            exposures = [dated[i] for i in members]
            if len(parts) == 1 and len(exposures) == len(group.exposures):
                nights.append(_Night(1, group))  # shares the averaged image with the other modules
            else:
                first = exposures[0].content_id[:8] or str(n)
                label = f"{group.label}, night {n + 1}"
                nights.append(_Night(n + 1, FrameGroup(f"{group.key}-{first}", label, exposures, group.filter, group.camera)))
        least = MIN_NIGHT_FRAMES
        comparable = [n for n in nights if len(n.group.exposures) >= least]
        compare = not stack and bool(ctx.params["compare_nights"]) and len(comparable) >= 2
        share = 0.5 if compare else 1.0
        found: list[tuple[float, Candidate]] = []
        done = 0
        if stack:
            out.notes.append(f"{group.label}: stacked images were not followed frame by frame, because changes are averaged away in them, "
                             "and they are never compared between nights either: stacks are not used to look for changes in brightness.")
        else:
            for i, night in enumerate(nights):
                a, b = share * i / len(nights), share * (i + 1) / len(nights)
                sub = lambda f, m="", a=a, b=b: progress(a + (b - a) * f, m)  # noqa: E731
                if len(night.group.exposures) < MIN_ON + MIN_OFF:
                    out.notes.append(f"{night.group.label}: too few exposures to follow sources within the night.")
                    continue
                try:
                    found += self._within(ctx, night, out, sub)
                    done += 1
                except InsufficientData as exc:
                    out.notes.append(f"{night.group.label}: not followed frame by frame. {exc}")
                except (JbvbsError, MemoryError) as exc:
                    ctx.check_cancelled()
                    ctx.warn(f"{night.group.label}: not followed frame by frame ({exc or 'not enough memory'}).")
        if compare:
            gc.collect()
            more, pairs = self._between(ctx, group, comparable, out, lambda f, m="": progress(share + (1 - share) * f, m))
            found += more
            done += pairs
        elif stack:
            pass  # said above
        elif len(nights) < 2:
            out.notes.append(
                f"{group.label}: all exposures come from one night, so nothing could be compared with an earlier or later "
                "image. A source that was there all the time would not be noticed. Observe the field again on another night."
            )
        elif not ctx.params["compare_nights"]:
            out.notes.append(f"{group.label}: the comparison between nights was switched off.")
        else:
            out.notes.append(
                f"{group.label}: nights were not compared, because fewer than two of them have at least {least} exposures."
            )
        found.sort(key=lambda sc: -sc[0])
        cap = int(ctx.params["max_candidates"])
        out.candidates += [c for _, c in found[:cap]]
        if len(found) > cap:
            out.notes.append(f"{group.label}: {len(found) - cap} weaker findings are not listed.")
        return done

    # ---- within one night ------------------------------------------------------------------------------------------------
    def _within(
        self, ctx: AnalysisContext, night: _Night, out: EngineResult, progress: Callable[[float, str], None]
    ) -> list[tuple[float, Candidate]]:
        group, label = night.group, night.group.label
        frames = ctx.products.register(group, lambda f, m="": progress(0.35 * f, m))
        dated = [e for e in group.exposures if e.jd_utc_mid is not None and e.id in frames and frames[e.id].transform is not None]
        if len(dated) < MIN_ON + MIN_OFF:
            raise InsufficientData(f"Only {len(dated)} dated exposures could be aligned; {MIN_ON + MIN_OFF} are needed.")
        known = KnownSky.of(ctx.products.master(group, lambda f, m="": progress(0.35 + 0.35 * f, m)))
        reference = next(e for e in group.exposures if e.id == group.reference_id)
        factors = flux_factors(dated, frames, reference)
        progress(0.72, "Following sources from frame to frame")
        left = leftovers(dated, frames, factors, known, float(ctx.params["min_snr"]))
        if left is None:
            raise InsufficientData("The star size could not be measured.")
        n = len(left.exposures)
        radius = match_radius(left.fwhm)
        area = float(known.covered.size)

        # Places to test: unexplained detections that repeat, and stars of the combined image.
        need = repeats_needed(len(left.x), n, area, radius)
        points = np.column_stack([left.x, left.y])
        spots, fluxes, new = [], [], []
        for members in cluster(points, radius):
            if len(np.unique(left.frame[members])) >= need:
                spots.append(np.median(points[members], axis=0))
                fluxes.append(float(np.median(left.flux[members])))
                new.append(True)
        s = known.sources
        steady = star_like(s) & ~s["saturated"] & isolated(s["x"], s["y"], s["flux"], 3 * left.fwhm, 0.3)
        steady &= ~near_bright(s["x"], s["y"], s, left.fwhm)
        chosen = np.flatnonzero(steady)[:MAX_TESTED]  # brightest first
        if steady.sum() > MAX_TESTED:
            out.notes.append(f"{label}: only the {MAX_TESTED} brightest of {int(steady.sum())} stars were tested for disappearing.")
        xy = np.concatenate([np.array(spots, float).reshape(-1, 2), np.column_stack([s["x"][chosen], s["y"][chosen]])])
        flux = np.concatenate([np.array(fluxes, float), s["flux"][chosen].astype(float)])
        is_new = np.concatenate([np.array(new, bool), np.zeros(len(chosen), bool)])
        seen, expected = self._presence(ctx, left, known, xy, flux, radius)
        patterns = {i: p for i in range(len(xy)) if (p := time_pattern(seen[i], expected[i])) is not None}
        limit_p = float(ctx.params["false_alarms"]) / max(1, len(patterns))
        good = sorted((i for i, p in patterns.items() if p.chance <= limit_p), key=lambda i: patterns[i].chance)
        good = [i for n, i in enumerate(good) if all(np.hypot(*(xy[i] - xy[j])) > radius for j in good[:n])]
        out.notes.append(
            f"{label}: {len(xy)} places were followed through {n} exposures; {len(patterns)} were seen in some and missing in "
            f"others at least three times, and {len(good)} of these in one block rather than at random."
        )
        if len(good) > MAX_MEASURED:
            out.notes.append(f"{label}: only the {MAX_MEASURED} clearest of these were measured on the pixels.")
            good = good[:MAX_MEASURED]
        found: list[tuple[float, Candidate]] = []
        dropped = {"changed": 0, "unclear": 0, "sharp": 0}
        if good:
            values, errors = self._measure(ctx, left, xy[good], lambda f, m="": progress(0.75 + 0.23 * f, m))
            sky = SkyMap(ctx.products, group.exposures, frames, group.reference_id)
            limit = max(float(ctx.params["diff_sigma"]), float(norm.isf(limit_p)))
            for k, i in enumerate(good):
                pattern = patterns[i]
                on = mean_level(values[k, pattern.on], errors[k, pattern.on])
                off = mean_level(values[k, pattern.off], errors[k, pattern.off])
                change, err = on[0] - off[0], math.hypot(on[1], off[1])
                if on[2] < 2 or off[2] < 2 or not change >= limit * err:
                    dropped["unclear"] += 1
                elif off[0] - 2 * off[1] > GONE_SHARE * on[0]:
                    dropped["changed"] += 1
                else:
                    strength, cand = self._session_candidate(
                        night, left, sky, xy[i], radius, pattern, values[k], errors[k], on, off, limit, bool(is_new[i])
                    )  # fmt: skip
                    if next(m.value for m in cand.measurements if m.name == WIDTH) < TOO_SHARP:
                        dropped["sharp"] += 1
                    else:
                        found.append((strength, cand))
        if dropped["changed"]:
            out.notes.append(
                f"{label}: {dropped['changed']} source(s) became fainter without disappearing. Variable stars examines those."
            )
        if dropped["sharp"]:
            out.notes.append(
                f"{label}: {dropped['sharp']} source(s) were left out because they are less than half as wide as the stars. Hot pixels look "
                "like that, and seem to come and go when the telescope shifts once."
            )
        if dropped["unclear"]:
            out.notes.append(f"{label}: {dropped['unclear']} source(s) showed no clear change when measured on the pixels.")
        depth = float(np.median([limiting_flux(p, f.value, SAFE_SNR) for p, f in zip(left.products, left.factors, strict=True)]))
        if not found:
            out.notes.append(
                f"{label}: no source was found that is present for only part of the night. Sources brighter than about "
                f"{depth:.3g} ADU per exposure would have been noticed if they appeared or vanished for at least {max(need, MIN_ON)} exposures."
            )
        out.summary += [
            Measurement(f"{label}: places followed", len(xy)),
            Measurement(f"{label}: faintest source followed safely", depth, "ADU per exposure", note=f"Signal-to-noise {SAFE_SNR:g}."),
        ]
        return found

    @staticmethod
    def _presence(
        ctx: AnalysisContext, left: Leftovers, known: KnownSky, xy: np.ndarray, flux: np.ndarray, radius: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """(seen, expected), both [places, frames]. Expected: inside the frame and bright enough not to be missed."""
        seen = np.zeros((len(xy), len(left.exposures)), bool)
        expected = np.zeros_like(seen)
        if len(xy) == 0:
            return seen, expected
        ix, iy = np.rint(xy[:, 0]).astype(int), np.rint(xy[:, 1]).astype(int)
        h, w = known.covered.shape
        covered = known.covered[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
        for f, (p, factor) in enumerate(zip(left.products, left.factors, strict=True)):
            ctx.check_cancelled()
            assert p.transform is not None
            px, py = apply_transform(invert(p.transform), xy[:, 0], xy[:, 1])
            inside = (px >= 10) & (py >= 10) & (px <= p.shape[1] - 11) & (py <= p.shape[0] - 11)
            limit = limiting_flux(p, factor.value, SAFE_SNR)
            if np.isfinite(limit):
                expected[:, f] = inside & covered & (flux >= limit)
            if len(p.sources):
                tree = cKDTree(np.column_stack([p.sources["x"], p.sources["y"]]))
                d, _ = tree.query(np.column_stack([px, py]))
                seen[:, f] = inside & (d <= 1.5 * radius)
        return seen, expected

    @staticmethod
    def _measure(
        ctx: AnalysisContext, left: Leftovers, xy: np.ndarray, progress: Callable[[float, str], None]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Light at fixed places in every frame, from the original pixels, at the reference frame's level."""
        shape = (len(xy), len(left.exposures))
        values, errors = np.full(shape, np.nan), np.full(shape, np.nan)
        for f, (e, p, factor) in enumerate(zip(left.exposures, left.products, left.factors, strict=True)):
            progress(f / shape[1], f"Measuring {e.name}")
            assert p.transform is not None
            px, py = apply_transform(invert(p.transform), xy[:, 0], xy[:, 1])
            try:
                frame = ctx.products.frame(e, p.plane)
            except (JbvbsError, MemoryError) as exc:
                ctx.check_cancelled()
                ctx.warn(f"{e.name} could not be read again: {exc or 'not enough memory'}")
                continue
            # The aperture follows the frame's own star width, so changing focus does not look like a changing source.
            width = p.fwhm_px if np.isfinite(p.fwhm_px) else left.fwhm
            flux, err = forced_flux(frame.data, px, py, max(1.5, 1.2 * width), width)
            values[:, f], errors[:, f] = flux * factor.value, err * factor.value
        return values, errors

    def _session_candidate(
        self, night: _Night, left: Leftovers, sky: SkyMap, xy: np.ndarray, radius: float, pattern: Pattern,
        values: np.ndarray, errors: np.ndarray, on: tuple[float, float, int], off: tuple[float, float, int], limit: float,
        is_new: bool,
    ) -> tuple[float, Candidate]:  # fmt: skip
        x, y = float(xy[0]), float(xy[1])
        frames = {e.id: p for e, p in zip(left.exposures, left.products, strict=True) if e.id is not None}
        shown = [left.exposures[i] for i in pattern.on]
        match = look_in_frames(shown, frames, x, y, 1.5 * radius)
        snr = (on[0] - off[0]) / math.hypot(on[1], off[1])
        finding = Finding(
            snr=snr, limit=limit, n_on=match.n_seen, left_share=off[0] / on[0], width_ratio=_width_ratio(match),
            sensor_separable=match.drift >= 2.0, moving=match.moving(),
        )  # fmt: skip
        quality, reasons = grade(finding)
        if pattern.kind == "present for part":
            reasons.insert(1, f"It is confined to one block of exposures; chance of that arrangement {pattern.chance:.1e}.")
        else:
            reasons.insert(1, f"It is missing in one block of exposures; chance of that arrangement {pattern.chance:.1e}.")
        by_frame = {e.id: (values[i], errors[i]) for i, e in enumerate(left.exposures)}
        sightings = _sightings(match, by_frame)
        ra, dec = sky.radec(x, y)
        rx, ry = sightings[0].x, sightings[0].y
        first, last = shown[0], shown[-1]
        return snr, Candidate(
            category=Category.TRANSIENT,
            title=f"Source present in part of the session near ({rx:.0f}, {ry:.0f})",
            method=(
                "Sources were followed through all aligned exposures of the night. One counts as missing only where a star of "
                f"its brightness should reach signal-to-noise {SAFE_SNR:g}. Its light was then measured at the same sky position "
                f"in every exposure. The difference had to reach {limit:.1f} sigma, with less than {100 * GONE_SHARE:.0f} % left."
            ),
            quality=quality,
            quality_reasons=reasons,
            sightings=sightings,
            dedupe_key=f"transient:{first.content_id[:12]}:{round((rx or 0) / 8)}:{round((ry or 0) / 8)}",
            measurements=[
                Measurement("Exposures with the source", len(pattern.on)),
                Measurement("Exposures without it that should show it", len(pattern.off)),
                Measurement("Brightness while present", on[0], "ADU per exposure", on[1], note="Reference frame level."),
                Measurement("Brightness while absent", off[0], "ADU per exposure", off[1], note="Measured at the same place."),
                Measurement("First exposure showing it (mid-time)", first.jd_utc_mid, "JD (UTC)"),
                Measurement("Last exposure showing it (mid-time)", last.jd_utc_mid, "JD (UTC)"),
                Measurement(WIDTH, finding.width_ratio, "x"),
            ],
            evidence=[
                Evidence(f"Seen from {first.name} to {last.name}.", Provenance.OBSERVED),
                Evidence(f"The place moved by {match.drift:.1f} analysis px across the sensor while the source was visible."),
                Evidence(
                    "No star of the night's combined image explains it."
                    if is_new
                    else "It is bright enough on average to appear in the night's combined image."
                ),
            ],
            alternatives=["A passing cloud, a dust spot or a satellite hiding a normal star", *ALTERNATIVES]
            if pattern.kind == "missing for part" else list(ALTERNATIVES),
            follow_up=list(FOLLOW_UP),
            ra_deg=optional(ra[0]),
            dec_deg=optional(dec[0]),
            suggested_engine="moving_object" if finding.moving else None,
            extra={"group": night.group.key, "kind": pattern.kind, "sky_solution_from": sky.source,
                   "light_curve": [{"exposure_id": e.id, "jd_utc_mid": e.jd_utc_mid, "flux_adu": optional(values[i]),
                                    "flux_err_adu": optional(errors[i])} for i, e in enumerate(left.exposures)]},
        )  # fmt: skip

    # ---- between nights ------------------------------------------------------------------------------------------------------
    def _between(
        self, ctx: AnalysisContext, group: FrameGroup, nights: list[_Night], out: EngineResult,
        progress: Callable[[float, str], None],
    ) -> tuple[list[tuple[float, Candidate]], int]:  # fmt: skip
        """Compare every night with the one that has most exposures."""
        base = max(nights, key=lambda n: len(n.group.exposures))
        others = [n for n in nights if n is not base]
        if len(others) > MAX_NIGHTS:
            out.notes.append(f"{group.label}: only {MAX_NIGHTS} of {len(others)} other nights were compared with {base.text}.")
            others = others[:MAX_NIGHTS]
        found: list[tuple[float, Candidate]] = []
        rows = out.tables.setdefault("night_comparisons", [])
        done = 0
        gone: list[tuple[Residual, _Night]] = []  # seen on the base night, missing on another
        for i, other in enumerate(others):
            sub = lambda f, m="", i=i: progress((i + f) / len(others), m)  # noqa: E731
            sub(0.0, f"Comparing {other.text} with {base.text}")
            try:
                result = self._compare(ctx, base, other, sub)
            except (JbvbsError, RegistrationError, MemoryError) as exc:
                ctx.check_cancelled()
                ctx.warn(f"{group.label}: {other.text} was not compared with {base.text} ({exc or 'not enough memory'}).")
                continue
            finally:
                gc.collect()
            done += 1
            diff, plus, minus, counts, limit, to_base = result
            rows.append({"field": group.label, "night": other.text, "compared_with": base.text, "appeared": len(plus),
                         "vanished": len(minus), "threshold_sigma": round(limit, 2),
                         "faintest_detectable_adu": round(diff.faintest(limit), 2),
                         "brightness_factor": round(diff.scale, 4), "calibration_stars": diff.n_calibrators, **counts})  # fmt: skip
            out.notes.append(
                f"{group.label}: {other.text} against {base.text}: {len(plus)} source(s) only on the first and {len(minus)} only on "
                f"the second. Sources brighter than about {diff.faintest(limit):.3g} ADU per exposure would have been found. "
                f"Set aside: {counts['star_residuals']} star residuals, {counts['dipoles']} pairs of opposite sign, "
                f"{counts['brightness_changes']} stars that changed brightness, {counts['wrong_shape']} not star-like."
            )
            if counts["brightness_changes"]:
                out.notes.append(f"{group.label}: Variable stars examines sources that only changed in brightness.")
            for r in plus:
                found.append(self._night_candidate(ctx, base, other, [base], r, limit, len(minus), len(plus), to_base))
            # The base night takes part in every comparison, so one vanished source would otherwise be listed repeatedly.
            for r in minus:
                same = [g for g in gone if math.hypot(g[0].x - r.x, g[0].y - r.y) <= diff.fwhm]
                gone.append((r, other))
                if not same:
                    found.append(self._night_candidate(ctx, base, base, [other], r, limit, len(plus), len(minus), None))
        for _, c in found:
            place = c.extra.get("base_px")
            if c.extra.get("present_on") != base.text or not place:
                continue
            absent = [n.text for r, n in gone if math.hypot(r.x - place[0], r.y - place[1]) <= 3.0]
            if len(absent) > 1:
                c.evidence.append(Evidence(f"It is missing on {len(absent)} other nights: {', '.join(absent)}."))
        if not found and done:
            out.notes.append(f"{group.label}: no source was found on one night only.")
        out.summary.append(Measurement(f"{group.label}: pairs of nights compared", done))
        return found, done

    def _compare(
        self, ctx: AnalysisContext, a: _Night, b: _Night, progress: Callable[[float, str], None]
    ) -> tuple[Difference, list[Residual], list[Residual], dict[str, int], float, np.ndarray]:
        """(difference, only in b, only in a, counts of rejected ones, threshold, transform b -> a)."""
        b.frames = ctx.products.register(b.group, lambda f, m="": progress(0.2 * f, m))
        mean_b, src_b = self._average(ctx, b, lambda f, m="": progress(0.2 + 0.25 * f, m))
        a.frames = ctx.products.register(a.group, lambda f, m="": progress(0.45 + 0.05 * f, m))
        mean_a, src_a = self._average(ctx, a, lambda f, m="": progress(0.5 + 0.25 * f, m))
        progress(0.78, "Aligning and subtracting the averages")
        xy_a, xy_b = (np.column_stack([s["x"], s["y"]])[registration_list(s)] for s in (src_a, src_b))
        to_a = match_stars(xy_b, xy_a, (mean_a.shape[1], mean_a.shape[0])).transform
        # Two images, a blurred copy, noise map and masks: about six float32 planes at the peak.
        need = 24 * mean_a.size / 1024**3
        free = hardware.available_ram_gb()
        if free < need:
            raise JbvbsError(f"this needs about {need:.1f} GB of free memory and only {free:.1f} GB is free")
        moved = warp_to_reference(mean_b, to_a, (mean_a.shape[0], mean_a.shape[1]))
        del mean_b
        src_b = src_b.copy()
        src_b["x"], src_b["y"] = apply_transform(to_a, src_b["x"], src_b["y"])
        diff = self._subtract(mean_a, moved, src_a, src_b)
        del mean_a, moved
        progress(0.9, "Searching the difference")
        notes: list[str] = []
        plus, minus, counts, limit = self._residuals(ctx, diff, src_a, src_b, notes)
        for text in dict.fromkeys(notes):
            ctx.warn(f"Difference between {b.text} and {a.text}: {text}")
        return diff, plus, minus, counts, limit, to_a

    @staticmethod
    def _average(ctx: AnalysisContext, night: _Night, progress: Callable[[float, str], None]) -> tuple[np.ndarray, np.ndarray]:
        """(mean image with poorly covered pixels blanked, its sources). The other arrays are released at once."""
        master = ctx.products.master(night.group, progress)
        mean = master.mean if master.mean.flags.writeable else master.mean.copy()
        # Where few frames contribute, one cosmic ray or trail can survive the averaging.
        mean[master.count < max(min(2, master.n_frames), 0.5 * master.n_frames)] = np.nan
        return mean, master.sources

    @staticmethod
    def _subtract(a: np.ndarray, b: np.ndarray, src_a: np.ndarray, src_b: np.ndarray) -> Difference:
        """b x factor - a after matching star widths. Both images are used up."""
        wa, wb = shape_summary(src_a)[0], shape_summary(src_b)[0]
        if not (np.isfinite(wa) and np.isfinite(wb)):
            raise JbvbsError("the star size could not be measured on both nights")
        if max(wa, wb) / min(wa, wb) > MAX_WIDTH_RATIO:
            raise JbvbsError(f"the stars are {wa:.1f} and {wb:.1f} px wide, too different to subtract reliably")
        width = max(wa, wb)
        invalid = ~np.isfinite(a) | ~np.isfinite(b)
        if invalid.mean() > 0.8:
            raise JbvbsError("the two nights hardly overlap")
        broaden(a, invalid, wa, width)
        broaden(b, invalid, wb, width)
        a[invalid] = 0
        b[invalid] = 0
        radius = max(2.0, 1.5 * width)
        # The factor comes from stars measured alike on the two matched images.
        ok = star_like(src_a, 30.0) & ~src_a["saturated"]
        ok &= isolated(src_a["x"], src_a["y"], src_a["flux"], 2 * radius, 0.05)
        partner = cKDTree(np.column_stack([src_b["x"], src_b["y"]])).query(np.column_stack([src_a["x"], src_a["y"]]))
        ok &= (partner[0] <= match_radius(width)) & ~src_b["saturated"][partner[1]]
        x, y = src_a["x"][ok][:500], src_a["y"][ok][:500]
        fa, _, qa = sep.sum_circle(a, x, y, radius, mask=invalid, subpix=5)
        fb, _, qb = sep.sum_circle(b, x, y, radius, mask=invalid, subpix=5)
        use = (fa > 0) & (fb > 0) & (qa == 0) & (qb == 0)
        if use.sum() < MIN_CALIBRATORS:
            raise JbvbsError(f"only {int(use.sum())} suitable stars link the brightness of the two nights; {MIN_CALIBRATORS} are needed")
        ratio = fa[use] / fb[use]
        scale = float(np.median(ratio))
        scatter = 1.4826 * float(np.median(np.abs(ratio - scale))) / scale
        b *= np.float32(scale)
        b -= a
        sky = background.fit(b, invalid)
        if not np.isfinite(sky.globalrms) or sky.globalrms <= 0:
            raise JbvbsError("the difference has no measurable noise")
        sky.subfrom(b)
        b[invalid] = 0
        rms = np.maximum(sky.rms(dtype=np.float32), np.float32(0.1 * sky.globalrms))
        sigma, typical = _aperture_noise(b, invalid, rms, radius, np.concatenate([src_a, src_b]), 3 * width)
        return Difference(b, invalid, rms, width, radius, sigma, typical, scale, scatter, int(use.sum()))

    @staticmethod
    def _residuals(
        ctx: AnalysisContext, d: Difference, src_a: np.ndarray, src_b: np.ndarray, notes: list[str]
    ) -> tuple[list[Residual], list[Residual], dict[str, int], float]:
        """Sources of either sign that survive the same tests. The image's sign is restored before returning."""
        # Independent places in the image, both signs.
        trials = 2 * d.image.size / (math.pi * d.radius**2)
        limit = max(float(ctx.params["diff_sigma"]), float(norm.isf(min(0.5, float(ctx.params["false_alarms"]) / trials))))
        raw: list[np.ndarray] = []
        for _ in range(2):
            found = detect(d.image, d.rms, d.invalid, None, None, notes, 2000)
            raw.append(found)
            np.negative(d.image, out=d.image)
        counts = {"star_residuals": 0, "dipoles": 0, "brightness_changes": 0, "wrong_shape": 0}
        stars_b = src_b.copy()
        stars_b["flux"] *= d.scale
        lists: list[list[Residual]] = []
        for sign, found, opposite, before, after in (
            (1, raw[0], raw[1], src_a, stars_b),
            (-1, raw[1], raw[0], stars_b, src_a),
        ):
            kept: list[Residual] = []
            lists.append(kept)
            if len(found) == 0:
                continue
            x, y = found["x"], found["y"]
            flux, _, flag = sep.sum_circle(d.image, x, y, d.radius, mask=d.invalid, subpix=5)
            flux = sign * flux
            ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
            err = d.aperture_sigma * d.rms[iy, ix] / d.typical_rms
            ok = (flag == 0) & (flux >= limit * err)
            ok &= ~near_bright(x, y, src_a, d.fwhm) & ~near_bright(x, y, src_b, d.fwhm)
            for i in np.flatnonzero(ok):
                width = float(found["fwhm"][i]) / d.fwhm
                if not 0.6 <= width <= 1.6:
                    counts["wrong_shape"] += 1
                    continue
                if len(opposite):
                    apart = np.hypot(opposite["x"] - x[i], opposite["y"] - y[i])
                    pair = opposite["flux"][apart <= 2.5 * d.fwhm]
                    if len(pair) and pair.max() > flux[i] / 3:
                        counts["dipoles"] += 1  # a star that is slightly displaced, not a new one
                        continue
                r = Residual(float(x[i]), float(y[i]), float(flux[i]), float(err[i]), float(flux[i] / err[i]), width)
                r.host = _host(r, before, after, d.fwhm)
                if r.host == "star residual":
                    counts["star_residuals"] += 1
                elif r.host == "brightness change":
                    counts["brightness_changes"] += 1
                else:
                    kept.append(r)
            kept.sort(key=lambda r: -r.snr)
        return lists[0], lists[1], counts, limit

    def _night_candidate(
        self, ctx: AnalysisContext, base: _Night, present: _Night, absent: list[_Night], r: Residual, limit: float,
        opposite: int, same: int, to_base: np.ndarray | None,
    ) -> tuple[float, Candidate]:  # fmt: skip
        """``to_base`` maps the present night's reference px to the base night's; None if they are the same."""
        x, y = (r.x, r.y) if to_base is None else apply_transform(invert(to_base), r.x, r.y)
        width = typical_fwhm(list(present.frames.values()))
        match = look_in_frames(present.group.exposures, present.frames, float(x), float(y), 1.5 * match_radius(width))
        few = min(len(present.group.exposures), *(len(n.group.exposures) for n in absent))
        finding = Finding(
            snr=r.snr, limit=limit, n_on=match.n_seen, width_ratio=r.fwhm, sensor_separable=match.drift >= 2.0,
            moving=match.moving(), opposite=opposite, same=same, on_extended=r.host == "on extended source", weak_night=few < 10,
        )  # fmt: skip
        quality, reasons = grade(finding)
        sightings = _sightings(match, {})
        sky = SkyMap(ctx.products, base.group.exposures, base.frames, base.group.reference_id)
        ra, dec = sky.radec(r.x, r.y)
        if sky.wcs is None:  # the other night may hold a solution
            sky = SkyMap(ctx.products, present.group.exposures, present.frames, present.group.reference_id)
            ra, dec = sky.radec(float(x), float(y))
        rx, ry = (sightings[0].x, sightings[0].y) if sightings else (r.x, r.y)
        first = present.group.exposures[0]
        when = ", ".join(n.text for n in absent)
        return r.snr, Candidate(
            category=Category.TRANSIENT,
            title=f"Source present on {present.date} but not on {absent[0].date} near ({rx:.0f}, {ry:.0f})",
            method=(
                "The aligned exposures of each night were averaged without outliers, matched in star width and brightness and "
                f"subtracted. Star-like differences above {limit:.1f} sigma are kept, where the noise is that of equal apertures on "
                f"empty sky. Differences below {100 * RESIDUAL_SHARE:.0f} % of a star at the same place, and pairs of opposite sign, "
                "are treated as imperfect subtraction."
            ),
            quality=quality,
            quality_reasons=reasons,
            sightings=sightings,
            dedupe_key=f"night:{first.content_id[:12]}:{round((rx or 0) / 8)}:{round((ry or 0) / 8)}",
            measurements=[
                Measurement("Brightness difference", r.flux, "ADU per exposure", r.err, note=f"At the level of {base.text}."),
                Measurement("Strength", r.snr, "sigma"),
                Measurement(WIDTH, r.fwhm, "x"),
                Measurement("Exposures that show it individually", match.n_seen, note=f"of {len(match.rows)} aligned on {present.text}"),
                Measurement("Findings of the opposite sign", opposite, note="An estimate of how many false findings to expect."),
            ],
            evidence=[
                Evidence(f"Present in the average of {present.text}, absent in that of {when}."),
                Evidence(
                    "It lies on an extended source, possibly a galaxy or nebula." if finding.on_extended
                    else "No source of comparable brightness is at this place on the other night."
                ),
                Evidence(f"The place moved by {match.drift:.1f} analysis px across the sensor during the night."),
            ],
            alternatives=list(ALTERNATIVES),
            follow_up=list(FOLLOW_UP),
            ra_deg=optional(ra[0]),
            dec_deg=optional(dec[0]),
            suggested_engine="moving_object" if finding.moving else None,
            extra={"present_on": present.text, "absent_on": [n.text for n in absent], "base_px": [r.x, r.y],
                   "sky_solution_from": sky.source},
        )  # fmt: skip


# ---- small helpers of the engine -----------------------------------------------------------------------------------------------
def _host(r: Residual, before: np.ndarray, after: np.ndarray, fwhm: float) -> str:
    """Look up the stars at and around a residual in both images and judge it."""
    light, around, width = [0.0, 0.0], 0.0, 1.0
    for k, s in enumerate((before, after)):
        if len(s) == 0:
            continue
        distance = np.hypot(s["x"] - r.x, s["y"] - r.y)
        i = int(np.argmin(distance))
        if distance[i] <= match_radius(fwhm):
            light[k] = float(s["flux"][i])
            if k == 0 and np.isfinite(s["fwhm"][i]):
                width = float(s["fwhm"][i]) / fwhm
        near = (distance > match_radius(fwhm)) & (distance <= 3 * fwhm)
        if near.any():
            around = max(around, float(s["flux"][near].max()))
    return judge_residual(r.flux, light[0], light[1], around, width)


def _aperture_noise(
    image: np.ndarray, invalid: np.ndarray, rms: np.ndarray, radius: float, stars: np.ndarray, clear: float
) -> tuple[float, float]:
    """(scatter of aperture sums on empty sky, median rms there).

    Aligning and blurring link neighbouring pixels, so the noise of a sum is larger than its pixels suggest. It is
    therefore measured on a grid of apertures away from all known stars.
    """
    h, w = image.shape
    step = max(2 * radius + 1, math.sqrt(h * w / 6000))
    gx, gy = np.meshgrid(np.arange(radius + 2, w - radius - 2, step), np.arange(radius + 2, h - radius - 2, step))
    x, y = gx.ravel(), gy.ravel()
    if len(stars) and len(x):
        distance, _ = cKDTree(np.column_stack([stars["x"], stars["y"]])).query(np.column_stack([x, y]))
        far = distance > clear
        x, y = x[far], y[far]
    if len(x) < 50:
        raise JbvbsError("the field is too crowded to measure the noise between the stars")
    total, _, flag = sep.sum_circle(image, x, y, radius, mask=invalid, subpix=5)
    local = rms[np.rint(y).astype(int), np.rint(x).astype(int)]
    ok = flag == 0
    if ok.sum() < 50:
        raise JbvbsError("too little empty sky is common to both nights")
    typical = float(np.median(local[ok]))
    scaled = total[ok] * typical / local[ok]
    return float(1.4826 * np.median(np.abs(scaled - np.median(scaled)))), typical


def _width_ratio(match: _Match) -> float:
    """Typical width of the single-frame detections relative to the stars of the same frames; 1 if unknown."""
    values = [
        float(r["fwhm"]) / p.fwhm_px
        for r, p in zip(match.rows, match.products, strict=True)
        if r is not None and np.isfinite(r["fwhm"]) and np.isfinite(p.fwhm_px)
    ]
    return float(np.median(values)) if values else 1.0


def _sightings(match: _Match, light: dict[int | None, tuple[float, float]]) -> list[Sighting]:
    """One for every frame in which the source was detected; if there is none, every frame of the block, so that the
    place can still be inspected. Undetected places are marked as such."""
    out = []
    seen_only = match.n_seen > 0
    for e, p, r, x, y in zip(match.exposures, match.products, match.rows, match.x, match.y, strict=True):
        if r is None and seen_only:
            continue
        if not (0 <= x <= p.shape[1] - 1 and 0 <= y <= p.shape[0] - 1):
            continue
        rx, ry = p.to_raw(float(x), float(y)) if r is None else p.to_raw(float(r["x"]), float(r["y"]))
        values: dict[str, float | int | str | None] = {"detected": "no" if r is None else "yes"}
        if r is not None:
            values |= {"snr": float(r["snr"]), "fwhm_px": float(r["fwhm"]) * p.scale}
        if e.id in light:
            values |= {"flux_adu": optional(light[e.id][0]), "flux_err_adu": optional(light[e.id][1])}
        width = p.fwhm_px if np.isfinite(p.fwhm_px) else 3.0
        out.append(
            Sighting(e.id or 0, rx, ry, e.jd_utc_mid, values, {"type": "circle", "r": max(8.0, 2.5 * width * p.scale)})
        )
    return out
