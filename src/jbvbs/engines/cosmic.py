"""Cosmic-ray candidates: pixels sharper than starlight that light up once and never again.

The pixel test lives in ``imaging/detector.py``. This module joins the pixels into events, compares each event with
the same sensor pixels and the same patch of sky in the other frames, and says what the evidence supports.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import poisson

from ..core import paths
from ..core.errors import InsufficientData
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

# ---- classes -----------------------------------------------------------------------------------------
HIT = "hit_like"  # once only, not on a star
UNVERIFIED = "unverified"  # nothing to compare with
HOT = "hot_pixel"  # raised in at least half of the frames
UNSTABLE = "unstable_pixel"  # raised in several frames, not most: random telegraph noise and the like
FIXED = "fixed_or_star"  # repeats, but the field did not move, so sensor and sky cannot be told apart
STAR = "star"  # something is at this place in the sky in other frames
TRAIL = "trail_fragment"  # part of a long streak

CLASS_LABELS = {
    HIT: "seen once, hit-like",
    UNVERIFIED: "no other frame to compare with",
    HOT: "hot or warm pixel",
    UNSTABLE: "unstable pixel",
    FIXED: "repeats; defect or star",
    STAR: "on a star",
    TRAIL: "part of a long trail",
}

HOT_SHARE = 0.5
TRACK_GAP = 3.7  # raw px between neighbours of one track: a real track can fade below the limit for a few pixels
REPEATED_FLUX = 0.5  # an event belongs to repeating pixels when they hold at least half of its signal, so that a
# real track that happens to cross one hot pixel is not discarded with it
CHANCE_REPEAT = 0.01  # chance per event that noise alone in other frames looks like a repeat
CHANCE_SKY = 0.01  # the same for an unrelated star at the event's position in other frames
TRAIL_LENGTH_PX = 150.0  # 0.5 mm of silicon for typical pixels. A particle crossing a layer a few micrometres
# thick would have to travel within about half a degree of the sensor surface to leave a track this long

# ---- evidence grading ---------------------------------------------------------------------------------
# A pixel that misbehaves in a share q of frames stays unseen in n others with chance (1-q)^n. For 95 % confidence
# n = 10 excludes q > 26 %, n = 4 only q > 53 %, n = 20 q > 14 %.
HIGH_FRAMES = 10
MEDIUM_FRAMES = 4
SINGLE_PIXEL_FRAMES = 20
RATE_FACTOR = 10.0  # the highest published rates, with radioactive glass at the sensor, are about ten times the muon rate

MUON_RATE = 1.0  # per cm^2 per minute through a horizontal surface at sea level (Particle Data Group round figure)
# Muons and electrons set free by natural gamma rays together, astronomical CCDs near sea level: 1.1 in a room of
# specially pure concrete, 2.6 and 3.1 in ordinary laboratories (D. Groom, "Cosmic Rays and Other Nonsense in
# Astronomical CCD Imagers", table 1 and text).
USUAL_TOTAL = (1.1, 3.1)  # per cm^2 per minute
FRAGMENT_PX = 50.0  # raw px. The sensitive layer is a few micrometres thin, so a particle at a slant or an electron that
# is scattered can leave it and come back. In 52 real exposures 15 pairs of events lay closer than this; chance gives 0.4
SKY_FRAMES = 60  # frames whose star lists are held for the sky comparison; bounds memory for long sessions
ROWS_PER_FRAME = 200
MAX_ROWS = 2000
MAX_DEFECT_ROWS = 100


# ---- arithmetic ------------------------------------------------------------------------------------------
def sensor_area_cm2(width: int, height: int, pixel_um: float) -> float:
    return width * height * (pixel_um * 1e-4) ** 2


def expected_muons(area_cm2: float, seconds: float) -> float:
    return MUON_RATE * area_cm2 * seconds / 60.0


def fragment_reach(events_per_frame: Sequence[int], n_pixels: int) -> float:
    """Distance within which events of one frame count as pieces of one particle.

    Shorter than FRAGMENT_PX where events are so dense that more than one unrelated pair would be joined by chance.
    """
    pairs = sum(n * (n - 1) / 2 for n in events_per_frame)
    return min(FRAGMENT_PX, math.sqrt(n_pixels / (math.pi * pairs))) if pairs else FRAGMENT_PX


def join_fragments(x: np.ndarray, y: np.ndarray, reach: float) -> np.ndarray:
    """A particle number for every event of one frame; events within ``reach`` of each other share it."""
    n = len(x)
    near = cKDTree(np.column_stack([x, y])).query_pairs(reach, output_type="ndarray")
    links = coo_array((np.ones(len(near)), (near[:, 0], near[:, 1])), shape=(n, n))
    return connected_components(links, directed=False)[1]


def to_electrons(adu: float, gain: float | None) -> float | None:
    """``gain`` is electrons per stored ADU, see ``detector.raw_gain``. None stays None."""
    return None if gain is None else adu * gain


@dataclass(slots=True, frozen=True)
class Shape:
    length: float  # raw px from end to end, including both end pixels
    width: float
    angle_deg: float  # from +x towards +y, -90..90; 0 for a single pixel
    bend: float  # largest distance of a pixel centre from the straight axis, px
    kind: str  # spot | track | worm | blob

    @property
    def elongation(self) -> float:
        return self.length / self.width


def describe_shape(x: np.ndarray, y: np.ndarray) -> Shape:
    """Extent along and across the principal axis of a list of pixels.

    Tracks are straight lines left by fast muons at a slant, worms are the wandering paths of electrons that are
    scattered in the silicon, spots are steep hits. Shorter than 4 px no such distinction can be made.
    """
    if len(x) == 1:
        return Shape(1.0, 1.0, 0.0, 0.0, "spot")
    d = np.column_stack([x, y]).astype(float)
    d -= d.mean(axis=0)
    _, vectors = np.linalg.eigh(d.T @ d)  # eigenvalues ascend: the last vector is the long axis
    axis = vectors[:, 1]
    along, across = d @ axis, d @ vectors[:, 0]
    length, width = float(np.ptp(along)) + 1, float(np.ptp(across)) + 1
    angle = math.degrees(math.atan2(axis[1], axis[0]))
    angle = angle - 180 if angle > 90 else angle + 180 if angle <= -90 else angle
    bend = float(np.abs(across).max())
    if length < 4:
        kind = "spot"
    elif length / width >= 3 and bend <= 1.0:
        kind = "track"
    elif len(x) <= 2 * length:  # thin, but not straight
        kind = "worm"
    else:
        kind = "blob"
    return Shape(length, width, angle, bend, kind)


def classify(
    n_other: int,
    repeats: np.ndarray,
    repeated_flux: np.ndarray,
    field_moved: bool,
    sky_frames: np.ndarray,
    sky_needed: int | None,
    on_streak: np.ndarray,
    length: np.ndarray,
    on_saturated: np.ndarray | None = None,
) -> np.ndarray:
    """The decision table, one class per event. The first line that applies wins.

    repeats        other frames in which the event's brightest pixel was also raised
    repeated_flux  share of the event's signal in pixels that repeat more often than noise explains
    sky_frames     other frames with a star at the same place in the sky; sky_needed of them are convincing
    on_saturated   lies on or right beside a saturated star of its own frame. Comes first, because it needs neither
                   other frames nor an alignment
    """
    clipped = np.zeros(len(repeats), bool) if on_saturated is None else on_saturated
    repeated = (n_other > 0) & (repeated_flux >= REPEATED_FLUX)
    often = repeats >= HOT_SHARE * max(1, n_other)
    star = sky_frames >= sky_needed if sky_needed is not None else np.zeros(len(repeats), bool)
    return np.select(
        [
            clipped,
            repeated & (not field_moved),
            repeated & often,
            repeated,
            on_streak | (length >= TRAIL_LENGTH_PX),
            star,
            np.full(len(repeats), n_other == 0),
        ],
        [STAR, FIXED, HOT, UNSTABLE, TRAIL, STAR, UNVERIFIED],
        default=HIT,
    )


def grade(
    n_other: int, sky_checked: bool, npix: int, snr: float, threshold: float, gain_known: bool, rate_too_high: bool,
    repeats: int = 0,
) -> tuple[Quality, list[str]]:
    """How well the evidence supports "one-time hit". Never a probability."""
    if n_other == 0:
        return Quality.LOW, [
            "Only one frame of this sensor could be used, so a hot pixel cannot be told from a hit.",
            f"{npix} connected pixel{'s' if npix > 1 else ''} sharper than the stars of the same frame.",
        ]
    frames = f"the {n_other} other frame{'s' if n_other > 1 else ''} examined"
    reasons = [
        f"The brightest pixel was also raised in {repeats} of {frames}: too rarely, or with too small a part of the "
        "signal, to call it a hot pixel."
        if repeats
        else f"The brightest pixel was normal in {frames}."
    ]
    reasons.append(
        "No star is listed at this place in the sky in other frames."
        if sky_checked
        else "The sky position could not be compared with other frames."
    )
    if npix == 1:
        reasons.append("A single pixel: one that is only rarely unstable would look the same.")
    else:
        reasons.append(f"{npix} connected pixels lit up together, which separate faulty pixels rarely do.")
    if not gain_known:
        reasons.append("The camera gain is not recorded, so photon noise is only estimated.")
    if rate_too_high:
        reasons.append("Far more events were found than cosmic rays can explain, so each one is less convincing.")
    strong = npix >= 3 and snr >= 1.5 * threshold and gain_known
    if n_other >= HIGH_FRAMES and sky_checked and strong and not rate_too_high and not repeats:
        return Quality.HIGH, reasons
    enough = npix >= 2 or (n_other >= SINGLE_PIXEL_FRAMES and not rate_too_high)
    if n_other >= MEDIUM_FRAMES and sky_checked and enough:
        return Quality.MEDIUM, reasons
    return Quality.LOW, reasons


def rate_too_high(n_events: int, expected: float) -> bool:
    """More events than RATE_FACTOR times the muon expectation, beyond Poisson chance of 1 %."""
    return n_events > 0 and float(poisson.sf(n_events - 1, RATE_FACTOR * expected)) < 0.01


# ---- joining pixels --------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Events:
    """Parallel arrays, one entry per event, plus the pixels they are made of."""

    pixels: np.ndarray  # PIXEL_DTYPE
    label: np.ndarray  # event number of each pixel
    npix: np.ndarray
    total: np.ndarray  # ADU above the local level
    total_err: np.ndarray
    peak: np.ndarray  # position in ``pixels`` of the pixel with the most signal
    snr: np.ndarray  # sharpness of the most significant pixel, sigma
    box: np.ndarray  # [n,4] x0, y0, x1, y1 inclusive

    def __len__(self) -> int:
        return len(self.npix)

    def pixels_of(self, i: int) -> np.ndarray:
        return self.pixels[self.label == i]


def join_pixels(pixels: np.ndarray, width: int, threshold: float) -> Events:
    """Groups of touching or nearly touching pixels that hold at least one pixel above ``threshold``. The other members only need to reach
    LOW_SIGMA, so that the faint ends of a track are not cut off."""
    label = det.connect(pixels["index"], width, TRACK_GAP)
    n = int(label.max()) + 1 if len(label) else 0
    best = np.full(n, -np.inf)
    np.maximum.at(best, label, pixels["snr"])
    keep = best >= threshold
    number = np.cumsum(keep) - 1
    member = keep[label] if n else np.zeros(0, bool)
    pixels, label = pixels[member], number[label[member]]
    n = int(keep.sum())
    index = pixels["index"].astype(np.int64)
    x, y = index % width, index // width
    box = np.empty((n, 4), np.int64)
    box[:, :2], box[:, 2:] = np.iinfo(np.int64).max, -1
    for column, values, ufunc in ((0, x, np.minimum), (1, y, np.minimum), (2, x, np.maximum), (3, y, np.maximum)):
        ufunc.at(box[:, column], label, values)
    order = np.lexsort((-pixels["excess"], label))
    peak = order[np.unique(label[order], return_index=True)[1]]
    return Events(
        pixels=pixels,
        label=label,
        npix=np.bincount(label, minlength=n),
        total=np.bincount(label, pixels["excess"].astype(float), n),
        total_err=np.sqrt(np.bincount(label, pixels["sigma"].astype(float) ** 2, n)),
        peak=peak,
        snr=best[keep],
        box=box,
    )


# ---- comparisons with other frames ---------------------------------------------------------------------------------
def streaks(p: FrameProducts) -> np.ndarray:
    """[n,5] long thin sources of a frame in raw px: x1, y1, x2, y2, half-width. A uniform line of length L has an
    rms semi-axis of L / sqrt(12)."""
    s = p.sources
    fwhm = p.fwhm_px if math.isfinite(p.fwhm_px) else 3.0
    s = s[(s["a"] > 4 * s["b"]) & (s["a"] * math.sqrt(12) > 8 * fwhm)]
    half = 0.6 * s["a"] * math.sqrt(12)  # 20 % longer than measured, because faint ends are missed
    c, n = np.cos(s["theta"]), np.sin(s["theta"])
    k = (p.scale - 1) / 2
    ends = [s["x"] - half * c, s["y"] - half * n, s["x"] + half * c, s["y"] + half * n]
    return np.column_stack([v * p.scale + k for v in ends] + [np.full(len(s), 2 * fwhm * p.scale)]).astype(float)


def near_segments(x: np.ndarray, y: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """True for points within a segment's half-width of it."""
    out = np.zeros(len(x), bool)
    for x1, y1, x2, y2, reach in segments:
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((x - x1) * dx + (y - y1) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
        out |= np.hypot(x - x1 - t * dx, y - y1 - t * dy) <= reach
    return out


def field_shift_px(measured: dict[int, FrameProducts]) -> float:
    """Largest distance, in raw px, that the centre of the field moved on the sensor between registered frames."""
    points = []
    scale = 1
    for p in measured.values():
        if p.transform is None:
            continue
        scale = p.scale
        x, y = apply_transform(invert(p.transform), (p.shape[1] - 1) / 2, (p.shape[0] - 1) / 2)
        points.append((float(x), float(y)))
    if len(points) < 2:
        return 0.0
    q = np.array(points)
    return float(np.hypot(*np.ptp(q, axis=0))) * scale


class SkyIndex:
    """Star positions of a group's frames on the reference grid."""

    def __init__(self, group: FrameGroup, measured: dict[int, FrameProducts]):
        aligned = [e.id for e in group.exposures if e.id in measured and measured[e.id].transform is not None]
        if len(aligned) > SKY_FRAMES:
            aligned = [aligned[i] for i in np.linspace(0, len(aligned) - 1, SKY_FRAMES).round().astype(int)]
        self.ids = aligned
        xy, owner, widths = [np.empty((0, 2))], [np.empty(0, np.int64)], []
        large, large_owner = [np.empty((0, 3))], [np.empty(0, np.int64)]
        area = 1.0
        for n, eid in enumerate(aligned):
            p = measured[eid]
            s = p.sources[star_like(p.sources, 8.0)]
            xy.append(np.column_stack(apply_transform(p.transform, s["x"], s["y"])))
            owner.append(np.full(len(s), n))
            wide = np.flatnonzero(s["saturated"])
            reach = 2.0 * s["b"][wide] + (p.fwhm_px if math.isfinite(p.fwhm_px) else 3.0)
            large.append(np.column_stack([xy[-1][wide], reach]))
            large_owner.append(np.full(len(wide), n))
            area = float(p.shape[0] * p.shape[1])
            widths.append(p.fwhm_px)
        points = np.concatenate(xy)
        self.owner = np.concatenate(owner)
        self.tree = cKDTree(points) if len(points) else None
        good = [w for w in widths if math.isfinite(w)]
        self.radius = max(1.5, 0.75 * float(np.median(good))) if good else 3.0
        # A saturated star is larger than the radius, which is made for its centre: an event at the edge of the core
        # found no partner. Twice the rms half-width is the outline of a uniform disc.
        self.large, self.large_owner = np.concatenate(large), np.concatenate(large_owner)
        self.per_frame = len(points) / max(1, len(aligned)) * math.pi * self.radius**2 / area

    def count(self, eid: int, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
        """(number of OTHER frames with a star at each reference position, number of frames compared)."""
        others = len(self.ids) - (eid in self.ids)
        if self.tree is None or others == 0 or len(x) == 0:
            return np.zeros(len(x), int), others if self.tree is not None else 0
        me = self.ids.index(eid) if eid in self.ids else -1
        near = self.tree.query_ball_point(np.column_stack([x, y]), self.radius)
        frames = [{int(self.owner[j]) for j in hits} for hits in near]
        for (sx, sy, reach), n in zip(self.large, self.large_owner, strict=True):
            for i in np.flatnonzero(np.hypot(x - sx, y - sy) <= reach):
                frames[i].add(int(n))
        return np.array([len(f - {me}) for f in frames]), others


@dataclass(slots=True)
class _Tally:
    """What accumulates over the frames of the whole run."""

    classes: Counter = field(default_factory=Counter)
    rows: list[dict[str, Any]] = field(default_factory=list)
    defects: dict[tuple, dict[str, Any]] = field(default_factory=dict)  # strongest event of each repeating pixel
    omitted: int = 0
    n_hits: int = 0  # events that qualified as candidates, listed or not
    n_frames: int = 0


@dataclass(slots=True)
class _Hit:
    """One event that may become a candidate. Holds no pixel lists: those of a whole session would be large."""

    exposure: Exposure
    shape: Shape
    row: dict[str, Any]
    box: tuple[int, int, int, int]
    total_err: float
    snr: float
    gain: float | None
    sky_checked: bool
    pieces: int = 1  # events of this frame that probably belong to the same particle, this one included


class CosmicRayEngine(Engine):
    key = "cosmic_ray"
    version = "1.5"
    title = "Cosmic rays"
    summary = "Finds sharp one-time pixel events and separates them from hot pixels, stars and trails."
    description = (
        "Starlight is always blurred over several pixels, whereas a particle passing through the sensor leaves an "
        "unblurred spot or thin track. Every raw pixel is compared with its neighbours, each against the sky level "
        "of its own colour, and is kept when it is sharper than the sharpest stars of the same frame allow. "
        "Connected pixels are joined into events. An event that repeats at the same sensor pixel in other frames is a "
        "hot or unstable pixel; one that has a star at the same place in the sky is not a hit; one on a long streak "
        "belongs to a trail. Whatever lies on or right beside a saturated star is left out, because the cut-off core "
        "looks sharp. What remains was seen once, as a cosmic-ray hit would be. Natural radioactivity in the camera "
        "leaves identical marks."
    )
    min_exposures = 1
    params = (
        Param("min_sigma", "Minimum strength (sigma)", 6.0,
              "How far a pixel must exceed what starlight allows. Raised automatically for many pixels.", 5.0, 50.0),
        Param("false_alarms", "Noise events accepted per run", 1.0,
              "Average number of events that pure random noise may add to the whole run. Lower is stricter.", 1e-4, 100.0),
        Param("max_candidates", "Most events listed as candidates", 50,
              "The events with the most pixels are listed one by one. The others are in the table and the counts.", 1, 500),
    )  # fmt: skip

    def run(self, ctx: AnalysisContext) -> EngineResult:
        out = EngineResult(
            limitations=[
                "Tried on one night of one camera so far. How many hits it misses is not known.",
                "A hit cannot be traced to space: radioactivity in the camera and its surroundings looks the same.",
                "A pixel that misbehaves very rarely looks like a hit; the more frames, the fewer such cases remain.",
                "Hits on or beside stars, and in mono frames compact hits that fill 2 x 2 pixels evenly, are missed. "
                "Faint tracks may be cut into several events.",
                "Camera firmware may already have removed some hot pixels and hits before the file was written.",
            ]
        )
        single = [e for e in ctx.exposures if not e.is_stack and e.channels == 1]
        left_out = len(ctx.exposures) - len(single)
        if left_out:
            out.notes.append(
                f"{left_out} stacked or colour-converted image(s) skipped: hits are averaged, rejected or "
                "smeared out in them."
            )
        if not single:
            raise InsufficientData(
                "Cosmic rays can only be looked for in original single exposures; this selection holds only stacked "
                "or colour-converted images."
            )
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
        for g in groups:
            report_frames(ctx, g, out)
        if not measured:
            raise InsufficientData("None of the selected frames could be measured.")

        sensors: dict[tuple, list[Exposure]] = {}
        for e in single:
            if e.id in measured:
                sensors.setdefault(det.sensor_key(e), []).append(e)
        library = det.PixelLibrary(paths.cache_dir(), ctx.settings.cache_limit_gb)
        found: list[tuple[tuple, Candidate]] = []
        tally = _Tally()
        for i, frames in enumerate(sensors.values()):
            a, b = 0.35 + 0.65 * i / len(sensors), 0.35 + 0.65 * (i + 1) / len(sensors)
            found += self._sensor(ctx, frames, groups, measured, library, out, tally, (a, b))
        if tally.n_frames == 0:
            raise InsufficientData(
                "In none of the frames could hits be told from stars. Either the stars are so small on the pixels that "
                "they look like hits, or a frame shows too few bright stars to measure how sharp starlight is."
            )
        found.sort(key=lambda t: t[0])
        out.candidates = [c for _, c in found[: int(ctx.params["max_candidates"])]]
        if tally.n_hits > len(out.candidates):
            out.notes.append(f"{tally.n_hits - len(out.candidates)} further one-time events are not listed as candidates.")
        self._table(out, tally)
        counts = [Measurement(f"Events in all frames: {CLASS_LABELS[k]}", n) for k, n in tally.classes.most_common()]
        out.summary = [Measurement("Frames examined", tally.n_frames), *counts, *out.summary]
        return out

    # ---- one sensor --------------------------------------------------------------------------------------------
    def _sensor(
        self,
        ctx: AnalysisContext,
        frames: list[Exposure],
        groups: list[FrameGroup],
        measured: dict[int, FrameProducts],
        library: det.PixelLibrary,
        out: EngineResult,
        tally: _Tally,
        span: tuple[float, float],
    ) -> list[tuple[tuple, Candidate]]:
        start, end = span
        middle = start + 0.8 * (end - start)
        name = f"{frames[0].camera or 'Unknown camera'}, {frames[0].width}x{frames[0].height}"
        survey = library.survey(frames, measured, ctx.subprogress(start, middle), ctx.check_cancelled)
        for eid, why in survey.failures.items():
            ctx.warn(f"{next(e.name for e in frames if e.id == eid)} was left out: {why}")
        usable = survey.usable
        ids = {e.id for e in usable}
        blind = [e.name for e in survey.exposures if e.id not in ids]
        if blind:
            ctx.warn(
                f"{name}: {len(blind)} frame(s) not searched because their stars are as sharp as hits or too few "
                f"to judge ({', '.join(blind[:3])}{', ...' if len(blind) > 3 else ''})."
            )
        if not usable:
            return []
        threshold = max(
            float(ctx.params["min_sigma"]), det.threshold_for(survey.n_tested, float(ctx.params["false_alarms"]))
        )
        n_other = len(usable) - 1
        p_low = det.noise_tail(det.LOW_SIGMA)
        needed = det.repeats_needed(n_other, p_low, 1, CHANCE_REPEAT) if n_other else None
        noise_events = survey.n_tested * det.noise_tail(threshold)

        sky_of: dict[int | None, SkyIndex] = {}
        moved_of: dict[int | None, float] = {}
        for g in groups:
            if not any(e.id in ids for e in g.exposures):
                continue
            own = {e.id: measured[e.id] for e in g.exposures if e.id in measured}
            sky = SkyIndex(g, own)
            shift = field_shift_px(own)
            for e in g.exposures:
                sky_of[e.id], moved_of[e.id] = sky, shift
        # Frames of different fields move the sky by far more than any dither.
        other_fields = det.fields_differ([g for g in groups if any(e.id in ids for e in g.exposures)])
        hits: list[_Hit] = []
        n_once = 0
        exposure_time = 0.0
        for n, e in enumerate(usable):
            assert e.id is not None
            ctx.progress(middle + (end - middle) * n / len(usable), f"Judging events in {e.name}")
            p = measured[e.id]
            listed = library.lists(survey, e, p, ctx.check_cancelled)
            ev = join_pixels(listed.bright, survey.width, threshold)
            tally.n_frames += 1
            exposure_time += e.exposure_s or 0.0
            if len(ev) == 0:
                continue
            index = ev.pixels["index"].astype(np.int64)
            clipped = det.in_discs(index % survey.width, index // survey.width, listed.stars)
            others = survey.bright[index].astype(int) - ~clipped  # this frame itself is in the count, but not under such a star
            repeating = others >= needed if needed is not None else np.zeros(len(others), bool)
            share = np.bincount(ev.label, ev.pixels["excess"] * repeating, len(ev)) / ev.total
            # Most of the light, so that a track which only crosses the star is kept.
            on_star = np.bincount(ev.label, ev.pixels["excess"] * clipped, len(ev)) >= 0.5 * ev.total
            repeats = others[ev.peak]
            cx, cy = (ev.box[:, 0] + ev.box[:, 2]) / 2, (ev.box[:, 1] + ev.box[:, 3]) / 2
            extent = np.hypot(ev.box[:, 2] - ev.box[:, 0], ev.box[:, 3] - ev.box[:, 1]) + 1
            sky, sky_frames, compared = sky_of[e.id], np.zeros(len(ev), int), 0
            if p.transform is not None:
                once = np.flatnonzero(share < REPEATED_FLUX)  # only these need the sky comparison
                k = (p.scale - 1) / 2
                rx, ry = apply_transform(p.transform, (cx[once] - k) / p.scale, (cy[once] - k) / p.scale)
                sky_frames[once], compared = sky.count(e.id, rx, ry)
            # A star is there in frame after frame, so one coincidence is not enough where several frames exist.
            sky_needed = det.repeats_needed(compared, min(1.0, sky.per_frame), 1, CHANCE_SKY) if compared else None
            if sky_needed is not None and compared >= 3:
                sky_needed = max(2, sky_needed)
            fwhm = p.fwhm_px if math.isfinite(p.fwhm_px) else 3.0
            moved = other_fields or moved_of[e.id] >= 2 * max(1.5, fwhm) * p.scale
            classes = classify(
                n_other, repeats, share, moved, sky_frames, sky_needed, near_segments(cx, cy, streaks(p)), extent,
                on_star,
            )
            tally.classes.update(classes.tolist())
            n_once += int(np.isin(classes, (HIT, UNVERIFIED)).sum())
            self._collect(e, p, ev, classes, repeats, n_other, threshold, sky_needed is not None, tally, hits)

        per_frame: dict[int | None, list[_Hit]] = {}
        for h in hits:
            per_frame.setdefault(h.exposure.id, []).append(h)
        reach = fragment_reach([len(v) for v in per_frame.values()], usable[0].width * usable[0].height)
        joined = 0
        for same in per_frame.values():
            particle = join_fragments(np.array([h.row["x"] for h in same]), np.array([h.row["y"] for h in same]), reach)
            sizes = np.bincount(particle)
            joined += len(same) - len(sizes)
            for h, k in zip(same, particle, strict=True):
                h.pieces = int(sizes[k])
        n_particles = n_once - joined
        if joined:
            out.notes.append(
                f"{name}: {n_once} one-time events are probably {n_particles} particles. Events of one frame closer than "
                f"{reach:.0f} px were counted as pieces of one path; they are still listed one by one."
            )
        out.summary.append(Measurement(f"Separate particles ({name})", n_particles))
        too_many = self._rate(out, name, usable, exposure_time, n_particles, n_other, noise_events, threshold)
        out.notes.append(f"{name}: {det.gain_note(usable[0], measured[usable[0].id or -1])}")
        if len({(e.egain, measured[e.id or -1].adu_step) for e in usable}) > 1:
            out.notes.append(f"{name}: the gain differs between frames; each frame was judged with its own.")
        if n_other == 0:
            out.notes.append(
                f"{name}: only one usable frame. Hot pixels cannot be recognised without other frames, so most "
                "events listed are probably hot pixels and none is rated above low."
            )
        tally.n_hits += len(hits)
        # Built one at a time, keeping the largest: a long session has tens of thousands.
        built = (self._candidate(h, n_other, threshold, too_many) for h in hits)
        return heapq.nsmallest(int(ctx.params["max_candidates"]), built, key=lambda t: t[0])

    def _collect(
        self, e: Exposure, p: FrameProducts, ev: Events, classes: np.ndarray, repeats: np.ndarray, n_other: int,
        threshold: float, sky_checked: bool, tally: _Tally, hits: list[_Hit],
    ) -> None:  # fmt: skip
        """Table rows of one frame, and the one-time events that may become candidates."""
        gain = det.raw_gain(e, p)
        strongest = np.argsort(-ev.snr, kind="stable")
        fixed = np.isin(classes, (HOT, UNSTABLE, FIXED))
        chosen = strongest[~fixed[strongest]]
        # Joined pixels are rarer than single bad ones, so they come first when the list has to be cut.
        chosen = chosen[np.argsort(ev.npix[chosen] == 1, kind="stable")]
        tally.omitted += max(0, len(chosen) - ROWS_PER_FRAME)
        for i in [*chosen[:ROWS_PER_FRAME], *strongest[fixed[strongest]][:MAX_DEFECT_ROWS]]:
            px = ev.pixels_of(i)
            x, y = px["index"].astype(np.int64) % e.width, px["index"].astype(np.int64) // e.width
            shape = describe_shape(x, y)
            top = ev.pixels[ev.peak[i]]
            cls = str(classes[i])
            row = {
                "file": e.name,
                "exposure_id": e.id,
                "x": int(top["index"]) % e.width,
                "y": int(top["index"]) // e.width,
                "class": CLASS_LABELS[cls],
                "shape": shape.kind,
                "pixels": int(ev.npix[i]),
                "length_px": round(shape.length, 1),
                "peak_adu": round(float(top["value"]), 1),
                "peak_above_sky_adu": round(float(top["excess"]), 1),
                "total_adu": round(float(ev.total[i]), 1),
                "total_electrons": to_electrons(float(ev.total[i]), gain),
                "snr": round(float(ev.total[i] / ev.total_err[i]), 1),
                "sharpness_sigma": round(float(ev.snr[i]), 1),
                "saturated": bool(top["value"] >= p.saturation_adu),
                "repeats": int(repeats[i]) if n_other else None,
                "frames_compared": n_other,
                "method": f"sharper than starlight, {threshold:.1f} sigma",
            }
            if fixed[i]:  # the same pixel comes back in every frame: keep its strongest appearance only
                key = (det.sensor_key(e), row["x"], row["y"])
                if key not in tally.defects or tally.defects[key]["snr"] < row["snr"]:
                    tally.defects[key] = row
                continue
            tally.rows.append(row)
            if cls in (HIT, UNVERIFIED):
                x0, y0, x1, y1 = (int(v) for v in ev.box[i])
                hits.append(
                    _Hit(e, shape, row, (x0, y0, x1, y1), float(ev.total_err[i]), float(ev.snr[i]), gain, sky_checked)
                )

    @staticmethod
    def _rate(
        out: EngineResult, name: str, usable: list[Exposure], seconds: float, n_listed: int, n_other: int,
        noise_events: float, threshold: float,
    ) -> bool:  # fmt: skip
        """Adds the false-alarm and muon figures. True if the events far exceed what cosmic rays can supply."""
        out.notes.append(
            f"{name}: an event needed {threshold:.1f} sigma. Pure Gaussian noise would add at most "
            f"{noise_events:.2g} events to all {len(usable)} frame(s) together."
        )
        e = usable[0]
        out.summary.append(
            Measurement(f"Noise events expected ({name})", noise_events, "", None, Provenance.MODELLED,
                        "Upper limit for Gaussian noise; unstable pixels are not included")
        )  # fmt: skip
        if not e.pixel_size_um or seconds <= 0 or any(not f.exposure_s for f in usable):
            out.notes.append(f"{name}: pixel size or exposure time is missing, so the rate was not compared.")
            return False
        area = sensor_area_cm2(e.width, e.height, e.pixel_size_um)
        muons = expected_muons(area, seconds)
        too_many = rate_too_high(n_listed, muons)
        rate = n_listed / (area * seconds / 60)
        out.summary += [
            Measurement(f"Rate of separate particles ({name})", rate, "per cm² per minute", math.sqrt(n_listed) / (area * seconds / 60)),
            Measurement(f"Typical sea-level muon rate ({name})", MUON_RATE, "per cm² per minute", None, Provenance.MODELLED,
                        f"About {muons:.0f} muons through {area:.2f} cm² in {seconds / 60:.0f} minutes"),
        ]  # fmt: skip
        note = (
            f"{name}: {rate:.1f} particles per cm² per minute. Published totals for astronomical sensors near sea level are "
            f"{USUAL_TOTAL[0]:g} to {USUAL_TOTAL[1]:g}: muons from cosmic rays (about 1 for a level sensor, half of that for an "
            "upright one) and electrons set free by natural radioactivity in walls, ground and glass. Single hits cannot be "
            "assigned to one or the other. This is a check of plausibility, not a proof."
        )
        if too_many:
            note += (
                " The number found is far higher, so the list is probably dominated by something else"
                + (", such as hot pixels that one frame cannot reveal." if n_other == 0 else ", such as unstable pixels.")
            )
        if (e.xbinning or 1) > 1:
            note += " The frames are binned; if the recorded pixel size is unbinned, the sensor area is larger."
        out.notes.append(note)
        return too_many

    @staticmethod
    def _candidate(hit: _Hit, n_other: int, threshold: float, too_many: bool) -> tuple[tuple, Candidate]:
        e, shape, row, gain = hit.exposure, hit.shape, hit.row, hit.gain
        electrons, npix, snr = row["total_electrons"], row["pixels"], hit.snr
        quality, reasons = grade(n_other, hit.sky_checked, npix, snr, threshold, gain is not None, too_many,
                                 row["repeats"] or 0)  # fmt: skip
        x0, y0, x1, y1 = hit.box
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        # Shapes are centred on the sighting; a margin keeps the mark off the pixels themselves.
        mark: dict[str, Any] = (
            {"type": "circle", "r": 8.0}
            if max(x1 - x0, y1 - y0) < 8
            else {"type": "box", "w": x1 - x0 + 11.0, "h": y1 - y0 + 11.0}
        )
        what = {"spot": "Spot", "track": "Straight track", "worm": "Winding track", "blob": "Compact group"}[shape.kind]
        err = hit.total_err
        measurements = [
            Measurement("Pixels", npix, "px"),
            Measurement("Length", shape.length, "px", None, Provenance.CALCULATED, "End to end, along the longest axis"),
            Measurement("Brightest pixel", row["peak_adu"], "ADU", None, Provenance.OBSERVED),
            Measurement("Total signal", row["total_adu"], "ADU", err, Provenance.CALCULATED, "Above the local sky"),
            Measurement("Sharpness beyond starlight", snr, "sigma"),
            Measurement("Frames with the same pixel raised", row["repeats"], f"of {n_other}")
            if n_other
            else Measurement("Frames available for comparison", 0),
        ]
        if gain is not None:
            measurements.insert(4, Measurement("Total charge", electrons, "e-", err * gain, Provenance.CALCULATED,
                                               f"With {gain:.4g} electrons per stored ADU"))  # fmt: skip
        if shape.kind in ("track", "worm"):
            measurements.append(Measurement("Direction", shape.angle_deg, "deg", None, Provenance.CALCULATED,
                                            "From the row direction towards higher row numbers"))  # fmt: skip
        evidence = [
            Evidence(f"Raw pixel ({row['x']}, {row['y']}) of {e.name} holds {row['peak_adu']:.0f} ADU.", Provenance.OBSERVED),
            Evidence("Its neighbours are fainter than they would be next to the core of any star in this frame."),
        ]
        if row["saturated"]:
            evidence.append(Evidence("The brightest pixel is saturated, so the total signal is a lower limit."))
        if hit.pieces > 1:
            others = hit.pieces - 1
            evidence.append(
                Evidence(
                    f"{others} other event{'s lie' if others > 1 else ' lies'} close by in the same exposure, much closer than "
                    "chance explains: probably pieces of one particle's path.",
                    Provenance.INTERPRETATION,
                )
            )
        evidence.append(
            Evidence(
                "Consistent with a charged particle passing through the sensor once."
                if n_other
                else "Could be a particle hit or a hot pixel; one frame cannot decide.",
                Provenance.INTERPRETATION,
            )
        )
        candidate = Candidate(
            category=Category.COSMIC_RAY,
            title=f"{what} of {npix} pixel{'s' if npix > 1 else ''} at ({row['x']}, {row['y']})",
            method=(
                "Raw pixels were compared with opposite neighbours in four directions. A pixel counts when its "
                f"neighbours are below {det.SHARP_MARGIN:.0%} of the lowest share seen beside this frame's stars and "
                f"the difference exceeds {threshold:.1f} sigma in at least two directions. Touching pixels above "
                f"{det.LOW_SIGMA:g} sigma were added, then sensor and sky positions were checked in {n_other} other "
                "frame(s)."
            ),
            quality=quality,
            quality_reasons=reasons,
            sightings=[
                Sighting(
                    e.id or 0, x, y, e.jd_utc_mid,
                    {"total_adu": row["total_adu"], "pixels": npix, "sharpness_sigma": row["sharpness_sigma"]}, mark,
                )
            ],
            dedupe_key=f"cosmic:{e.content_id[:16]}:{row['x']}:{row['y']}",
            measurements=measurements,
            evidence=evidence,
            alternatives=[
                "Natural radioactivity in the surroundings, the camera or its glass (as common as cosmic rays, or more so)",
                "A pixel that is unstable only now and then (random telegraph noise)",
                *(["A hot pixel"] if n_other == 0 else []),
                "A very short flash or glint from a satellite, if the image was too sharp to blur it",
            ],
            follow_up=[
                "Add more exposures from the same camera, which would show whether these pixels ever repeat."
                if n_other < HIGH_FRAMES
                else "Compare with dark frames from the same camera: hits appear there too, stars and glints do not.",
            ],
            extra={"class": row["class"], "shape": shape.kind, "elongation": round(shape.elongation, 2)},
        )  # fmt: skip
        order = {Quality.HIGH: 0, Quality.MEDIUM: 1, Quality.LOW: 2}[quality]
        return (-npix, order, -snr), candidate

    @staticmethod
    def _table(out: EngineResult, tally: _Tally) -> None:
        rows = sorted(tally.rows, key=lambda r: (-r["pixels"], -r["sharpness_sigma"]))
        defects = sorted(tally.defects.values(), key=lambda r: -r["snr"])[:MAX_DEFECT_ROWS]
        kept = rows[: MAX_ROWS - len(defects)]
        out.tables["events"] = kept + defects
        omitted = tally.omitted + len(rows) - len(kept)
        if omitted:
            out.notes.append(f"{omitted} smaller or weaker non-repeating events are counted but left out of the table.")
        if defects:
            out.notes.append(
                f"The table shows the {len(defects)} strongest repeating pixels, each once. Camera and sharpness maps them all."
            )
