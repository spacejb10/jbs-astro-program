"""Asteroids, comets and other objects that move steadily between exposures."""

from __future__ import annotations

import math
import os
import shutil
import zlib
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from scipy.spatial import cKDTree
from scipy.stats import chi2, poisson

from ..core import paths, threads
from ..core.errors import InsufficientData, JbvbsError
from ..core.models import (
    Candidate,
    Category,
    EngineResult,
    Evidence,
    Measurement,
    Provenance,
    Quality,
    Sighting,
)
from ..imaging.registration import apply_transform, invert
from ..imaging.residuals import (
    KnownSky,
    Leftovers,
    SkyMap,
    explained,
    flux_factors,
    leftovers,
    limiting_flux,
    near_bright,
    optional,
    was_followed,
)
from ..imaging.sources import clean_stars
from ..imaging.types import FrameGroup, Master
from . import faint_movers as faint
from .base import AnalysisContext, Engine, Param
from .common import report_frames

GATE = 3.5  # sigma: a true position error in two dimensions exceeds this once in 450 cases
MAX_STEP_ERROR = 4.0  # px: frames whose predicted position is vaguer than this wait until the track is better known
MAX_PAIRS = 200_000  # starting pairs examined per session: a few seconds of work
MAX_GROWN = 3000  # pairs followed through the whole session
CONTROL_FRAMES = 8  # with fewer frames a shuffled order is too often nearly the true one
FULL_SPEED_STEPS = 3  # fast objects are looked for in pairs up to this many frames apart
WIDTH = "Width relative to the stars"
SAME_WIDTHS = 1.7  # star widths: two things closer than this in every exposure are one
WIDE_OBJECT = 1.7  # star widths from which an object may be a comet or an asteroid with dust
TOGETHER = 0.1  # of the speed: a piece of a tail keeps its place beside the object to this much
LIGHT_BETWEEN = 4.0  # sigma of the exposures added up: a tail shines all the way from the object to the piece
MAX_TRAIL_WIDTHS = 10.0  # objects smeared over more star widths than this within one exposure are left to "satellite"


# ---- straight, steady motion ------------------------------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class Motion:
    """x = x0 + vx (t - t0), likewise y. Fitted by weighted least squares with equal errors in x and y."""

    t0: float
    x0: float
    y0: float
    vx: float
    vy: float
    pos_err: float  # 1 sigma per axis at t0
    v_err: float  # 1 sigma per axis
    chi2: float
    rms: float  # distance of the points from the fit, root mean square

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def at(self, t):
        return self.x0 + self.vx * (t - self.t0), self.y0 + self.vy * (t - self.t0)

    def error_at(self, t):
        """Uncertainty per axis of the predicted position. t0 is the weighted mean time, so the terms are independent."""
        return np.sqrt(self.pos_err**2 + (self.v_err * (t - self.t0)) ** 2)


def fit_motion(t: np.ndarray, x: np.ndarray, y: np.ndarray, err: np.ndarray) -> Motion:
    """At least two different times are needed."""
    t, x, y = (np.asarray(v, float) for v in (t, x, y))
    w = 1.0 / np.asarray(err, float) ** 2
    total = w.sum()
    t0, x0, y0 = ((w * v).sum() / total for v in (t, x, y))
    d = t - t0
    spread = (w * d**2).sum()
    if spread <= 0:
        raise ValueError("all positions have the same time")
    vx, vy = (w * d * (x - x0)).sum() / spread, (w * d * (y - y0)).sum() / spread
    r2 = (x - x0 - vx * d) ** 2 + (y - y0 - vy * d) ** 2
    return Motion(
        float(t0), float(x0), float(y0), float(vx), float(vy), float(1 / math.sqrt(total)),
        float(1 / math.sqrt(spread)), float((w * r2).sum()), float(math.sqrt(r2.mean())),
    )  # fmt: skip


def chance_tracks(n_pairs: int, mu: float, k: int) -> float:
    """Expected number of tracks of at least ``k`` detections made by unrelated detections.

    Any pair defines a straight path. ``mu`` is the number of unrelated detections expected within the matching
    distance of a path, summed over the other frames, and k - 2 of them are needed. A chance track contains several
    pairs and is counted for each, so the true number is lower.
    """
    return n_pairs * float(poisson.sf(k - 3, mu)) if k > 2 else float(n_pairs)


def required_detections(n_pairs: int, mu: float, minimum: int, false_alarms: float, n_frames: int) -> int:
    """Smallest track length that chance produces less than ``false_alarms`` times. May exceed ``n_frames``."""
    k = max(3, minimum)
    while k <= n_frames and chance_tracks(n_pairs, mu, k) > false_alarms:
        k += 1
    return k


def pair_steps(n_frames: int) -> list[int]:
    """1, 2, 3, 5, 8, 13 ...: how many frames apart starting pairs are taken. Wide steps reveal slow motion."""
    a, b, out = 1, 2, []
    while a < n_frames:
        out.append(a)
        a, b = b, a + b
    return out


# ---- conversions -----------------------------------------------------------------------------------------------
def calendar(jd: float) -> str:
    """'YYYY MM DD.ddddd' (UTC) of a Julian date."""
    n = round((jd - 2451544.5) * 100_000)  # 2000-01-01T00:00; rounding first lets the day carry over correctly
    day, part = divmod(n, 100_000)
    date = datetime(2000, 1, 1) + timedelta(days=day)
    return f"{date.year:04d} {date.month:02d} {date.day:02d}.{part:05d}"


def rate_reading(arcsec_per_min: float) -> str:
    """Which objects usually move at this speed near opposition. Context only: speed alone identifies nothing."""
    if arcsec_per_min < 0.08:
        return "slower than most main-belt asteroids: distant objects, or asteroids near a stationary point"
    if arcsec_per_min <= 1.2:
        return "typical of main-belt asteroids"
    if arcsec_per_min <= 5:
        return "faster than most main-belt asteroids: Mars-crossers, near-Earth objects and near-Sun comets"
    return "fast: near-Earth objects, or distant artificial satellites"


# ---- linking ------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Points:
    """Unexplained detections of one observing session, by frame."""

    t: np.ndarray  # [frames] minutes from the first frame
    index: list[np.ndarray]  # per frame: positions in the parallel arrays below
    x: np.ndarray
    y: np.ndarray
    err: np.ndarray


@dataclass(slots=True)
class Track:
    members: dict[int, int]  # frame -> detection
    motion: Motion


@dataclass(slots=True)
class SearchStats:
    pairs: int = 0
    mu: float = 0.0
    need: int = 0
    grown: int = 0
    not_grown: int = 0
    faint_left_out: int = 0


class Linker:
    """Finds sets of detections, one per frame, that lie on one straight path at one constant speed."""

    def __init__(self, points: Points, v_min: float, v_max: float, moved_min: float, area: float, check: Callable[[], None]):
        self.p, self.v_min, self.v_max, self.moved_min, self.area = points, v_min, v_max, moved_min, area
        self.check = check
        self.stats = SearchStats()
        every = np.concatenate(points.index) if points.index else np.zeros(0, int)
        self.err = float(np.median(points.err[every])) if every.size else 0.3
        # Largest distance at which a detection may join a settled track.
        self.reach = GATE * math.sqrt(2) * max(self.err, 0.15)

    def _span(self, step: int, dt: float) -> tuple[float, float]:
        """Distances considered for pairs ``step`` frames and ``dt`` minutes apart.

        A pair must be separated by more than its errors to have a direction. Pairs of wide steps serve slow objects
        only, since fast ones are found in close pairs already; this keeps the number of pairs small.
        """
        low = max(self.v_min * dt, 2.5 * math.sqrt(2) * self.err)
        high = self.v_max * dt
        return low, high if step <= FULL_SPEED_STEPS else min(high, 10 * low)

    def search(self, minimum: int, false_alarms: float) -> list[Track]:
        p, s = self.p, self.stats
        index = p.index
        n = len(index)
        trees = self._trees(index)
        pairs = self._count(trees)
        if pairs > MAX_PAIRS:
            # Pairs grow with the square of the list length. Brightest first within each frame.
            share = math.sqrt(MAX_PAIRS / pairs)
            index = [i[: math.ceil(share * len(i))] for i in index]
            s.faint_left_out = sum(len(a) - len(b) for a, b in zip(p.index, index, strict=True))
            trees = self._trees(index)
        self.index, self.trees = index, trees
        s.mu = sum(len(i) for i in index) / self.area * math.pi * self.reach**2
        seeds = self._seeds()
        s.need = required_detections(s.pairs, s.mu, minimum, false_alarms, n)
        if s.need > n or not seeds:
            return []
        first, second, support, misfit = (np.concatenate(c) for c in zip(*seeds, strict=True))
        order = np.lexsort((misfit, -support))
        order = order[support[order] >= min(2, s.need - 2)]
        s.not_grown = max(0, len(order) - MAX_GROWN)
        used: set[int] = set()
        found: list[Track] = []
        frame_of = np.full(len(p.x), -1)
        for f, i in enumerate(index):
            frame_of[i] = f
        for c, o in enumerate(order[:MAX_GROWN]):
            if c % 50 == 0:
                self.check()
            a, b = int(first[o]), int(second[o])
            if a in used or b in used:
                continue
            s.grown += 1
            track = self._grow({int(frame_of[a]): a, int(frame_of[b]): b}, used)
            if track is not None and len(track.members) >= s.need and self._moves(track):
                found.append(track)
                used.update(track.members.values())
        return found

    def _trees(self, index: list[np.ndarray]) -> list[cKDTree | None]:
        return [cKDTree(np.column_stack([self.p.x[i], self.p.y[i]])) if len(i) else None for i in index]

    def _steps(self, trees):
        """(step, frame i, frame j, dt) of all pairs of frames that are compared."""
        for step in pair_steps(len(trees)):
            for i in range(len(trees) - step):
                dt = float(self.p.t[i + step] - self.p.t[i])
                if dt > 0 and trees[i] is not None and trees[i + step] is not None:
                    yield step, i, i + step, dt

    def _count(self, trees) -> int:
        total = 0
        for step, i, j, dt in self._steps(trees):
            low, high = self._span(step, dt)
            if high > low:
                total += int(trees[i].count_neighbors(trees[j], high))
        return total

    def _seeds(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Per pair of frames: detections a and b, how many of up to eight further frames agree, and how well."""
        p, out = self.p, []
        n = len(self.index)
        for step, i, j, dt in self._steps(self.trees):
            self.check()
            low, high = self._span(step, dt)
            if high <= low:
                continue
            near = self.trees[i].sparse_distance_matrix(self.trees[j], high, output_type="ndarray")
            near = near[near["v"] >= low]
            if len(near) == 0:
                continue
            self.stats.pairs += len(near)  # every pair is a trial, whether or not other frames agree
            a, b = self.index[i][near["i"]], self.index[j][near["j"]]
            xa, ya, xb, yb = p.x[a], p.y[a], p.x[b], p.y[b]
            support, misfit = np.zeros(len(a), int), np.zeros(len(a))
            for m in range(-4, 6):
                k = i + m * step
                if m in (0, 1) or not 0 <= k < n or self.trees[k] is None:
                    continue
                u = float(p.t[k] - p.t[i]) / dt
                error = self.err * math.sqrt((1 - u) ** 2 + u**2 + 1)
                limit = min(GATE * error, 8.0)
                where = np.column_stack([xa + u * (xb - xa), ya + u * (yb - ya)])
                distance, _ = self.trees[k].query(where, distance_upper_bound=limit)
                hit = np.isfinite(distance)
                support += hit
                misfit[hit] += (distance[hit] / error) ** 2
            keep = support > 0
            out.append((a[keep], b[keep], support[keep], misfit[keep] / np.maximum(support[keep], 1)))
        return out

    def _fit(self, members: dict[int, int]) -> Motion:
        frames, d = np.array(list(members)), np.array(list(members.values()))
        return fit_motion(self.p.t[frames], self.p.x[d], self.p.y[d], self.p.err[d])

    def _nearest(self, frame: int, motion: Motion, used: set[int], vaguest: float = MAX_STEP_ERROR) -> int | None:
        tree = self.trees[frame]
        if tree is None:
            return None
        t = self.p.t[frame]
        spread = float(motion.error_at(t))
        if spread > vaguest:
            return None
        x, y = motion.at(t)
        distance, k = tree.query([x, y], distance_upper_bound=GATE * math.hypot(spread, 3 * self.err))
        if not math.isfinite(distance):
            return None
        d = int(self.index[frame][k])
        if d in used or distance > GATE * math.hypot(spread, float(self.p.err[d])):
            return None
        return d

    def _grow(self, start: dict[int, int], used: set[int]) -> Track | None:
        """Extend a pair outwards in time, refitting after each new member, then check all frames again."""
        members = dict(start)
        motion = self._fit(members)
        middle = motion.t0
        for f in sorted(range(len(self.index)), key=lambda f: abs(self.p.t[f] - middle)):
            if f in members:
                continue
            d = self._nearest(f, motion, used)
            if d is not None:
                members[f] = d
                motion = self._fit(members)
        # The final membership uses only frames where the path is known about as well as a single detection. That is
        # what the chance estimate assumes; a vaguer prediction would pick up unrelated detections more easily.
        sure = 1.2 * max(self.err, 0.15)
        for _ in range(4):
            again = {f: d for f in range(len(self.index)) if (d := self._nearest(f, motion, used, sure)) is not None}
            if len(again) < 3 or len({float(self.p.t[f]) for f in again}) < 2:
                return None
            motion = self._fit(again)
            if again == members:
                break
            members = again
        members = again
        return Track(dict(sorted(members.items())), motion)

    def _moves(self, track: Track) -> bool:
        """Within the speed limits, and far enough not to be a star measured with errors."""
        m = track.motion
        times = self.p.t[list(track.members)]
        path = m.speed * float(np.ptp(times))
        return m.speed <= self.v_max and m.speed >= max(self.v_min, 5 * m.v_err) and path >= self.moved_min


# ---- checks on a finished track --------------------------------------------------------------------------------------
@dataclass(slots=True)
class Checks:
    """Numbers the rating rests on."""

    n: int
    need: int
    chance_fit: float  # probability of residuals at least this large if the errors are right
    path_px: float  # distance travelled on the sky, px
    fwhm: float
    sensor_path_px: float  # distance travelled across the sensor
    expected: int  # frames within the arc in which it should have been detected
    found_expected: int
    flux_spread: float  # robust relative scatter of brightness
    flux_noise: float  # what the errors predict
    width_ratio: float  # relative to the stars of the same frames
    width_expected: float  # from its own motion during the exposure
    both_sides_of_flip: bool
    has_master: bool
    followed: bool = False  # the telescope kept it at one place on the sensor


def stays_on_sensor(sensor_px: float, path_px: float) -> bool:
    """A defect stays put on the sensor and only appears to move because the field drifts.

    A blurred defect, or a few hot pixels side by side, is not measured at quite the same place every time, so up to a tenth
    of the apparent path is allowed, but no more than 5 px. An asteroid is lost only if it moves exactly as the field drifts.
    """
    return sensor_px < min(max(2.0, 0.1 * path_px), 5.0) and path_px > 3 * max(sensor_px, 0.5)


def is_sensor_fixed(c: Checks) -> bool:
    return stays_on_sensor(c.sensor_path_px, c.path_px) and not c.followed


def sensor_extent(sensor: np.ndarray) -> float:
    """How far apart the detections lie on the sensor, px. From four on, the farthest one is left out: a defect
    that is joined with a single unrelated detection is still a defect."""
    if len(sensor) >= 4:
        away = np.hypot(*(sensor - np.median(sensor, axis=0)).T)
        sensor = np.delete(sensor, int(np.argmax(away)), axis=0)
    return float(np.hypot(*np.ptp(sensor, axis=0)))


def is_smudge(c: Checks) -> bool:
    """Much wider than a star, and seen hardly more often than chance allows or missing from most frames that should
    show it: glow, clouds or a group of warm pixels. A comet is wide as well, but stays visible.
    """
    missing = c.expected >= 4 and c.found_expected < 0.4 * c.expected
    return (c.n < c.need + 2 or missing) and c.width_ratio > 2.5 * max(c.width_expected, 1.0)


def lit_between(m: faint.Maps, at: tuple[float, float, float, float], v: faint.Mover, width: float) -> bool:
    """Whether light fills the way from an object to a fainter one that moves with it. ``width`` of the object itself, px."""
    x, y, vx, vy = at
    way = math.hypot(v.x - x, v.y - y)
    near = 1.5 * width
    if way <= near:
        return True
    share = np.linspace(near / way, 1.0, 9)[:-1]
    light = [
        m.sum((x + (v.x - x) * s) / m.step, (y + (v.y - y) * s) / m.step, (vx + (v.vx - vx) * s) / m.step, (vy + (v.vy - vy) * s) / m.step)
        for s in share
    ]
    return float(np.median(light)) >= LIGHT_BETWEEN


def excuse_width(c: Candidate) -> None:
    """A tail explains why an object is wider than a star, so that no longer counts against it."""
    weak = [r for r in c.quality_reasons if r.startswith("Weakness: ")]
    wide = [r for r in weak if r.startswith("Weakness: its width is")]
    if not wide:
        return
    c.quality_reasons = [r for r in c.quality_reasons if r not in wide] + ["It is wider than a star, which its tail explains."]
    if c.quality == Quality.MEDIUM and len(weak) == len(wide):
        c.quality = Quality.HIGH


def grade(c: Checks) -> tuple[str, list[str]]:
    """High: more detections than chance requires and no failed check. Each failed check is named."""
    reasons = [f"Seen in {c.n} frames on one straight path at constant speed; {c.need} were needed to rule out chance."]
    weak: list[str] = []
    if c.n < c.need + 2:
        weak.append("it has hardly more detections than the minimum")
    if c.chance_fit < 1e-3:
        weak.append("its positions scatter more than their errors allow")
    if c.path_px < 2.5 * c.fwhm:
        weak.append("it moved by less than 2.5 star widths")
    share = c.found_expected / c.expected if c.expected else float("nan")
    if c.expected and share < 0.7:
        weak.append(f"it was detected in only {c.found_expected} of the {c.expected} frames that should show it")
    if c.flux_spread > 0.5 and c.flux_spread > 3 * c.flux_noise:
        weak.append("its brightness jumps from frame to frame")
    if not 0.6 * c.width_expected <= c.width_ratio <= 1.7 * c.width_expected:
        weak.append(f"its width is {c.width_ratio:.2f} times that of the stars where {c.width_expected:.2f} is expected")
    if c.followed:
        reasons.append("The telescope followed it, so it hardly moved on the sensor. Its path in the sky is smoother than that, which no fault of the sensor is.")
    elif c.sensor_path_px < max(2.0, 0.2 * c.path_px):
        weak.append("it hardly moved on the sensor, so a sensor defect is not excluded")
    if not c.has_master:
        weak.append("no combined image was available to remove faint stars")
    if c.expected and share >= 0.7:
        reasons.append(f"Detected in {c.found_expected} of the {c.expected} frames that should show it.")
    if c.both_sides_of_flip:
        reasons.append("Follows the same path on the sky before and after a meridian flip, which no sensor effect does.")
    reasons += [f"Weakness: {t}." for t in weak]
    severe = c.chance_fit < 1e-6 or (c.expected >= 4 and share < 0.4)
    if severe or len(weak) >= 3:
        return Quality.LOW, reasons
    return (Quality.HIGH if not weak else Quality.MEDIUM), reasons


def path_at(c: Candidate, jd: float) -> tuple[float, float, float, float] | None:
    """(x, y, vx, vy) in pixels of the reference and per minute, where an object found in single exposures was at that time."""
    path = c.extra.get("path_reference_px")
    if not path:
        return None
    t = (jd - path["jd"]) * 1440.0
    return path["x"] + path["vx"] * t, path["y"] + path["vy"] * t, path["vx"], path["vy"]


def stays_inside(x: np.ndarray, y: np.ndarray, px: np.ndarray, py: np.ndarray, fwhm: float, width_ratio: float) -> bool:
    """Whether every place lies within the image of an object that was there at the same moment: a second track of the same thing.

    Detection cuts a wide, uneven object such as a comet into pieces now and then, and those line up as well as the object does.
    """
    return bool((np.hypot(x - px, y - py) < max(SAME_WIDTHS, width_ratio) * fwhm).all())


def split_sessions(jd: np.ndarray, gap_hours: float) -> list[np.ndarray]:
    """Indices of uninterrupted runs in a sorted list of times."""
    if len(jd) == 0:
        return []
    return np.split(np.arange(len(jd)), np.flatnonzero(np.diff(jd) > gap_hours / 24) + 1)


class MovingObjectEngine(Engine):
    key = "moving_object"
    version = "1.7"
    title = "Asteroids and comets"
    summary = "Finds faint objects that move in a straight line at constant speed, such as asteroids and comets."
    description = (
        "Every star that belongs to the fixed sky is removed from the list of detections in each exposure, together with "
        "sensor defects and the surroundings of saturated stars. The module then looks for detections in different "
        "exposures that lie on one straight path at one constant speed, using the exposure times. How many are needed "
        "depends on how many unexplained detections there are, so that chance alignments are unlikely. Each track is "
        "checked for sensor drift, missing detections, brightness and shape. A second, slower search adds up "
        "all exposures along many possible motions to find objects too faint for any single exposure. It can be switched off."
    )
    min_exposures = 4
    params = (
        Param("identify", "Find sky positions and check for known asteroids by itself", True,
              "Before the search, exposures without a sky position get one from their stars. After it, every moving object is compared with "
              "the known asteroids. The second part needs online lookups, and the lookup after every analysis, to be on in Settings."),
        Param("min_snr", "Faintest detection (signal-to-noise)", 7.0,
              "Fainter detections find fainter objects but add false ones, and then more detections per track are needed.",
              5.0, 50.0),
        Param("min_detections", "Fewest detections per track", 4,
              "Raised automatically when there are many unexplained detections.", 4, 50),
        Param("min_rate", "Slowest motion (arcsec/min)", 0.1,
              "Main-belt asteroids move at about 0.5. Used when the image scale is known.", 0.001, 60.0),
        Param("max_rate", "Fastest motion (arcsec/min)", 60.0,
              "Near-Earth asteroids can be faster, but then leave trails. Used when the image scale is known.", 0.01, 600.0),
        Param("max_px_per_hour", "Fastest motion without image scale (raw px/h)", 1000.0,
              "Used only when neither sky coordinates nor focal length and pixel size are known.", 1.0, 100000.0),
        Param("false_alarms", "Accepted false tracks per session", 0.01,
              "Average number of tracks that unrelated detections may form. Lower is stricter.", 1e-6, 1.0),
        Param("deep", "Also search for fainter objects (takes longer)", True,
              "Adds up all exposures of a night along many possible motions, which can show asteroids too faint to see in any one of them. "
              "Needs at least 10 exposures. Takes about half a minute more for 45 exposures of a DSLR, and several minutes for many large ones."),
        Param("deep_max_rate", "Fastest motion for fainter objects (arcsec/min)", 1.2,
              "Covers most main-belt asteroids. Twice as fast takes four times as long.", 0.05, 10.0),
        Param("max_candidates", "Most tracks to list per session", 50, "The best supported come first.", 1, 500),
    )  # fmt: skip

    def run(self, ctx: AnalysisContext) -> EngineResult:
        out = EngineResult(
            limitations=[
                "Tried on few real nights with known asteroids so far.",
                "Only straight motion at constant speed within one night is searched. Close near-Earth objects curve "
                "noticeably within hours.",
                "An object so slow that it stays within about its own width for half of the session ends up in the combined "
                "image and is taken for a star. Compare two nights with Flashes and new sources to find such objects.",
                "Objects passing in front of or close to stars are lost in those frames.",
                "Known asteroids are not identified here. Speed and position must be checked against a catalogue.",
            ]
        )
        ctx.progress(0.0, "Grouping exposures")
        groups = ctx.products.groups(ctx.exposures)
        need = max(self.min_exposures, int(ctx.params["min_detections"]))
        usable: list[FrameGroup] = []
        for g in groups:
            if g.exposures[0].is_stack:
                out.notes.append(f"{g.label}: skipped. Stacked images have no single exposure time to follow motion with.")
            elif len(g.dated) < need:
                out.notes.append(f"{g.label}: skipped, {len(g.dated)} exposures have a valid time and {need} are needed.")
            else:
                usable.append(g)
        if not usable:
            most = max((len(g.dated) for g in groups if not g.exposures[0].is_stack), default=0)
            raise InsufficientData(
                f"Finding moving objects needs at least {need} single exposures of one field, each with a valid time. The "
                f"largest such group here has {most}. Stacked images do not count."
            )
        searched = 0
        reasons: list[str] = []
        for i, group in enumerate(usable):
            sub = ctx.subprogress(i / len(usable), (i + 1) / len(usable))
            try:
                searched += self._group(ctx, group, out, sub)
            except InsufficientData as exc:
                reasons.append(f"{group.label}: {exc}")
                out.notes.append(f"{group.label}: not analysed. {exc}")
            finally:
                report_frames(ctx, group, out)
        if not searched:
            raise InsufficientData(" ".join(reasons) or "No session had enough aligned exposures.")
        out.summary.insert(0, Measurement("Moving objects reported", len(out.candidates)))
        out.summary.insert(1, Measurement("Sessions searched", searched))
        ctx.progress(1.0, "Search for moving objects finished")
        return out

    # ---- one group -----------------------------------------------------------------------------------------------
    def _group(
        self, ctx: AnalysisContext, group: FrameGroup, out: EngineResult, progress: Callable[[float, str], None]
    ) -> int:
        frames = ctx.products.register(group, lambda f, m="": progress(0.4 * f, m))
        lost = [e.name for e in group.exposures if e.id in frames and frames[e.id].transform is None]
        if lost:
            out.notes.append(f"{group.label}: {len(lost)} frame(s) could not be aligned and were not used (first: {lost[0]}).")
        undated = len(group.exposures) - len(group.dated)
        if undated:
            out.notes.append(f"{group.label}: {undated} frame(s) without a valid time were not used.")
        dated = [e for e in group.dated if e.id in frames and frames[e.id].transform is not None]
        if len(dated) < self.min_exposures:
            raise InsufficientData(f"Only {len(dated)} dated frames could be aligned; {self.min_exposures} are needed.")
        known: KnownSky | None = None
        master: Master | None = None
        try:
            master = ctx.products.master(group, lambda f, m="": progress(0.4 + 0.4 * f, m))
            known = KnownSky.of(master)
            if not ctx.params["deep"]:
                master = None  # large
            if len(known.sources) == 0:
                known = None
        except (JbvbsError, MemoryError) as exc:
            ctx.check_cancelled()
            ctx.warn(f"{group.label}: no combined image could be made ({exc or 'not enough memory'}).")
        if known is None:
            out.notes.append(
                f"{group.label}: without a combined image, positions repeating in at least 30 % of the frames were taken as "
                "stars. Faint stars add false detections, so more detections per track are needed."
            )
        reference = next(e for e in group.exposures if e.id == group.reference_id)
        factors = flux_factors(dated, frames, reference)
        progress(0.82, "Removing stars and sensor defects")
        left = leftovers(dated, frames, factors, known, float(ctx.params["min_snr"]), spare_followed=True)
        if left is None:
            raise InsufficientData("The star size could not be measured, or too few frames are aligned.")
        out.tables.setdefault("detections_removed", []).extend(
            {"field": group.label, "reason": why, "count": int(n)} for why, n in left.removed.items()
        )
        sky = SkyMap(ctx.products, group.exposures, frames, group.reference_id)
        jd = np.array([e.jd_utc_mid for e in left.exposures], float)
        sessions = split_sessions(jd, ctx.settings.session_gap_hours)
        done = 0
        for s, members in enumerate(sessions):
            name = group.label if len(sessions) == 1 else f"{group.label}, night {s + 1}"
            begin, part = 0.84 + 0.16 * s / len(sessions), 0.16 / len(sessions)
            progress(begin, f"Linking detections: {name}")
            if len(members) < self.min_exposures:
                out.notes.append(f"{name}: {len(members)} aligned frames are too few to follow motion.")
                continue
            before = len(out.candidates)
            searched = self._session(ctx, group, left, known, sky, jd, members, name, out)
            done += searched
            if searched:
                self._fainter(ctx, group, left, master, sky, jd, members, name, out, out.candidates[before:],
                              lambda f, m="", b=begin, p=part: progress(b + p * (0.1 + 0.9 * f), m))  # fmt: skip
        if not done:
            raise InsufficientData("No single night had enough aligned frames spread over time.")
        return done

    def _limits(self, ctx: AnalysisContext, left: Leftovers, members: np.ndarray, arc: float, sky: SkyMap) -> tuple[float, float, list[str]]:
        """(slowest, fastest) motion searched in px/min, with remarks on what limited them."""
        p, remarks = ctx.params, []
        if sky.arcsec_per_px:
            low, high = p["min_rate"] / sky.arcsec_per_px, p["max_rate"] / sky.arcsec_per_px
        else:
            low, high = 0.0, p["max_px_per_hour"] / left.products[0].scale / 60
        low = max(low, left.fwhm / arc)  # anything slower does not move by its own width in the whole session
        longest = max((left.exposures[i].exposure_s or 0.0 for i in members), default=0.0) / 60
        if longest > 0 and high > MAX_TRAIL_WIDTHS * left.fwhm / longest:
            high = MAX_TRAIL_WIDTHS * left.fwhm / longest
            remarks.append("faster objects would be smeared into trails within one exposure; use Satellite trails for those")
        return low, high, remarks

    def _session(
        self, ctx: AnalysisContext, group: FrameGroup, left: Leftovers, known: KnownSky | None, sky: SkyMap,
        jd: np.ndarray, members: np.ndarray, name: str, out: EngineResult,
    ) -> int:  # fmt: skip
        t = (jd[members] - jd[members[0]]) * 1440.0
        arc = float(t[-1])
        if arc <= 0:
            out.notes.append(f"{name}: all frames have the same time, so no motion could be followed.")
            return 0
        slow, fast, remarks = self._limits(ctx, left, members, arc, sky)
        unit, factor = ("arcsec/min", sky.arcsec_per_px) if sky.arcsec_per_px else ("raw px/h", left.products[0].scale * 60.0)
        factor = float(factor or 1.0)
        if fast <= slow:
            out.notes.append(
                f"{name}: the session lasts {arc:.0f} min. Objects within the chosen speed limits would not move by a star "
                "width, so nothing could be found."
            )
            return 0
        shape = known.covered.shape if known is not None else left.products[0].shape
        area = float(shape[0] * shape[1])
        index = [np.flatnonzero(left.frame == f) for f in members]
        points = Points(t, index, left.x, left.y, left.err)
        linker = Linker(points, slow, fast, max(left.fwhm, 1.5), area, ctx.check_cancelled)
        alarms = float(ctx.params["false_alarms"])
        tracks = linker.search(int(ctx.params["min_detections"]), alarms)
        need = linker.stats.need
        # Control: the same search on the detections left over, with the times of the frames shuffled. Steady motion
        # does not survive shuffling, so whatever is found shows how well clutter imitates a track in this session.
        control = self._control(points, tracks, slow, fast, linker.moved_min, area, ctx, alarms)
        if control:
            longest = max(len(c.members) for c in control)
            if longest >= need:
                need = longest + 1
                out.notes.append(
                    f"{name}: a control search with shuffled times also gave {len(control)} track(s) of up to {longest} "
                    f"detections, so {need} were required."
                )
            tracks = [k for k in tracks if len(k.members) >= need]
        total = int(sum(len(i) for i in index))
        out.notes.append(
            f"{name}: {total} unexplained detections in {len(members)} frames over {arc:.0f} min gave {linker.stats.pairs} "
            f"starting pairs. A track needed {need} detections, for which {chance_tracks(linker.stats.pairs, linker.stats.mu, need):.1e} "
            "chance tracks are expected."
        )
        if need > len(members):
            out.notes.append(f"{name}: that is more than there are frames, so no track could be accepted. Raise the faintest detection level.")
        if linker.stats.faint_left_out:
            out.notes.append(f"{name}: the {linker.stats.faint_left_out} faintest unexplained detections were left out to limit the search.")
        if linker.stats.not_grown:
            out.notes.append(f"{name}: {linker.stats.not_grown} weaker starting pairs were not followed.")
        for text in remarks:
            out.notes.append(f"{name}: motion was searched up to {fast * factor:.3g} {unit}; {text}.")
        made: list[tuple[Track, Checks]] = []
        fixed = smudges = 0
        for k in tracks:
            c = self._checks(k, left, members, t, known, need, float(ctx.params["min_snr"]))
            if is_sensor_fixed(c):
                fixed += 1
            elif is_smudge(c):
                smudges += 1
            else:
                made.append((k, c))
        if fixed:
            out.notes.append(f"{name}: {fixed} track(s) rejected because they stay at one place on the sensor while the field drifts.")
        if smudges:
            out.notes.append(
                f"{name}: {smudges} track(s) rejected because their detections are more than 2.5 times as wide as the stars and "
                "they are missing from most frames or hardly more than the fewest needed. A comet would be seen more often."
            )
        made.sort(key=lambda kc: (-len(kc[0].members), kc[0].motion.rms))
        single: list[tuple[Track, Checks]] = []
        for k, c in made:
            d, f = np.array(list(k.members.values())), np.array(list(k.members))
            if not any(stays_inside(left.x[d], left.y[d], *a.motion.at(t[f]), left.fwhm, b.width_ratio) for a, b in single):
                single.append((k, c))
        if len(single) < len(made):
            out.notes.append(f"{name}: {len(made) - len(single)} track(s) were parts of an object that is listed already, so they are not listed again.")
            made = single
        cap = int(ctx.params["max_candidates"])
        if len(made) > cap:
            out.notes.append(f"{name}: {len(made) - cap} further tracks with fewer detections are not listed.")
        for k, c in made[:cap]:
            out.candidates.append(self._candidate(ctx, group, left, members, t, k, c, sky, need, linker, name))
        depth = float(np.median([limiting_flux(left.products[i], left.factors[i].value, ctx.params["min_snr"]) for i in members]))
        slow_limit = 4 * left.fwhm / arc
        if not made:
            out.notes.append(
                f"{name}: no moving object was found. The search covered {slow * factor:.3g} to {fast * factor:.3g} {unit} "
                f"for objects brighter than about {depth:.3g} ADU per exposure (signal-to-noise {ctx.params['min_snr']:g}) in at "
                f"least {need} frames. Below about {slow_limit * factor:.2g} {unit} an object may have been taken for a star."
            )
        out.summary += [
            Measurement(f"{name}: unexplained detections", total, note="After removing stars, halos and sensor defects."),
            Measurement(f"{name}: detections needed per track", need),
            Measurement(f"{name}: slowest motion searched", slow * factor, unit),
            Measurement(f"{name}: fastest motion searched", fast * factor, unit),
            Measurement(f"{name}: faintest detectable object", depth, "ADU per exposure", note="Reference frame level."),
        ]
        return 1

    @staticmethod
    def _control(
        points: Points, tracks: list[Track], slow: float, fast: float, moved: float, area: float, ctx: AnalysisContext,
        alarms: float,
    ) -> list[Track]:  # fmt: skip
        n = len(points.t)
        if n < CONTROL_FRAMES:
            return []
        used = {d for k in tracks for d in k.members.values()}
        order = np.random.default_rng(0).permutation(n)  # fixed seed: the same data always give the same result
        index = [points.index[f] for f in order]
        index = [i[~np.isin(i, list(used))] for i in index] if used else index
        shuffled = Points(points.t, index, points.x, points.y, points.err)
        return Linker(shuffled, slow, fast, moved, area, ctx.check_cancelled).search(int(ctx.params["min_detections"]), alarms)

    # ---- fainter objects -------------------------------------------------------------------------------------------
    def _fainter(
        self, ctx: AnalysisContext, group: FrameGroup, left: Leftovers, master: Master | None, sky: SkyMap, jd: np.ndarray,
        members: np.ndarray, name: str, out: EngineResult, listed: list[Candidate], progress: Callable[[float, str], None],
    ) -> None:  # fmt: skip
        """The search for fainter objects if it is wanted. Without it the result says so, and its failure costs no other finding."""
        if not ctx.params["deep"]:
            out.notes.append(
                f"{name}: the search for fainter objects was switched off, so asteroids too faint for a single exposure were not looked for. "
                "Switch it on in the advanced settings of Asteroids and comets."
            )
            return
        shelf = paths.cache_dir() / "faint"
        try:
            self._deep(ctx, group, left, master, sky, jd, members, name, out, listed, progress, shelf)
        except MemoryError:
            ctx.warn(f"{name}: there was not enough free memory to search for fainter objects. Close other programs and run it again.")
        finally:
            _clear(shelf)

    def _deep(
        self, ctx: AnalysisContext, group: FrameGroup, left: Leftovers, master: Master | None, sky: SkyMap, jd: np.ndarray,
        members: np.ndarray, name: str, out: EngineResult, listed: list[Candidate], progress: Callable[[float, str], None], shelf: Path,
    ) -> None:  # fmt: skip
        if master is None:
            out.notes.append(f"{name}: fainter objects could not be searched for without a combined image.")
            return
        if len(members) < faint.FEWEST:
            out.notes.append(f"{name}: {len(members)} exposures are too few to search for fainter objects; {faint.FEWEST} are needed.")
            return
        middle = (jd[members[0]] + jd[members[-1]]) / 2
        t = (jd[members] - middle) * 1440.0
        arc = float(np.ptp(t))
        slow, fast, _ = self._limits(ctx, left, members, arc, sky)
        slow = max(slow, 3 * left.fwhm / arc)  # slower ones are part of the combined image
        if sky.arcsec_per_px:
            fast = min(fast, ctx.params["deep_max_rate"] / sky.arcsec_per_px)
        if fast <= slow:
            out.notes.append(f"{name}: the session is too short to search for fainter objects that move this slowly.")
            return
        products = [left.products[i] for i in members]
        factors = [left.factors[i].value for i in members]
        rms = np.array([p.bkg_rms * f for p, f in zip(products, factors, strict=True)])
        level = float(np.median(rms))
        noise = np.maximum(np.where(np.isfinite(master.std), master.std, level), 0.8 * level).astype(np.float32)
        blocked = faint.blocked_by_stars(master.mean, level / math.sqrt(master.n_frames), master.count, master.n_frames)
        free = psutil.virtual_memory().available
        step = faint.grid_step(master.mean.shape, left.fwhm, len(members), math.inf)
        small = (-(-master.mean.shape[0] // step), -(-master.mean.shape[1] // step))
        strip = faint.strip_rows(small, len(members), free)
        maps: list[np.ndarray] = []
        if strip:
            maps = self._room_on_disk(shelf, len(members), small)
            if not maps:
                strip, step = 0, faint.grid_step(master.mean.shape, left.fwhm, len(members), free)
        most = faint.unit_for(level / rms)

        def read(n: int) -> np.ndarray:
            return ctx.products.aligned(left.exposures[members[n]], products[n], factors[n], master.mean.shape)

        for n, image in enumerate(threads.ahead(read, len(members), wait=bool(strip))):  # with little memory one image at a time
            progress(0.35 * n / len(members), f"Preparing exposures for the fainter search ({n + 1} of {len(members)})")
            z = faint.whole(faint.snr_map(image, master.mean, noise, blocked, left.fwhm)[::step, ::step], level / rms[n], most)
            if strip:
                maps[n][:] = z
            else:
                maps.append(z)
        m = faint.Maps(maps, most, level / rms, t, step, left.fwhm / step, strip)
        found = faint.search(m, slow, fast, ctx.check_cancelled, lambda f, text: progress(0.35 + 0.65 * f, text))
        unit, factor = ("arcsec/min", sky.arcsec_per_px) if sky.arcsec_per_px else ("raw px/h", left.products[0].scale * 60.0)
        factor = float(factor or 1.0)
        for text in found.notes:
            out.notes.append(f"{name}: in the search for fainter objects, {text}.")
        new, again, fixed = [], 0, 0
        for v in found.movers:
            places = np.array([self._on_sensor(p, v, q) for p, q in zip(products, t, strict=True)])
            if stays_on_sensor(sensor_extent(places), v.speed * arc) or faint.from_a_spot(places, v.each, left.fwhm):
                fixed += 1
            elif any(self._same_object(c, v, middle, left.fwhm) for c in listed):
                again += 1
            else:
                new.append(v)
        if step > faint.grid_step(master.mean.shape, left.fwhm, 1, math.inf):
            ctx.warn(f"{name}: there was too little free memory for the full search for fainter objects, so it was done more coarsely and the "
                             "faintest ones may be missed. Close other programs and run it again.")  # fmt: skip
        glare = faint.turning_glare(new, master.sources, arc)
        new, round_stars = [v for v, g in zip(new, glare, strict=True) if not g], sum(glare)
        new, joined = self._tails(listed, new, m, middle, left.fwhm, sky)
        cap = int(ctx.params["max_candidates"])
        if len(new) > cap:
            out.notes.append(f"{name}: only the {cap} clearest of {len(new)} fainter objects are listed.")
        for v in new[:cap]:
            out.candidates.append(self._faint_candidate(ctx, group, left, members, t, v, m, found, sky, name))
        text = (f"{name}: for fainter objects, {len(members)} exposures were added up along {found.motions} motions from {slow * factor:.2g} to "
                f"{found.fastest * factor:.2g} {unit}. A sum needed a signal-to-noise of {found.need:.1f}; the best dark spot, which "
                f"cannot be real, reached {found.control:.1f}. {len(new)} new object(s) found")  # fmt: skip
        text += f", {again} that the ordinary search had found already" if again else ""
        text += f", {joined} that belong to the tail of a listed object" if joined else ""
        text += f", {found.weak} rejected as no clearer than such spots, not there all the time or not like a point" if found.weak else ""
        text += f", {fixed} rejected as fixed to the sensor" if fixed else ""
        text += f", {round_stars} rejected as the glare of bright stars, which turned around them by the same angle" if round_stars else ""
        out.notes.append(text + ".")
        out.summary.append(Measurement(f"{name}: fainter objects found by adding up", len(new), note="Too faint to see in single exposures."))

    @staticmethod
    def _room_on_disk(shelf: Path, n: int, shape: tuple[int, int]) -> list[np.ndarray]:
        """A file for the maps, for a computer with little free memory. Empty if the disk is nearly full as well."""
        try:
            shelf.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(shelf).free < 2 * n * shape[0] * shape[1] + 1_000_000_000:
                return []
            return faint.shelf(shelf / f"maps-{os.getpid()}.tmp", n, shape)
        except OSError:
            return []

    @staticmethod
    def _on_sensor(p: Any, v: faint.Mover, t: float) -> tuple[float, float]:
        x, y = apply_transform(invert(p.transform), v.x + v.vx * t, v.y + v.vy * t)
        return float(x), float(y)

    @staticmethod
    def _same_object(c: Candidate, v: faint.Mover, middle: float, fwhm: float) -> bool:
        at = path_at(c, middle)
        if at is None:
            return False
        x, y, vx, vy = at
        return math.hypot(x - v.x, y - v.y) < 3 * fwhm and math.hypot(vx - v.vx, vy - v.vy) < 0.3 * max(v.speed, 1e-9)

    @staticmethod
    def _tails(
        listed: list[Candidate], new: list[faint.Mover], m: faint.Maps, middle: float, fwhm: float, sky: SkyMap
    ) -> tuple[list[faint.Mover], int]:
        """Pieces of a comet's or active asteroid's tail are joined to it and named there. Returns the other findings and how many were joined.

        Two asteroids can share their motion by chance. So the object itself must be wide, and light must fill the way to the piece.
        """
        rest, joined = new, 0
        for c in listed:
            at, width = path_at(c, middle), next((q.value for q in c.measurements if q.name == WIDTH), None)
            if at is None or not isinstance(width, float) or width < WIDE_OBJECT:
                continue
            x, y, vx, vy = at
            speed = math.hypot(vx, vy)
            pieces = [v for v in rest if math.hypot(v.vx - vx, v.vy - vy) < TOGETHER * speed and lit_between(m, at, v, width * fwhm)]
            if not pieces:
                continue
            rest = [v for v in rest if not any(v is q for q in pieces)]
            joined += len(pieces)
            far = max(pieces, key=lambda v: math.hypot(v.x - x, v.y - y))
            length = math.hypot(far.x - x, far.y - y)
            long = f"{length * sky.arcsec_per_px / 60:.1f} arcmin" if sky.arcsec_per_px else f"{length:.0f} px"
            angle = sky.position_angle(x, y, far.x, far.y)
            towards = f", towards position angle {angle:.0f} degrees" if angle is not None else ""
            c.evidence.append(Evidence(
                f"It seems to have a tail: with the exposures added up along its motion, light follows it up to {long} away{towards}. "
                f"{len(pieces)} brighter spot(s) in it move along with the object and are counted as part of it, not as objects of their own.",
                Provenance.INTERPRETATION,
            ))  # fmt: skip
            c.extra["tail"] = [{"jd": middle, "x": v.x, "y": v.y, "vx": v.vx, "vy": v.vy, "snr": v.snr} for v in pieces]
            excuse_width(c)
        return rest, joined

    def _faint_candidate(
        self, ctx: AnalysisContext, group: FrameGroup, left: Leftovers, members: np.ndarray, t: np.ndarray, v: faint.Mover, m: faint.Maps,
        found: faint.Outcome, sky: SkyMap, name: str,
    ) -> Candidate:  # fmt: skip
        scale, per_px = left.products[0].scale, sky.arcsec_per_px
        x, y = v.x + v.vx * t, v.y + v.vy * t
        ra, dec = sky.radec(x, y)
        sightings = []
        for n, i in enumerate(members):
            e, p = left.exposures[i], left.products[i]
            rx, ry = p.to_raw(*self._on_sensor(p, v, t[n]))
            if not (0 <= rx < p.shape[1] * scale and 0 <= ry < p.shape[0] * scale):
                continue
            sightings.append(Sighting(
                exposure_id=e.id or 0, x=rx, y=ry, jd_utc_mid=e.jd_utc_mid,
                values={"ra_deg": optional(ra[n]), "dec_deg": optional(dec[n]), "snr": float(v.each[n])},
                shape={"type": "circle", "r": max(8.0, 2.5 * left.fwhm * scale)}))  # fmt: skip
        n = len(sightings)
        arc = float(np.ptp(t))
        middle = int(np.argmin(np.abs(t)))
        speed = f"{v.speed * per_px:.2f} arcsec/min" if per_px else f"{v.speed * scale * 60:.0f} px/h"
        error = 2.0 * left.fwhm / v.snr / arc  # roughly: the place at each end is known to about the star width over the signal-to-noise
        margin = v.snr - found.need
        reasons = [
            f"All {len(members)} exposures added up along its motion reach a signal-to-noise of {v.snr:.1f}. {found.need:.1f} was needed, given how many "
            f"places and motions were tried, and the best dark spot, which cannot be real, reached only {found.control:.1f}.",
            "Its light is there throughout the night, not only in a few exposures, and it is shaped like a point.",
        ]
        if margin < 1:
            reasons.append("Weakness: it is hardly above the limit. A leftover of stars or of the sensor is possible.")
        reasons.append("Weakness: no single exposure shows it clearly, so it cannot be followed by eye.")
        angle = sky.position_angle(float(x[0]), float(y[0]), float(x[-1]), float(y[-1]))
        speeds = [Measurement("Speed", v.speed * scale * 60, "raw px/h", error * scale * 60, Provenance.MODELLED)]
        if per_px:
            speeds.insert(0, Measurement("Speed", v.speed * per_px, "arcsec/min", error * per_px, Provenance.MODELLED, f"Image scale from {sky.scale_source}."))
        if angle is not None:
            speeds.append(Measurement("Direction of motion (position angle)", angle, "deg", math.degrees(error / v.speed), Provenance.MODELLED, "From north towards east."))
        evidence = [
            Evidence(f"It appears only when {len(members)} exposures are added up along one motion. The marks show the calculated place in each exposure.", Provenance.INTERPRETATION),
            Evidence(f"It moved {v.speed * arc * scale:.0f} raw px between the first and the last exposure."),
        ]  # fmt: skip
        if per_px:
            evidence.append(Evidence(f"The speed is {rate_reading(v.speed * per_px)}.", Provenance.INTERPRETATION))
        first = left.exposures[members[0]]
        return Candidate(
            category=Category.MOVING_OBJECT,
            title=f"Possible faint moving object, {speed}, from {len(members)} exposures added up",
            method=(
                f"The combined image was taken away from {len(members)} exposures. These were added up along {found.motions} straight motions at constant "
                f"speed. Sums of at least {found.need:.1f} sigma were kept if the light was there throughout and shaped like a point."
            ),
            quality=Quality.MEDIUM if margin >= 1 else Quality.LOW,
            quality_reasons=reasons,
            sightings=sightings,
            dedupe_key=f"moving-faint:{first.content_id[:12]}:{round(v.x * scale / 12)}:{round(v.y * scale / 12)}",
            measurements=[Measurement("Signal-to-noise of the sum", v.snr, "", note="Of all exposures together."), *speeds,
                          Measurement("Typical signal-to-noise in one exposure", float(np.median(v.each))),
                          Measurement("Time between first and last exposure", arc, "min")],
            evidence=evidence,
            alternatives=[
                "A known asteroid: by far the most likely explanation",
                "Noise, or leftovers of stars, that add up by chance",
                "A faint reflection that wanders as the field drifts",
            ],
            follow_up=[
                "Look it up with the catalogue check, which compares its place, time and speed with known asteroids.",
                "If nothing known is there, observe the field again the same or the next night.",
            ],
            ra_deg=optional(ra[middle]),
            dec_deg=optional(dec[middle]),
            extra={"group": group.key, "session": name, "added_up": n, "stack": faint.picture(m, v), "sky_solution_from": sky.source},
        )  # fmt: skip

    # ---- checks ----------------------------------------------------------------------------------------------------
    def _checks(
        self, k: Track, left: Leftovers, members: np.ndarray, t: np.ndarray, known: KnownSky | None, need: int, min_snr: float
    ) -> Checks:
        f = np.array(list(k.members))
        d = np.array(list(k.members.values()))
        m, rows = k.motion, left.rows[d]
        products = [left.products[members[i]] for i in f]
        flux, err = left.flux[d], left.flux_err[d]
        level = float(np.median(flux))
        sensor = np.column_stack([rows["x"], rows["y"]])
        turned = [abs(math.degrees(math.atan2(p.transform[1, 0], p.transform[0, 0]))) > 90 for p in products]  # type: ignore[index]
        # Width of a star image smeared by uniform motion: a line of length L adds L^2/12 to the variance.
        ratio, smeared = [], []
        for i, p, r in zip(f, products, rows, strict=True):
            if np.isfinite(p.fwhm_px) and np.isfinite(r["fwhm"]):
                trail = m.speed * (left.exposures[members[i]].exposure_s or 0.0) / 60
                sigma2 = (p.fwhm_px / 2.3548) ** 2
                ratio.append(float(r["fwhm"]) / p.fwhm_px)
                # The half-light radius averages both axes, hence only half of the added variance counts.
                smeared.append(math.sqrt((sigma2 + trail**2 / 24) / sigma2))
        expected, found = self._completeness(k, left, members, t, known, level, max(10.0, 1.4 * min_snr))
        return Checks(
            n=len(d),
            need=need,
            chance_fit=float(chi2.sf(m.chi2, 2 * len(d) - 4)),
            path_px=m.speed * float(np.ptp(t[f])),
            fwhm=left.fwhm,
            sensor_path_px=sensor_extent(sensor),
            expected=expected,
            found_expected=found,
            flux_spread=1.4826 * float(np.median(np.abs(flux - level))) / level if level > 0 else float("inf"),
            flux_noise=float(np.median(err)) / level if level > 0 else float("inf"),
            width_ratio=float(np.median(ratio)) if ratio else 1.0,
            width_expected=float(np.median(smeared)) if smeared else 1.0,
            both_sides_of_flip=any(turned) and not all(turned),
            has_master=known is not None,
            followed=was_followed(sensor, np.column_stack([left.x[d], left.y[d]]), t[f], float(np.median(ratio)) if ratio else float("nan")),
        )

    @staticmethod
    def _completeness(
        k: Track, left: Leftovers, members: np.ndarray, t: np.ndarray, known: KnownSky | None, level: float, safe_snr: float
    ) -> tuple[int, int]:
        """(frames between first and last sighting that should show the object, how many of them do)."""
        shape = known.covered.shape if known is not None else left.products[0].shape
        first, last = min(k.members), max(k.members)
        expected = found = 0
        for f in range(first, last + 1):
            p, factor = left.products[members[f]], left.factors[members[f]].value
            x, y = (float(v) for v in k.motion.at(t[f]))
            px, py = apply_transform(invert(p.transform), x, y)  # type: ignore[arg-type]
            if not (10 <= px <= p.shape[1] - 11 and 10 <= py <= p.shape[0] - 11):
                continue
            if not (10 <= x <= shape[1] - 11 and 10 <= y <= shape[0] - 11):
                continue
            if known is not None:
                at = (np.array([x]), np.array([y]))
                blocked = explained(*at, np.array([level]), np.array([0.1 * level]), known.sources, left.fwhm)
                if not known.covered[round(y), round(x)] or blocked[0] or near_bright(*at, known.sources, left.fwhm)[0]:
                    continue
                if known.shines(*at, np.array([level]), np.array([0.1 * level]), left.fwhm)[0]:
                    continue
            limit = limiting_flux(p, factor, safe_snr)
            if not np.isfinite(limit) or level < limit:
                continue  # too faint for a safe detection in this frame, so its absence would mean nothing
            expected += 1
            found += f in k.members
        return expected, found

    # ---- report ----------------------------------------------------------------------------------------------------
    def _candidate(
        self, ctx: AnalysisContext, group: FrameGroup, left: Leftovers, members: np.ndarray, t: np.ndarray, k: Track,
        c: Checks, sky: SkyMap, need: int, linker: Linker, name: str,
    ) -> Candidate:  # fmt: skip
        m = k.motion
        quality, reasons = grade(c)
        f, d = np.array(list(k.members)), np.array(list(k.members.values()))
        scale = left.products[0].scale
        ra, dec = sky.radec(left.x[d], left.y[d])
        flux, err = left.flux[d], left.flux_err[d]
        level = float(np.median(flux))
        sightings = []
        fx, fy = m.at(t[f])
        for n, (i, j) in enumerate(zip(f, d, strict=True)):
            e, p = left.exposures[members[i]], left.products[members[i]]
            rx, ry = p.to_raw(float(left.rows["x"][j]), float(left.rows["y"][j]))
            sightings.append(
                Sighting(
                    exposure_id=e.id or 0, x=rx, y=ry, jd_utc_mid=e.jd_utc_mid,
                    values={
                        "ra_deg": optional(ra[n]),
                        "dec_deg": optional(dec[n]),
                        "flux_adu": float(flux[n]),
                        "flux_err_adu": float(err[n]),
                        "snr": float(left.rows["snr"][j]),
                        "fwhm_px": float(left.rows["fwhm"][j]) * scale,
                        "residual_px": float(math.hypot(left.x[j] - fx[n], left.y[j] - fy[n])) * scale,
                    },
                    shape={"type": "circle", "r": max(8.0, 2.5 * left.fwhm * scale)},
                )
            )  # fmt: skip
        first, last = float(t[f].min()), float(t[f].max())
        (xa, ya), (xb, yb) = m.at(first), m.at(last)
        angle = sky.position_angle(float(xa), float(ya), float(xb), float(yb))
        middle = len(d) // 2
        rx, ry = sightings[middle].x, sightings[middle].y
        per_px = sky.arcsec_per_px
        start = left.exposures[members[f[0]]]
        speed_text = f"{m.speed * per_px:.2f} arcsec/min" if per_px else f"{m.speed * scale * 60:.0f} px/h"
        chance = chance_tracks(linker.stats.pairs, linker.stats.mu, len(d))
        extra: dict[str, Any] = {
            "group": group.key,
            "session": name,
            "motion_reference_px_per_min": {"vx": m.vx, "vy": m.vy, "error": m.v_err},
            "sky_solution_from": sky.source,
            "path_reference_px": {"jd": float(left.exposures[members[0]].jd_utc_mid or 0) + m.t0 / 1440, "x": m.x0, "y": m.y0, "vx": m.vx, "vy": m.vy},
        }
        return Candidate(
            category=Category.MOVING_OBJECT,
            title=f"Possible moving object, {speed_text}, {len(d)} detections",
            method=(
                f"Star-like detections above signal-to-noise {ctx.params['min_snr']:g} that no star of the combined image "
                "explains were linked along straight paths at constant speed, using mid-exposure times. A detection joins "
                f"within {GATE:g} sigma of the predicted place. {linker.stats.pairs} starting pairs were tried, so {need} "
                f"detections were required to keep chance tracks below {ctx.params['false_alarms']:g} per session."
            ),
            quality=quality,
            quality_reasons=reasons,
            sightings=sightings,
            dedupe_key=f"moving:{start.content_id[:12]}:{round((sightings[0].x or 0) / 8)}:{round((sightings[0].y or 0) / 8)}",
            measurements=self._measurements(k, c, left, d, sky, angle, last - first, level, flux, err, scale),
            evidence=self._evidence(c, m, sky, chance, len(d), scale),
            alternatives=[
                "A known asteroid or comet: by far the most likely explanation for a steady track",
                "Unrelated noise, hot pixels or cosmic rays that line up by chance",
                "A reflection inside the telescope that wanders as the field drifts",
                "A distant artificial satellite in a high orbit",
            ],
            follow_up=[
                "Look at the frames in sequence with the marks switched on and off.",
                "Check the position and time with the Minor Planet Center's MPChecker and with SkyBoT (IMCCE).",
                "If nothing known is found there, observe the field again the same or the next night at the predicted place.",
                "Stack the frames shifted along the motion to see the object more clearly, or a tail.",
            ],
            ra_deg=optional(ra[middle]),
            dec_deg=optional(dec[middle]),
            extra={**extra, "position_from": f"sighting {middle + 1}, at x {rx:.1f}, y {ry:.1f}"},
        )

    @staticmethod
    def _measurements(
        k: Track, c: Checks, left: Leftovers, d: np.ndarray, sky: SkyMap, angle: float | None, arc: float, level: float,
        flux: np.ndarray, err: np.ndarray, scale: int,
    ) -> list[Measurement]:  # fmt: skip
        m, per_px = k.motion, sky.arcsec_per_px
        out = [Measurement("Speed", m.speed * scale * 60, "raw px/h", m.v_err * scale * 60, Provenance.MODELLED)]
        if per_px:
            out.insert(0, Measurement("Speed", m.speed * per_px, "arcsec/min", m.v_err * per_px, Provenance.MODELLED,
                                      f"Image scale from {sky.scale_source}."))  # fmt: skip
        turn = math.degrees(m.v_err / m.speed)
        if angle is not None:
            out.append(Measurement("Direction of motion (position angle)", angle, "deg", turn, Provenance.MODELLED,
                                   "From north towards east."))  # fmt: skip
        else:
            out.append(Measurement("Direction of motion in the image", math.degrees(math.atan2(m.vy, m.vx)) % 360, "deg", turn,
                                   Provenance.MODELLED, "In the reference frame, from +x towards +y (downwards on screen)."))  # fmt: skip
        out += [
            Measurement("Time between first and last detection", arc, "min"),
            Measurement("Distance travelled", c.path_px * scale, "raw px"),
            Measurement("Scatter about the straight path (rms)", m.rms * scale, "raw px", note=f"Expected from the errors: "
                        f"{float(np.sqrt(2 * np.mean(left.err[d] ** 2))) * scale:.2f}."),
            Measurement("Typical brightness", level, "ADU per exposure", 1.25 * float(np.median(err)) / math.sqrt(len(d)),
                        note="At the brightness level of the reference frame."),
            Measurement("Brightness scatter between frames", c.flux_spread, "of the median", note=f"Noise alone gives {c.flux_noise:.2f}."),
            Measurement(WIDTH, c.width_ratio, "x"),
        ]  # fmt: skip
        ref = next((p for p in left.products if p.transform is not None and np.allclose(p.transform, np.eye(3))), None)
        if ref is not None and level > 0:
            stars = ref.sources[clean_stars(ref.sources)]["flux"][:20]  # brightest first
            if len(stars) >= 5:
                out.append(Measurement("Magnitudes fainter than bright field stars", 2.5 * math.log10(float(np.median(stars)) / level),
                                       "mag", 1.0857 * 1.25 * c.flux_noise / math.sqrt(len(d)),
                                       note=f"Relative to the median of the {len(stars)} brightest unsaturated stars, uncalibrated."))  # fmt: skip
        return out

    @staticmethod
    def _evidence(c: Checks, m: Motion, sky: SkyMap, chance: float, n: int, scale: int) -> list[Evidence]:
        out = [
            Evidence("Every position was measured in the original frame named in the sightings.", Provenance.OBSERVED),
            Evidence(f"{chance:.1e} chance tracks with {n} or more detections are expected in this session."),
            Evidence(f"The scatter about a straight path has a chance of {c.chance_fit:.2g} if the position errors are right."),
            Evidence(f"It moved {c.path_px * scale:.1f} raw px on the sky and {c.sensor_path_px * scale:.1f} raw px across the sensor."),
        ]
        if c.expected:
            out.append(Evidence(f"It was detected in {c.found_expected} of {c.expected} frames in which it should be visible."))
        if sky.arcsec_per_px:
            out.append(Evidence(f"The speed is {rate_reading(m.speed * sky.arcsec_per_px)}.", Provenance.INTERPRETATION))
        return out


def _clear(shelf: Path) -> None:
    """Remove the maps, also those of a run that was cut off. A file still in use stays until the next time."""
    for f in shelf.glob("maps-*.tmp"):
        with suppress(OSError):
            f.unlink()


def hash_text(*parts: str) -> int:
    """A number that is the same in every run (Python's own hash() is not)."""
    return zlib.crc32("|".join(parts).encode())
