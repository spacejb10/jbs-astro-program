"""What goes where on the timeline. No Qt here: placing exposures and shortening idle time is plain arithmetic."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.models import Candidate, Category, Exposure, Session, Status
from ..reporting.content import INTEREST, by_interest
from ..reporting.text import NOT_RECORDED
from . import format as fmt
from .names import display_title, kind_name
from .time_ticks import clock, marks, nice_seconds

BREAK_S = 1800.0  # shorter pauses are always drawn at their true length
BREAK_SHARE = 0.15  # ... as are pauses below this share of the longest stretch without a real pause
BREAK_WIDTH = 0.05  # drawn width of a shortened pause, as a share of the time in use ...
BREAKS_WIDTH = 0.25  # ... but no more than this for all of them, however many nights there are
JD_UNIX = 2440587.5
LASTING = 0.5  # what is seen in more than this share of the exposures is one long line, not a row of marks
LASTING_LEAST = 5
KINDS = {"dark": "Dark", "flat": "Flat", "bias": "Bias"}
# Events in the sky and on the sensor first. What only describes the camera or the pictures comes last.
ROWS = [k for k in INTEREST if k not in (Category.IMAGE_QUALITY, Category.SENSOR_DEFECT)] + [Category.IMAGE_QUALITY, Category.SENSOR_DEFECT]


@dataclass(frozen=True, slots=True)
class Break:
    start: float  # Julian dates of the pause
    end: float


class TimeMap:
    """Julian date to drawn hours. Time in use is to scale; long pauses take a small fixed width instead."""

    def __init__(self, spans: Iterable[tuple[float, float]]):
        merged: list[list[float]] = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        self.breaks: list[Break] = []
        self.segments: list[tuple[float, float]] = []
        if not merged:
            self._jd = self._x = np.zeros(1)
            return
        pauses = [(p[1], q[0]) for p, q in zip(merged, merged[1:], strict=False)]
        limit = self._limit(merged)
        start = merged[0][0]
        for a, b in pauses:
            if (b - a) > limit:
                self.breaks.append(Break(a, b))
                self.segments.append((start, a))
                start = b
        self.segments.append((start, merged[-1][1]))
        used = sum(b - a for a, b in self.segments) or 1 / 24
        width = used * min(BREAK_WIDTH, BREAKS_WIDTH / max(1, len(self.breaks)))
        jd, x = [self.segments[0][0]], [0.0]
        for i, (a, b) in enumerate(self.segments):
            if i:
                jd.append(a)
                x.append(x[-1] + width * 24)
            jd.append(b)
            x.append(x[-1] + (b - a) * 24)
        self._jd, self._x = np.array(jd), np.array(x)

    @staticmethod
    def _limit(merged: Sequence[Sequence[float]]) -> float:
        """The pause length from which shortening starts. It must not grow with the number of nights."""
        floor = BREAK_S / 86400
        longest, start, end = 0.0, merged[0][0], merged[0][0]
        for a, b in merged:
            if a - end > floor:
                start = a
            end = b
            longest = max(longest, end - start)
        return max(floor, BREAK_SHARE * longest)

    @property
    def width(self) -> float:
        return float(self._x[-1])

    def x(self, jd: Any) -> Any:
        return np.interp(jd, self._jd, self._x)

    def jd(self, x: float) -> float:
        return float(np.interp(x, self._x, self._jd))

    def in_break(self, x: float) -> Break | None:
        return next((b for b in self.breaks if self.x(b.start) < x < self.x(b.end)), None)

    def ticks(self, x0: float, x1: float, room: int) -> list[tuple[float, str]]:
        """Marks at round UTC times inside the stretches in use. The first one of each stretch and day has the date."""
        if not self.segments:
            return []
        shown = max(1e-9, x1 - x0)
        step = nice_seconds(shown * 3600, room)
        out: list[tuple[float, str]] = []
        for a, b in self.segments:
            lo, hi = max(a, self.jd(x0)), min(b, self.jd(x1))
            day = ""
            for t in marks(lo, hi, step) if hi >= lo else ():
                at, today = float(self.x(t)), clock(t, 86400, False)
                if out and at - out[-1][0] < 0.6 * shown / max(1, room):
                    continue  # a stretch begins right after a shortened pause: the labels would collide
                out.append((at, clock(t, step, today != day)))
                day = today
        return out


@dataclass(slots=True)
class Bar:
    exposure: Exposure
    start: float
    duration_d: float | None  # None: the exposure time is not recorded
    lane: int = 0

    @property
    def end(self) -> float:
        return self.start + (self.duration_d or 0.0)


@dataclass(slots=True)
class Marker:
    """All candidates of one category seen in one exposure."""

    category: str
    exposure_id: int
    jd: float
    candidates: list[Candidate]
    lane: int = 0


@dataclass(slots=True)
class Lasting:
    """One finding that is there most of the time, such as a variable star."""

    candidate: Candidate
    start: float
    end: float
    n: int  # exposures it was seen in
    lane: int = 0
    slot: int = 0  # several in one row are drawn below each other
    of: int = 1


@dataclass(slots=True)
class Strip:
    key: str
    title: str
    tip: str
    values: dict[int, float]  # exposure id -> value


@dataclass(slots=True)
class Timeline:
    lanes: list[str] = field(default_factory=list)
    bars: list[Bar] = field(default_factory=list)  # in time order
    markers: list[Marker] = field(default_factory=list)
    lasting: list[Lasting] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)  # category of each row of findings, which follow the exposure rows
    sessions: list[tuple[str, float, float]] = field(default_factory=list)
    changes: list[float] = field(default_factory=list)  # start of each light frame with another filter than the last
    strips: list[Strip] = field(default_factory=list)
    unplaced: list[tuple[Exposure, str]] = field(default_factory=list)
    n_unplaced_sightings: int = 0
    time: TimeMap = field(default_factory=lambda: TimeMap([]))


def iso_to_jd(iso: str | None) -> float | None:
    """Times without a zone are UTC, as everywhere in the index."""
    from datetime import UTC

    t = fmt.parse_time(iso)
    if t is None:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).timestamp() / 86400 + JD_UNIX


def place(e: Exposure) -> tuple[float, float | None] | str:
    """(start, duration in days or None), or the reason why it cannot be placed."""
    if e.is_stack:
        return "Stacked image: it does not belong to one moment"
    length = e.exposure_s / 86400 if e.exposure_s is not None and e.exposure_s >= 0 else None
    if e.jd_utc_mid is not None and length is not None:
        return e.jd_utc_mid - length / 2, length  # the reader has already decided what the header time means
    start = iso_to_jd(e.date_obs)
    if start is None:
        start = e.jd_utc_mid
    return (start, length) if start is not None else "No usable time in the header"


def lane_name(e: Exposure) -> str:
    return KINDS.get(e.image_type) or e.filter or "Filter not recorded"


def strips_from(bars: Sequence[Bar], frames: Sequence[dict[str, Any]]) -> list[Strip]:
    """Only quantities that were recorded or measured for at least one exposure."""

    def column(key: str) -> dict[int, float]:
        return {int(r["exposure_id"]): float(r[key]) for r in frames if r.get("exposure_id") is not None and not fmt.missing(r.get(key))}

    temperature = {b.exposure.id: b.exposure.ccd_temp for b in bars if b.exposure.id is not None and b.exposure.ccd_temp is not None}
    found = [
        Strip("fwhm", "Star size, px", "Median width of the stars (FWHM) in raw pixels, calculated", column("fwhm_px")),
        Strip("sky", "Sky, ADU", "Median brightness of the sky in the camera's own units, calculated", column("sky_adu")),
        Strip("temperature", "Sensor, °C", "Sensor temperature, observed (header)", temperature),
    ]
    placed = {b.exposure.id for b in bars}
    return [s for s in found if placed & s.values.keys()]


def build(
    exposures: Sequence[Exposure],
    sessions: Sequence[Session] = (),
    candidates: Sequence[Candidate] = (),
    frames: Sequence[dict[str, Any]] = (),
    dismissed: bool = False,
    hidden: Iterable[str] = (),
) -> Timeline:
    """``hidden``: categories the user does not want to see."""
    out = Timeline()
    for e in exposures:
        spot = place(e)
        if isinstance(spot, str):
            out.unplaced.append((e, spot))
        else:
            out.bars.append(Bar(e, *spot))
    out.bars.sort(key=lambda b: b.start)
    if not out.bars:
        return out
    out.time = TimeMap((b.start, b.end) for b in out.bars)

    lights = sorted({lane_name(b.exposure) for b in out.bars if b.exposure.image_type not in KINDS})
    calibration = [n for k, n in KINDS.items() if any(b.exposure.image_type == k for b in out.bars)]
    out.lanes = [*lights, *calibration]
    last: str | None = None
    for b in out.bars:
        name = lane_name(b.exposure)
        # A filter may be named like a calibration type; then both share the lane, which is harmless.
        b.lane = out.lanes.index(name)
        if b.exposure.image_type not in KINDS:
            if last is not None and name != last:
                out.changes.append(b.start)
            last = name

    for s in sessions:
        own = [b for b in out.bars if b.exposure.session_id == s.id]
        if own:
            out.sessions.append((s.name, min(b.start for b in own), max(b.end for b in own)))
    out.sessions.sort(key=lambda s: s[1])

    at = {b.exposure.id: b.start + (b.duration_d or 0.0) / 2 for b in out.bars}
    found: dict[tuple[str, int], list[Candidate]] = {}
    lasting: list[Lasting] = []
    n_light = sum(b.exposure.image_type not in KINDS for b in out.bars)
    for c in by_interest(candidates):
        if (c.status == Status.DISMISSED and not dismissed) or c.category in hidden:
            continue
        seen = {s.exposure_id for s in c.sightings}
        if len(seen) >= LASTING_LEAST and len(seen) > LASTING * n_light and (times := [at[i] for i in seen if i in at]):
            lasting.append(Lasting(c, min(times), max(times), len(seen)))
            out.n_unplaced_sightings += len(seen) - len(times)
            continue
        for i in seen:
            if i in at:
                found.setdefault((c.category, i), []).append(c)
            else:
                out.n_unplaced_sightings += 1
    present = {c for c, _ in found} | {x.candidate.category for x in lasting}
    order = [*(str(k) for k in ROWS if k in present), *sorted(present - set(ROWS))]
    first = len(out.lanes)
    out.kinds = order
    out.lanes += [kind_name(k, short=True) for k in order]
    for k in order:
        own = [x for x in lasting if x.candidate.category == k]
        for slot, x in enumerate(own):
            x.lane, x.slot, x.of = first + order.index(k), slot, len(own)
    out.lasting = lasting
    out.markers = sorted(
        (Marker(k, i, at[i], items, first + order.index(k)) for (k, i), items in found.items() if k in order),
        key=lambda m: m.jd,
    )
    out.strips = strips_from(out.bars, frames)
    return out


def clock_text(jd: float) -> str:
    from ..reporting.text import jd_to_iso

    return fmt.date_time(jd_to_iso(jd)) if jd_to_iso(jd) else NOT_RECORDED


def describe(item: Bar | Marker | Lasting, name: str = "") -> str:
    """What the pointer says. ``name`` is the exposure of a marker."""
    if isinstance(item, Bar):
        e = item.exposure
        length = "exposure time not recorded" if item.duration_d is None else f"{fmt.number(e.exposure_s)} s"
        lines = [e.name, f"Starts {clock_text(item.start)} UTC, {length}"]
        if e.excluded:
            lines.append(f"Excluded: {e.exclude_reason or 'no reason stored'}")
        return "\n".join(lines)
    if isinstance(item, Lasting):
        c = item.candidate
        return f"{c.uid}  {display_title(c)}\n{kind_name(c.category)}, unverified. Seen in {fmt.count(item.n, 'exposure')}."
    shown = [f"{c.uid}  {display_title(c)}" for c in item.candidates[:5]]
    if len(item.candidates) > 5:
        shown.append(f"and {len(item.candidates) - 5:,} more")
    return "\n".join([f"{kind_name(item.category)}, unverified", *shown, f"In {name}"])
