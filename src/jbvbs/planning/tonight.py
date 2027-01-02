"""What to shoot tonight: deep-sky objects, planets, and known stars that change while it is dark, best first.

Everything is calculated on this computer from the time, the place and stored lists. The weather is not known here; the clouds are
added by the page from ``forecast``, when the user wants them.
The points are a rule of thumb for sorting, not a measurement; the reasons are given in words beside them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

import numpy as np

from ..catalogues import events as ev
from ..core.models import Exposure
from ..lunar import dark, moon
from ..planetary import tonight as planets
from ..planetary import views

Site = tuple[float, float]
DEEP, PLANET, CHANGE = "deep", "planet", "change"
BEST, GOOD, FAIR = "Best", "Good", "Fair"
FOR_BEST, FOR_GOOD = 88.0, 65.0  # points
LOW = 30.0  # degrees: below, the air dims and blurs too much for long exposures
LEAST_HOURS = 1.0
TWILIGHT = -12.0  # used in summer nights that never get darker
MOST = {DEEP: 40, PLANET: 8, CHANGE: 20}
FAINTEST_CHANGE = 13.0
AROUND_ECLIPSE = 1.5 / 24  # days before and after the faintest moment: a whole eclipse can outlast the night
# Where the catalogue has a name that few people use, or none
NAMES = {"M 11": "Wild Duck Cluster", "M 17": "Omega Nebula", "M 42": "Orion Nebula", "M 44": "Beehive Cluster", "M 74": "Phantom Galaxy", "M 76": "Little Dumbbell Nebula", "M 101": "Pinwheel Galaxy", "NGC 869": "Double Cluster"}
# What somebody new should begin with: bright, easy to find, and known from pictures. Then others that are well worth it.
FIRST = frozenset("M 8,M 13,M 22,M 27,M 31,M 42,M 44,M 45,M 51,M 57,M 81,NGC 104,NGC 869,NGC 3372,NGC 5139".split(","))
SHOWPIECES = frozenset(
    "M 1,M 3,M 5,M 11,M 16,M 17,M 20,M 33,M 35,M 63,M 64,M 82,M 92,M 101,M 104,NGC 253,NGC 891,NGC 2024,NGC 2237,NGC 2264,NGC 4565,NGC 5128,"
    "NGC 6888,NGC 6960,NGC 6992,NGC 7000,NGC 7293,NGC 7635,IC 434,IC 1396,IC 1805,IC 1848,IC 5070,Barnard 33".split(",")
)
BOTHERED = {"Open cluster": 0.35, "Globular cluster": 0.5, "Planetary nebula": 0.6}  # by moonlight; 1 for all faint, wide things


@dataclass(frozen=True, slots=True)
class Target:
    name: str
    other: str  # a second catalogue name
    common: str
    kind: str
    ra: float
    dec: float
    size: float | None  # arcmin, the long way
    width: float | None
    mag: float | None
    fame: int  # 3 Messier, 2 has a common name, 1 Caldwell
    angle: float | None = None  # of the long way, degrees from north towards east

    @property
    def title(self) -> str:
        return f"{self.name}, {self.common}" if self.common else self.name


@cache
def targets() -> tuple[Target, ...]:
    rows = json.loads((Path(__file__).with_name("data") / "targets.json").read_text("utf8"))
    return tuple(replace(t, common=NAMES.get(t.name, t.common)) for t in (Target(*r) for r in rows))


@dataclass(frozen=True, slots=True)
class Field:
    """What the user's telescope and camera cover, arcmin."""

    long: float
    short: float


def field_of(exposures: Sequence[Exposure]) -> Field | None:
    """From the newest exposure that names its optics."""
    known = [e for e in exposures if e.focal_length_mm and e.pixel_size_um and e.width and e.height and not e.is_stack]
    if not known:
        return None
    e = max(known, key=lambda e: e.jd_utc_mid or 0.0)
    per_px = e.pixel_size_um * 1e-3 / e.focal_length_mm  # type: ignore[operator]
    a, b = (math.degrees(2 * math.atan(n * per_px / 2)) * 60 for n in (e.width, e.height))
    return Field(max(a, b), min(a, b))


@dataclass(slots=True)
class Pick:
    group: str
    title: str
    kind: str
    begin: float  # JD, UTC: when it is well placed, or when the event begins
    end: float
    best: float
    altitude: float  # at the best moment
    points: float  # 0 to 100
    reasons: list[str] = field(default_factory=list)
    mag: float | None = None
    size: float | None = None
    ra: float | None = None
    dec: float | None = None
    moon_away: float | None = None  # degrees, None while the Moon is down

    @property
    def verdict(self) -> str:
        return BEST if self.points >= FOR_BEST else GOOD if self.points >= FOR_GOOD else FAIR


@dataclass(slots=True)
class Plan:
    start: float | None  # of the dark hours; None when it does not get dark
    end: float | None
    twilight: bool  # never fully dark tonight, so these are the hours of deep twilight
    moon_lit: float  # share of its disc
    moon_free: float  # dark hours without the Moon
    picks: list[Pick]
    field: Field | None
    had_events: bool  # whether the lists of changing stars were there

    @property
    def hours(self) -> float:
        return 0.0 if self.start is None or self.end is None else (self.end - self.start) * 24


def separation(ra: float, dec: float, towards: np.ndarray) -> np.ndarray:
    """Degrees between a place in the sky and each direction."""
    a, d = math.radians(ra), math.radians(dec)
    v = np.array([math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)])
    return np.degrees(np.arccos(np.clip(views.unit(towards) @ v, -1, 1)))


def moonlight(lit: float, up: np.ndarray, away: np.ndarray) -> np.ndarray:
    """0 without moonlight, 1 beside a full Moon. The glow falls off with the distance and grows steeply towards full."""
    near = np.clip((120.0 - away) / 90.0, 0.25, 1.0)
    return np.where(up, lit**1.5 * near, 0.0)


def fits(size: float | None, frame: Field | None) -> tuple[float, str]:
    """(share of the points for framing, what to say about it)."""
    if size is None or frame is None:
        return 0.6, ""
    share = size / frame.short
    if share > 1.5:
        return 0.3, f"Larger than your field ({share:.1f} times). Good for a detail or a mosaic."
    if share >= 0.12:
        return 1.0, "Fits your field well."
    if share >= 0.04:
        return 0.6, "Rather small in your field."
    return 0.1, "Tiny in your field."


def _longest(on: np.ndarray) -> tuple[int, int] | None:
    """First and last index of the longest run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    if edges.size == 0:
        return None
    runs = edges.reshape(-1, 2)
    a, b = runs[int(np.argmax(runs[:, 1] - runs[:, 0]))]
    return int(a), int(b - 1)


def judge(
    pool: Sequence[Target], t: np.ndarray, site: Site, frame: Field | None, moon_up: np.ndarray, moon_at: np.ndarray, lit: float,
    low: float = LOW, least: float = LEAST_HOURS, through: float = 1.0,
) -> list[tuple[Target, Pick]]:  # fmt: skip
    """Those above ``low`` for ``least`` hours. ``t`` covers the dark hours in even steps; ``through``: share of the moonlight a filter lets in."""
    out: list[tuple[Target, Pick]] = []
    step = float(t[1] - t[0]) * 24
    for g in pool:
        if 90 - abs(site[0] - g.dec) < low:
            continue
        high = ev.altitude(t, np.radians(g.ra), np.radians(g.dec), *site)
        run = _longest(high >= low)
        if run is None or (run[1] - run[0]) * step < least:
            continue
        here = slice(run[0], run[1] + 1)
        hours = (run[1] - run[0]) * step
        away = separation(g.ra, g.dec, moon_at[here])
        glow = float(moonlight(lit, moon_up[here], away).mean())
        best = run[0] + int(np.argmax(high[here]))
        top = float(high[best])
        framing, words = fits(g.size, frame)
        harm = min(1.0, 1.6 * glow) * BOTHERED.get(g.kind, 1.0) * through
        points = 20 * min(hours, 4) / 4 + 10 * min(max(top - LOW, 0) / 40, 1) + 38 * (1 - harm) + 10 * framing + 4 * g.fame / 3 + (18 if g.name in FIRST else 8 if g.name in SHOWPIECES else 0)
        reasons = [f"Above {low:.0f}° for {hours:.1f} dark hours, {top:.0f}° at best."]
        share_up = float(moon_up[here].mean())
        near = float(away[moon_up[here]].min()) if share_up else None
        if harm > 0.35:
            reasons.append(f"The Moon is {lit * 100:.0f} % lit and {near:.0f}° away, which drowns faint parts.")
        elif near is not None and lit > 0.1 and through < 1:
            reasons.append(f"The Moon is {lit * 100:.0f} % lit and {near:.0f}° away, but your filter keeps most of its light out.")
        elif near is not None and lit > 0.1:
            reasons.append(f"Some moonlight: {lit * 100:.0f} % lit, {near:.0f}° away.")
        else:
            reasons.append("No moonlight to speak of.")
        if words:
            reasons.append(words)
        out.append((g, Pick(DEEP, g.title, g.kind, float(t[run[0]]), float(t[run[1]]), float(t[best]), top, points, reasons, g.mag, g.size,
                            g.ra, g.dec, near)))  # fmt: skip
    return out


def deep_sky(t: np.ndarray, site: Site, frame: Field | None, moon_up: np.ndarray, moon_at: np.ndarray, lit: float) -> list[Pick]:
    """The best ones, without neighbours that share a picture."""
    out = sorted((p for _, p in judge(targets(), t, site, frame, moon_up, moon_at, lit)), key=lambda p: -p.points)
    kept: list[Pick] = []
    for p in out:
        close = any(abs(p.dec - k.dec) < 0.5 and abs((p.ra - k.ra + 180) % 360 - 180) * math.cos(math.radians(p.dec)) < 0.5 for k in kept)  # type: ignore[operator]
        if not close:  # one entry for things that share a picture
            kept.append(p)
        if len(kept) == MOST[DEEP]:
            break
    return kept


def planet_picks(now: float, site: Site) -> list[Pick]:
    out = []
    for p in planets.tonight(now, site)[1]:
        if p.verdict == planets.NO or p.best is None:
            continue
        begin, end = next(((a, b) for a, b in p.up if a <= p.best <= b), (p.best, p.best))
        best, top, reasons = p.best, p.best_altitude, [p.reason]
        points = (85 if p.verdict == planets.YES else 45) + min(top, 60) / 4
        if best < now:  # its best moment is over: what is left of it?
            best, top = now, float(planets.height(p.name, np.array([now]), site)[0])
            if end <= now or top < 10:
                continue
            reasons.append(f"Past its best and sinking, {top:.0f}° high now.")
            points -= 15
        out.append(Pick(PLANET, p.name.capitalize(), "Planet", max(begin, now), end, best, top, points, reasons))
    return out


def moon_pick(now: float, site: Site, night: planets.Night) -> Pick | None:
    """The Moon itself, while the Sun is down and it stands high enough to look at."""
    t = night.jd[night.jd >= now]
    if t.size < 2:
        return None
    high = planets.height_of(views.direction("moon", t), t, site)
    run = _longest((high >= 15) & (night.sun[night.jd >= now] < planets.SUNSET))
    if run is None or (t[run[1]] - t[run[0]]) * 24 < 0.5:
        return None
    at = run[0] + int(np.argmax(high[run[0] : run[1] + 1]))
    lit = float(moon.stand(np.array([t[at]])).lit[0])
    if lit < 0.02:
        return None
    full = lit > 0.95
    words = "Nearly full: bright, with few shadows, so its craters look flat." if full else "Craters stand out best along the line between light and dark."
    return Pick(PLANET, "Moon", "Moon", float(t[run[0]]), float(t[run[1]]), float(t[at]), float(high[at]), 70.0 if full else 92.0, [f"{lit * 100:.0f} % lit. {words}"])


def changes(lists: ev.Lists, begin: float, end: float, site: Site, wanted: Callable[[], bool] = lambda: True) -> list[Pick]:
    """Transits that lie wholly in the dark hours, and eclipses around their faintest moment, with the star high enough."""
    found = ev.predict(lists, begin, max(end - begin, 0.0), site, True, wanted)
    out = []
    for i in np.flatnonzero(np.isfinite(found.jd)):
        e = lists.entries[int(i)]
        if e.kind not in (ev.TRANSIT, ev.ECLIPSE) or e.mag is None or e.mag > FAINTEST_CHANGE or not e.duration or not e.change:
            continue
        transit = e.kind == ev.TRANSIT
        middle, half = float(found.jd[i]), e.duration / 2 if transit else min(e.duration / 2, AROUND_ECLIPSE)
        error = float(found.error[i]) if np.isfinite(found.error[i]) else None
        if middle - half < begin or middle + half > end or (error is not None and error > max(half, 1 / 48)):
            continue
        height = ev.altitude(np.array([middle - half, middle, middle + half]), np.radians(e.ra), np.radians(e.dec), *site)
        if height.min() < LOW:
            continue
        lost = e.change if transit else 1 - 10 ** (-0.4 * e.change)
        if lost < (0.005 if transit else 0.1):
            continue
        ease = min(lost / 0.02, 1) if transit else min(lost / 0.5, 1)
        points = 35 + 25 * ease + 20 * min(max(13 - e.mag, 0) / 4, 1) + 20 * min((float(height.min()) - LOW) / 30, 1)
        what = f"loses {lost * 100:.1f} % of its light" if transit else f"fades by {e.change:.1f} mag"
        long = f"{e.duration * 24:.1f} h"
        reasons = [f"The star {what} for {long}, all of it in the dark." if transit
                   else f"The star {what}. The eclipse lasts about {long}; the times are those around its faintest moment.", f"Never below {height.min():.0f}° meanwhile."]
        if error is None:
            reasons.append("How exact the predicted time is, the catalogue does not say.")
        out.append(Pick(CHANGE, e.name, "Exoplanet transit" if transit else "Eclipsing star", middle - half, middle + half, middle,
                        float(height[1]), points, reasons, e.mag, None, e.ra, e.dec))  # fmt: skip
    out.sort(key=lambda p: -p.points)
    kinds: dict[str, int] = {}
    kept = []
    for p in out:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
        if kinds[p.kind] <= MOST[CHANGE] // 2:
            kept.append(p)
    return kept


def plan(
    now: float, site: Site, frame: Field | None = None, lists: ev.Lists | None = None, wanted: Callable[[], bool] = lambda: True
) -> Plan:
    """The night that is going on at ``now`` (JD, UTC), or the next one. Hours that are over are left out."""
    now = planets.worth_planning(now, site, LEAST_HOURS)
    night = planets.night_of(now, site)
    twilight, begin, end = False, None, None
    for level in (dark.DARK, TWILIGHT):
        run = _longest((night.sun < level) & (night.jd >= now))
        if run is not None and (night.jd[run[1]] - night.jd[run[0]]) * 24 >= LEAST_HOURS:
            twilight, begin, end = level == TWILIGHT, float(night.jd[run[0]]), float(night.jd[run[1]])
            break
    middle = float(night.jd[int(np.argmin(night.sun))])
    lit = float(moon.stand(np.array([middle])).lit[0])
    picks = planet_picks(now, site)
    if (shining := moon_pick(now, site, night)) is not None:
        picks.append(shining)
    free = 0.0
    if begin is not None and end is not None:
        t = np.linspace(begin, end, max(int((end - begin) * 288) + 1, 8))
        moon_at = views.direction("moon", t)
        moon_up = planets.height_of(moon_at, t, site) > dark.MOON_GONE
        free = float((~moon_up).mean()) * (end - begin) * 24
        picks += deep_sky(t, site, frame, moon_up, moon_at, lit)
        if lists is not None and wanted():
            picks += changes(lists, begin, end, site, wanted)
    picks.sort(key=lambda p: -p.points)
    return Plan(begin, end, twilight, lit, free, picks, frame, lists is not None)
