"""Sunspots in the user's own picture: the edge of the Sun, the dark spots on it, and which known groups they are.

The position and size of a spot are measured in the picture. Its name comes from the daily lists of sunspot groups
(``archive``), after turning and if needed mirroring the picture until the spots agree: a photo does not say where north is.
Sizes are millionths of the Sun's visible half, corrected for the slanted view, as in the lists.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from . import sun

RADIUS = 480  # pixels: every Sun is brought to this size, so that the limits below mean the same for all
RAYS = 360
SEEN_EDGE = 0.8  # share of the edge that must be in the picture
DARK = 0.05  # a spot is at least this much darker than its surroundings
NOISE = 6.0  # and this many times the grain of the picture
LEAST = 7  # pixels at RADIUS: about 5 millionths in the middle of the disc
EDGE = 0.985  # beyond this share of the radius nothing is trusted
TOGETHER = 7.0  # degrees on the Sun: spots closer than this are one group
NEAR = 0.035  # typical distance between a group in a list and in a picture, in radii
STEP = 2.0  # degrees between the directions tried first
NAMED_FIT = 0.35  # how well list and picture must agree before names are given
SURE_FIT = 0.6  # and before a day is offered as the date
CLEAR = 0.12  # by how much the best answer must beat the next one
NEEDED = 3  # groups in a picture before its date can be looked for


class NoSun(ValueError):
    """There is no whole Sun in the picture. The message is for the user."""


@dataclass(frozen=True, slots=True)
class Disc:
    x: float  # pixels of the picture, from the middle of its first pixel
    y: float
    radius: float


@dataclass(frozen=True, slots=True)
class Spot:
    """A group of spots in the picture. ``x`` to the right and ``y`` upwards from the middle, in radii."""

    x: float
    y: float
    area: float  # millionths of the visible half
    parts: int  # separate dark spots seen in it

    @property
    def edge(self) -> float:
        return math.hypot(self.x, self.y)


@dataclass(frozen=True, slots=True)
class Known:
    """A group in a daily list."""

    name: str
    jd: float
    lat: float
    west: float  # degrees west of the middle of the disc at ``jd``
    area: float
    kind: str = ""


@dataclass(frozen=True, slots=True)
class Fit:
    turn: float  # degrees anticlockwise from "up" in the picture to the Sun's north
    mirrored: bool
    score: float  # 0 to 1
    pairs: tuple[tuple[int, int], ...]  # (spot in the picture, group in the list)
    unique: bool = True  # False when another direction fits about as well
    sure: bool = True  # whether the names hold: no direction that fits about as well gives others


# ---- in the picture ------------------------------------------------------------------------------------------
def grey(picture: np.ndarray) -> np.ndarray:
    a = np.asarray(picture)
    if a.ndim == 3:
        few = a[::8, ::8, :3]
        a = a[..., int(np.argmax([np.nanpercentile(few[..., k], 99) for k in range(few.shape[2])]))]  # solar filters leave one strong colour
    return np.nan_to_num(a.astype(np.float32))


def _circle(x: np.ndarray, y: np.ndarray, reach: float) -> tuple[float, float, float, np.ndarray] | None:
    """The circle most points lie on, even when many do not: cloud can hide a part of the edge."""
    luck, best = np.random.default_rng(1), None
    for _ in range(300):
        i = luck.choice(len(x), 3, replace=False)
        m = np.column_stack([2 * x[i], 2 * y[i], np.ones(3)])
        if abs(np.linalg.det(m)) < reach**2 * 0.05:
            continue
        a, b, c = np.linalg.solve(m, x[i] ** 2 + y[i] ** 2)
        r2 = c + a * a + b * b
        if not 0 < r2 < (4 * reach) ** 2:
            continue
        on = np.abs(np.hypot(x - a, y - b) - math.sqrt(r2)) < max(0.01 * math.sqrt(r2), 0.8)
        if best is None or on.sum() > best.sum():
            best = on
    if best is None or best.sum() < 8:
        return None
    m = np.column_stack([2 * x[best], 2 * y[best], np.ones(best.sum())])
    a, b, c = np.linalg.lstsq(m, x[best] ** 2 + y[best] ** 2, rcond=None)[0]
    return float(a), float(b), math.sqrt(max(c + a * a + b * b, 1e-9)), best


def disc(picture: np.ndarray) -> Disc:
    """The edge of the Sun. Raises NoSun when it is not a whole round disc.

    A first circle comes from the outline of the bright part at several limits; the edge itself is where the light falls
    most steeply, measured in ratios, so that it is found behind thin cloud as well.
    """
    from scipy import ndimage  # slow to load, so not when the application starts

    a = grey(picture)
    step = max(1, max(a.shape) // 1000)
    small = ndimage.uniform_filter(a, step)[::step, ::step] if step > 1 else a
    small = ndimage.gaussian_filter(small, 1.0)
    low, high = float(np.percentile(small, 1)), float(np.percentile(small, 99.8))
    if high <= low:
        raise NoSun("There is nothing bright in this picture.")
    light = np.log(np.maximum(small - low, 0) + 0.03 * (high - low))
    angles = np.radians(np.arange(RAYS))
    best: tuple[int, float, float, float] | None = None
    reach = 0.0
    for limit in (0.5, 0.35, 0.2, 0.12, 0.07):
        marks, n = ndimage.label(small > low + limit * (high - low))
        if not n:
            continue
        sizes = np.bincount(marks.ravel())
        sizes[0] = 0
        blob = ndimage.binary_fill_holes(marks == sizes.argmax())
        rows, cols = np.nonzero(blob)
        reach = max(reach, math.sqrt(len(rows) / math.pi))
        rim = blob & ~ndimage.binary_erosion(blob, border_value=1)
        ry, rx = np.nonzero(rim)
        if len(rx) < 60:
            continue
        take = np.linspace(0, len(rx) - 1, min(len(rx), 1500)).astype(int)
        c = _circle(rx[take].astype(float), ry[take].astype(float), math.sqrt(len(rows) / math.pi))
        if c is None or c[2] < 25:
            continue
        x0, y0, r = c[:3]
        found = _edge(light, x0, y0, r, angles)
        if found is not None and (best is None or found[0] > best[0]):
            best = found
    if reach < 25:
        raise NoSun("The bright disc in this picture is too small to show sunspots.")
    if best is None or best[0] < SEEN_EDGE * RAYS:
        raise NoSun("No whole, round Sun was found in this picture. All of its edge has to be in it.")
    _, x0, y0, r = best
    return Disc((x0 + 0.5) * step - 0.5, (y0 + 0.5) * step - 0.5, r * step)


def _edge(light: np.ndarray, x0: float, y0: float, r: float, angles: np.ndarray) -> tuple[int, float, float, float] | None:
    """(directions in which a steep edge lies on the circle, the circle)"""
    from scipy import ndimage  # slow to load, so not when the application starts

    good = 0
    for width in (0.12, 0.05, 0.03):
        far = np.arange(r * (1 - width), r * (1 + width), 0.25)
        ys, xs = y0 + np.outer(np.sin(angles), far), x0 + np.outer(np.cos(angles), far)
        v = ndimage.map_coordinates(light, [ys, xs], order=1, cval=np.nan)
        fall = v[:, :-4] - v[:, 4:]
        whole = np.isfinite(v).all(axis=1)
        k = np.where(np.isfinite(fall), fall, -np.inf).argmax(axis=1)
        steep = whole & (np.take_along_axis(np.nan_to_num(fall), k[:, None], 1)[:, 0] > 0.03)
        if steep.sum() < 60:
            return None
        px, py = xs[np.arange(len(angles)), k + 2], ys[np.arange(len(angles)), k + 2]
        c = _circle(px[steep], py[steep], r)
        if c is None:
            return None
        x0, y0, r = c[:3]
        good = int(c[3].sum())
    return good, x0, y0, r


def flat(picture: np.ndarray, d: Disc) -> tuple[np.ndarray, np.ndarray]:
    """The disc at RADIUS with its darker edge and thin cloud taken out, about 1 everywhere, and the distance from the middle in radii."""
    from scipy import ndimage  # slow to load, so not when the application starts

    a = grey(picture)
    scale = d.radius / RADIUS
    if scale > 1:
        a = ndimage.gaussian_filter(a, 0.4 * scale)
    side = np.arange(-RADIUS - 2, RADIUS + 3)
    x, y = np.meshgrid(side, side)
    r = np.hypot(x, y) / RADIUS
    cut = ndimage.map_coordinates(a, [d.y + y * scale, d.x + x * scale], order=1, mode="nearest")
    ring = np.minimum((r * 60).astype(int), 60)
    profile = np.array([np.median(cut[ring == k]) for k in range(60)])
    even = cut / np.maximum(np.interp(r, (np.arange(60) + 0.5) / 60, profile), 1e-9)
    even[r > EDGE] = 1.0
    coarse = ndimage.zoom(ndimage.median_filter(even[::6, ::6], 15), 6, order=1)[: even.shape[0], : even.shape[1]]
    around = np.ones_like(even)
    around[: coarse.shape[0], : coarse.shape[1]] = coarse
    return np.where(r <= EDGE, even / np.maximum(around, 0.05), 1.0), r


def find(picture: np.ndarray, d: Disc) -> list[Spot]:
    """Groups of dark spots, largest first."""
    from scipy import ndimage  # slow to load, so not when the application starts

    even, r = flat(picture, d)
    even = ndimage.gaussian_filter(even, 0.8)
    on = r <= EDGE
    grain = 1.4826 * float(np.median(np.abs(even[on] - np.median(even[on]))))
    limit = 1 - np.maximum(DARK, NOISE * grain) * np.where(r > 0.93, 1.6, 1.0)  # the edge itself leaves dark rims
    marks, n = ndimage.label((even < limit) & on, np.ones((3, 3)))
    if not n:
        return []
    c = RADIUS + 2
    rows, cols = np.nonzero(marks)
    which = marks[rows, cols]
    x, y = (cols - c) / RADIUS, -(rows - c) / RADIUS
    size = 1e6 / (2 * math.pi * RADIUS**2) / np.sqrt(np.maximum(1 - x**2 - y**2, 0.02))
    pixels = np.bincount(which, minlength=n + 1)
    area = np.bincount(which, size, n + 1)
    parts = []
    for k in np.flatnonzero(pixels >= LEAST):
        if k:
            mine = which == k
            parts.append((float(np.average(x[mine], weights=size[mine])), float(np.average(y[mine], weights=size[mine])), float(area[k])))
    parts.sort(key=lambda p: -p[2])
    groups: list[list[tuple[float, float, float]]] = []
    for p in parts:
        home = next((g for g in groups if any(_apart(p, q) < TOGETHER for q in g)), None)
        if home is None:
            groups.append([p])
        else:
            home.append(p)
    out = []
    for g in groups:
        whole = sum(p[2] for p in g)
        out.append(Spot(sum(p[0] * p[2] for p in g) / whole, sum(p[1] * p[2] for p in g) / whole, whole, len(g)))
    return sorted(out, key=lambda s: -s.area)


def _apart(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    za, zb = (math.sqrt(max(1 - p[0] ** 2 - p[1] ** 2, 0.0)) for p in (a, b))
    return math.degrees(math.acos(min(1.0, max(-1.0, a[0] * b[0] + a[1] * b[1] + za * zb))))


# ---- against the lists ---------------------------------------------------------------------------------------
def places(known: Sequence[Known], jd: float) -> np.ndarray:
    """[n,3] west, north and towards us in radii, with the Sun's north up, at the moment of the picture."""
    tilt = math.radians(sun.stand(jd).tilt)
    lat = np.radians([k.lat for k in known])
    west = np.radians([k.west + (jd - k.jd) * (13.2 - 2.84 * math.sin(math.radians(k.lat)) ** 2) for k in known])
    x, up, near = np.cos(lat) * np.sin(west), np.sin(lat), np.cos(lat) * np.cos(west)
    return np.column_stack([x, up * math.cos(tilt) - near * math.sin(tilt), up * math.sin(tilt) + near * math.cos(tilt)])


def _agreement(mine: np.ndarray, weight: np.ndarray, theirs: np.ndarray, heavy: np.ndarray, turns: np.ndarray) -> np.ndarray:
    """[turns] 0 to 1: how much of both, by size, has a partner at the right place. ``mine`` [n,2] with x to the west."""
    c, s = np.cos(turns)[:, None], np.sin(turns)[:, None]
    x, y = mine[:, 0] * c + mine[:, 1] * s, -mine[:, 0] * s + mine[:, 1] * c
    d2 = (x[:, :, None] - theirs[None, None, :, 0]) ** 2 + (y[:, :, None] - theirs[None, None, :, 1]) ** 2
    close = np.exp(-d2 / (2 * NEAR**2))
    return (close.max(axis=2) @ weight + close.max(axis=1) @ heavy) / (weight.sum() + heavy.sum())


def _weights(areas: Iterable[float]) -> np.ndarray:
    return np.sqrt(np.clip(np.fromiter(areas, float), 5.0, 1000.0))


def fit(spots: Sequence[Spot], known: Sequence[Known], jd: float) -> Fit | None:
    """The direction of north that makes the picture agree best with the list. None when one of them is empty."""
    if not spots or not known:
        return None
    at = places(known, jd)
    front = np.flatnonzero(at[:, 2] > 0.1)
    if not front.size:
        return None
    theirs, heavy, weight = at[front, :2], _weights(known[i].area for i in front), _weights(s.area for s in spots)
    turns = np.radians(np.arange(0, 360, STEP))
    tried = []
    for mirrored in (False, True):
        # west is to the right when north is up: in a picture that is not mirrored, east is on the left
        mine = np.array([[-s.x if mirrored else s.x, s.y] for s in spots])
        scores = _agreement(mine, weight, theirs, heavy, turns)
        k = int(scores.argmax())
        fine = turns[k] + np.radians(np.arange(-STEP, STEP + 0.01, 0.25))
        close = _agreement(mine, weight, theirs, heavy, fine)
        tried.append((float(close.max()), float(fine[close.argmax()]), mirrored, mine, scores, turns[k]))
    tried.sort(key=lambda t: -t[0])
    score, turn, mirrored, mine, scores, coarse = tried[0]
    away = np.abs((turns - coarse + math.pi) % (2 * math.pi) - math.pi) > math.radians(12)
    other = float(turns[away][scores[away].argmax()])
    rivals = [(float(scores[away].max()), other, mine), (tried[1][0], tried[1][1], tried[1][3])]
    pairs = _pairs(mine, theirs, turn, front)
    near = [q for q in rivals if score - q[0] < CLEAR]
    same = all(_pairs(q[2], theirs, q[1], front) == pairs for q in near)
    angle = math.degrees(turn) % 360
    return Fit(-angle % 360 if mirrored else angle, mirrored, score, pairs, not near, bool(pairs) and score >= NAMED_FIT and same)


def _pairs(mine: np.ndarray, theirs: np.ndarray, turn: float, front: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Partners in the picture and in the list, nearest first, each used once."""
    c, s = math.cos(turn), math.sin(turn)
    x, y = mine[:, 0] * c + mine[:, 1] * s, -mine[:, 0] * s + mine[:, 1] * c
    spare = np.hypot(x[:, None] - theirs[None, :, 0], y[:, None] - theirs[None, :, 1])
    pairs = []
    while spare.size and spare.min() < 3 * NEAR:
        i, j = np.unravel_index(int(spare.argmin()), spare.shape)
        pairs.append((int(i), int(front[j])))
        spare[i, :], spare[:, j] = np.inf, np.inf
    return tuple(sorted(pairs))


Lists = dict[float, list[Known]]  # {when a list holds, in Julian days: its groups}


def identify(spots: Sequence[Spot], lists: Lists, day: float) -> tuple[Fit, list[Known], float] | None:
    """(how the picture lies, the groups of the list, the moment that fits best) for a picture of the day that begins at ``day``.

    The hour is not known, and the Sun turns by half a degree in each: every second hour is tried with the list nearest to it.
    """
    best = None
    for h in range(0, 25, 2):
        jd = day + h / 24
        near = min(lists, key=lambda k: abs(k - jd), default=None)
        if near is None or abs(near - jd) > 1.1:
            continue
        f = fit(spots, lists[near], jd)
        if f is not None and (best is None or f.score > best[0].score):
            best = (f, lists[near], jd)
    return best


@dataclass(frozen=True, slots=True)
class Day:
    jd: float
    score: float


def dates(spots: Sequence[Spot], days: Sequence[tuple[float, Sequence[Known]]], tell: Callable[[float], None] = lambda f: None, many: int = 6) -> list[Day]:
    """The days whose lists agree best with the picture, best first, each at least three days from the others."""
    found: list[Day] = []
    heavy = _weights(s.area for s in spots)
    for i, (jd, known) in enumerate(days):
        if i % 200 == 0:
            tell(i / max(1, len(days)))
        theirs = _weights(k.area for k in known)
        # even if all of the smaller side had partners, could it be good? This skips most days
        if not len(known) or 2 * min(heavy.sum(), theirs.sum()) / (heavy.sum() + theirs.sum()) < 0.35:
            continue
        f = fit(spots, known, jd)
        if f is not None:
            found.append(Day(jd, f.score))
    found.sort(key=lambda d: -d.score)
    out: list[Day] = []
    for d in found:
        if all(abs(d.jd - o.jd) >= 3 for o in out):
            out.append(d)
        if len(out) == many:
            break
    return out


def sure(best: Sequence[Day], spots: Sequence[Spot]) -> bool:
    """Whether the first day stands out enough to be offered as the date."""
    return len(spots) >= NEEDED and bool(best) and best[0].score >= SURE_FIT and (len(best) < 2 or best[0].score - best[1].score >= CLEAR)
