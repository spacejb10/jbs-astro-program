"""Moving objects too faint for any single exposure: all exposures are added up along very many possible motions.

Each exposure first loses the fixed sky (the combined image) and is turned into signal-to-noise per place. For one motion the
exposures are shifted against it and added, so that an object with just that motion gathers in one spot while everything else
averages out. That is done in two steps to save work: neighbouring exposures are added for a few rough motions, and these sums for many fine ones.

Millions of places times thousands of motions are tried, so noise alone reaches high values. The limit follows from the number of
trials. Leftovers of stars reach even higher ones, differently in every session, so the same search is also made for dark spots:
those cannot be real, and a finding must be clearer than the best of them.
"""

from __future__ import annotations

import base64
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.stats import chi2, norm, poisson

from ..core import threads

CLIP = 4.0  # no single exposure counts more than this many sigma, so a flash, a hot pixel or a satellite cannot do it alone
FEWEST = 10  # exposures; with fewer there is little to gain
FALSE_ALARMS = 0.01  # expected per search from pure noise
ABOVE_CONTROL = 0.3  # sigma that a finding must exceed the best result of the control search by
LOOK_AT = 5.0  # sigma from which a sum is kept for a closer look
MOST_WORK = 5e11  # additions: some minutes. Beyond it, only slower motions are searched
MEMORY = 1_200_000_000  # bytes for all maps together, at most
UNEVEN = 0.3  # share by which the brightness may change through haze, height or rotation
WIDE = 0.35  # of the peak: more light than this beside it means a glow, not a point
KEPT = 400  # sums per search that are looked at closely


@dataclass(slots=True)
class Maps:
    """Signal-to-noise of every exposure on one grid, as whole numbers because adding those is quick."""

    z: list[np.ndarray]  # int16, (h, w), weighted
    unit: float  # of the whole numbers, in sigma
    weight: np.ndarray  # per exposure
    t: np.ndarray  # minutes from the middle of the session
    step: int  # analysis pixels per grid pixel
    width: float  # of a star, in grid pixels
    strip: int = 0  # rows added up at a time, 0 for all: with little memory the maps lie in a file and are read piece by piece

    @property
    def total(self) -> float:
        return float(np.sqrt((self.weight**2).sum()))

    def series(self, x: float, y: float, vx: float, vy: float) -> np.ndarray:
        """Unweighted signal-to-noise in each exposure along a path, in grid pixels."""
        out = np.empty(len(self.z))
        for i, (m, t) in enumerate(zip(self.z, self.t, strict=True)):
            px, py = x + vx * t, y + vy * t
            x0, y0 = math.floor(px), math.floor(py)
            piece = np.zeros((2, 2))
            for j in range(2):
                for k in range(2):
                    if 0 <= y0 + j < m.shape[0] and 0 <= x0 + k < m.shape[1]:
                        piece[j, k] = m[y0 + j, x0 + k]
            fx, fy = px - x0, py - y0
            out[i] = (piece[0, 0] * (1 - fx) + piece[0, 1] * fx) * (1 - fy) + (piece[1, 0] * (1 - fx) + piece[1, 1] * fx) * fy
        return out * self.unit / self.weight

    def sum(self, x: float, y: float, vx: float, vy: float) -> float:
        return float((self.series(x, y, vx, vy) * self.weight).sum() / self.total)


@dataclass(slots=True)
class Mover:
    x: float  # analysis pixels of the reference at the middle of the session
    y: float
    vx: float  # analysis pixels per minute
    vy: float
    snr: float  # of the sum
    each: np.ndarray  # signal-to-noise in every exposure

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass(slots=True)
class Outcome:
    movers: list[Mover]
    motions: int
    fastest: float  # px/min really searched
    need: float  # sigma
    control: float  # best sum of the control search
    weak: int = 0  # above what the number of trials allows, but failed the checks or the control
    notes: list[str] = field(default_factory=list)


def grid_step(shape: tuple[int, int], fwhm: float, n: int, free: float) -> int:
    """How many pixels apart the places are that are tried: half a star width, or more where ``free`` bytes of memory would not do."""
    room = max(1e8, min(MEMORY, 0.4 * free))
    step = max(1, round(0.5 * fwhm))
    while shape[0] * shape[1] / step**2 * 2 * n > room:
        step += 1
    return step


def snr_map(image: np.ndarray, mean: np.ndarray, noise: np.ndarray, blocked: np.ndarray, fwhm: float) -> np.ndarray:
    """What is new in an aligned exposure, matched to the shape of a star, in units of its own scatter. 0 where nothing can be said."""
    bad = blocked | ~np.isfinite(image)
    good = np.float32(1) / noise**2
    good[bad] = 0
    d = np.where(bad, np.float32(0), image - mean)
    np.clip(d, -10 * noise, 10 * noise, out=d)
    s = fwhm / 2.3548
    top = gaussian_filter(d * good, s, mode="constant", truncate=3)
    below = np.sqrt(np.maximum(gaussian_filter(good, s / math.sqrt(2), mode="constant", truncate=3), 0))
    out = np.zeros_like(top)
    np.divide(top, below, out=out, where=below > 0.3 * float(np.median(below)))
    out[bad] = 0
    some = out[::3, ::3]
    some = some[some != 0]
    spread = 1.4826 * float(np.median(np.abs(some - np.median(some)))) if some.size > 100 else 0.0
    if not spread:
        return np.zeros_like(out)
    out /= spread
    return np.clip(out, -CLIP, CLIP, out=out)


def strip_rows(shape: tuple[int, int], n: int, free: float) -> int:
    """Rows of ``n`` maps of this shape that fit into the free memory together, or 0 if all of them do."""
    room = max(1e8, min(MEMORY, 0.4 * free))
    rows = int(room / (shape[1] * 2 * n))
    return 0 if rows >= shape[0] else max(1, rows)


def shelf(path: Path, n: int, shape: tuple[int, int]) -> list[np.ndarray]:
    """Room for ``n`` maps in a file."""
    whole = np.memmap(path, np.int16, "w+", shape=(n, *shape))
    return list(whole)


def blocked_by_stars(mean: np.ndarray, noise: float, count: np.ndarray, n: int) -> np.ndarray:
    """Where the fixed sky is so bright that what remains of it would imitate something."""
    return binary_dilation(mean > 12 * noise, iterations=2) | ~np.isfinite(mean) | (count < 0.5 * n)


def unit_for(weight: np.ndarray) -> float:
    """What the whole numbers must stand for so that the sum of all exposures always fits."""
    return CLIP * float(weight.sum()) / 32000


def whole(m: np.ndarray, weight: float, unit: float) -> np.ndarray:
    return np.rint(m * np.float32(weight / unit)).astype(np.int16)


def _add(out: np.ndarray, m: np.ndarray, dx: int, dy: int) -> None:
    """out[y, x] += m[y + dy, x + dx], where that exists."""
    h, w = out.shape
    if abs(dx) >= w or abs(dy) >= h:
        return
    y0, y1, x0, x1 = max(0, -dy), min(h, h - dy), max(0, -dx), min(w, w - dx)
    out[y0:y1, x0:x1] += m[y0 + dy : y1 + dy, x0 + dx : x1 + dx]


def motions(slow: float, fast: float, fine: float, rough: int) -> list[tuple[float, float, np.ndarray]]:
    """Cells of ``rough`` by ``rough`` fine motions: their middle, and those of them within the limits."""
    n = math.ceil(fast / (fine * rough) + 0.5)
    inner = (np.arange(rough) - (rough - 1) / 2) * fine
    dx, dy = (g.ravel() for g in np.meshgrid(inner, inner))
    out = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            cx, cy = i * fine * rough, j * fine * rough
            v = np.column_stack([cx + dx, cy + dy])
            speed = np.hypot(*v.T)
            v = v[(speed >= slow) & (speed <= fast)]
            if len(v):
                out.append((cx, cy, v))
    return out


def scan(
    m: Maps, t: np.ndarray, slow: float, fast: float, check: Callable[[], None], progress: Callable[[float], None]
) -> tuple[np.ndarray, int]:
    """Rows of (sum in sigma, x, y, vx, vy) in grid pixels, and how many motions were tried."""
    h = m.z[0].shape[0]
    # A path leaves its row by this much at most. The strips overlap by it, and each only answers for its own rows.
    reach = math.ceil(1.1 * fast * float(np.abs(t).max())) + 3
    if not m.strip or m.strip >= h:
        return _scan(m.z, m, t, slow, fast, check, progress)
    core = max(m.strip - 2 * reach, reach, 32)
    begins = list(range(0, h, core))
    parts, count = [], 0
    for k, a in enumerate(begins):
        low, high = max(0, a - reach), min(h, a + core + reach)
        rows, count = _scan([np.array(z[low:high]) for z in m.z], m, t, slow, fast, check, lambda f, k=k: progress((k + f) / len(begins)))
        rows[:, 2] += low
        parts.append(rows[(rows[:, 2] >= a) & (rows[:, 2] < a + core)])
    merged = np.concatenate(parts)
    return merged[np.argsort(-merged[:, 0], kind="stable")], count


def _scan(
    z: list[np.ndarray], m: Maps, t: np.ndarray, slow: float, fast: float, check: Callable[[], None], progress: Callable[[float], None]
) -> tuple[np.ndarray, int]:
    n = len(z)
    order = np.argsort(t)
    size = max(2, round(math.sqrt(n)))
    groups = [g for g in np.array_split(order, math.ceil(n / size)) if len(g)]
    middles = [float(t[g].mean()) for g in groups]
    arc = float(np.ptp(t))
    longest = max(float(np.ptp(t[g])) for g in groups)
    fine = m.width / arc
    rough = max(1, min(12, int(0.8 * arc / max(longest, 1e-9))))
    cells = motions(slow, fast, fine, rough)
    limit = np.int16(min(32767, LOOK_AT * m.total / m.unit))
    h, w = z[0].shape
    done = [0]

    def one(cell: tuple[float, float, np.ndarray]) -> np.ndarray:
        check()
        cx, cy, v = cell
        sums = []
        for g, at in zip(groups, middles, strict=True):
            s = np.zeros((h, w), np.int16)
            for i in g:
                _add(s, z[i], round(cx * (t[i] - at)), round(cy * (t[i] - at)))
            sums.append(s)
        found = []
        out = np.empty((h, w), np.int16)
        for vx, vy in v:
            out[:] = 0
            for s, at in zip(sums, middles, strict=True):
                _add(out, s, round(vx * at), round(vy * at))
            if out.max() < limit:
                continue
            y, x = np.nonzero(out >= limit)
            found.append(np.column_stack([out[y, x] * (m.unit / m.total), x, y, np.full(len(x), vx), np.full(len(x), vy)]))
        done[0] += 1
        progress(done[0] / len(cells))
        if not found:
            return np.empty((0, 5))
        rows = np.concatenate(found)
        return rows[np.argsort(-rows[:, 0])[:5000]]

    rows = threads.each(one, cells)
    merged = np.concatenate(rows) if rows else np.empty((0, 5))
    return merged[np.argsort(-merged[:, 0])], sum(len(c[2]) for c in cells)


def single_out(rows: np.ndarray, width: float, arc: float, most: int) -> np.ndarray:
    """The best sum of each object: the same one also shows, weaker, for motions and places close by."""
    kept: list[np.ndarray] = []
    while len(rows) and len(kept) < most:
        kept.append(rows[0])
        rows = rows[1:][~_same(rows[1:, 1:], rows[0, 1:], width, arc)]
    return np.array(kept) if kept else np.empty((0, 5))


def _same(a: np.ndarray, b: np.ndarray, width: float, arc: float) -> np.ndarray:
    """Which paths of ``a`` come close to the path ``b`` anywhere in the session."""
    d, v = a[:, :2] - b[:2], a[:, 2:] - b[2:]
    vv = (v * v).sum(axis=1)
    t = np.clip(-(d * v).sum(axis=1) / np.where(vv == 0, 1.0, vv), -arc / 2, arc / 2)  # apart by the same everywhere if vv is 0
    return np.hypot(*(d + v * t[:, None]).T) < 2.5 * width


def refine(m: Maps, row: np.ndarray) -> tuple[float, float, float, float, float]:
    """(sum, x, y, vx, vy) at the best place and motion close to a found one."""
    arc = float(np.ptp(m.t))
    unit = np.array([0.5 * m.width, 0.5 * m.width, m.width / arc, m.width / arc])

    def cost(p: np.ndarray) -> float:
        return -m.sum(*(row[1:] + p * unit)) if np.abs(p).max() < 3 else 0.0

    start = np.vstack([np.zeros(4), np.eye(4) * 0.7])
    got = minimize(cost, np.zeros(4), method="Nelder-Mead", options={"initial_simplex": start, "maxfev": 200, "xatol": 0.02, "fatol": 0.005})
    x, y, vx, vy = row[1:] + got.x * unit
    return -float(got.fun), float(x), float(y), float(vx), float(vy)


def steady(m: Maps, each: np.ndarray) -> bool:
    """It must be there all the time. A leftover of a few exposures, such as a group of warm pixels, is not."""
    seen = each != 0  # exactly 0 is a covered place: behind a star, or beyond the edge
    n = int(seen.sum())
    if n < max(FEWEST - 2, 0.5 * len(each)):
        return False
    each, w, t = each[seen], m.weight[seen], m.t[seen]
    expected = w * float((each * w).sum() / (w**2).sum())  # signal-to-noise in each exposure if its brightness stays the same
    error = np.sqrt(1 + (UNEVEN * expected) ** 2)
    off = (each - expected) / error
    if chi2.sf((off**2).sum(), n - 1) < 1e-3 or poisson.sf((off > 2.5).sum() - 1, n * norm.sf(2.5)) < 1e-3:
        return False
    first = np.zeros(n, bool)
    first[np.argsort(t)[: n // 2]] = True
    a, b = (float((each[p] * w[p]).sum() / (expected[p] * w[p]).sum()) for p in (first, ~first))
    noise = [1 / float(np.sqrt((expected[p] ** 2).sum())) for p in (first, ~first)]
    return abs(a - b) < 3 * math.hypot(*noise) + UNEVEN and min(a, b) > 0.4


def around(m: Maps, x: float, y: float, vx: float, vy: float) -> float:
    """The sum a little beside the path, in all directions: near zero for a point of light, high for a wide glow."""
    r = max(3.0, 2.2 * m.width)
    turns = np.arange(8) * math.pi / 4
    return float(np.mean([m.sum(x + r * math.cos(a), y + r * math.sin(a), vx, vy) for a in turns]))


def _turn_over(m: Maps) -> None:
    """Bright becomes dark and the other way round, in place to save memory."""
    for z in m.z:
        np.negative(z, out=z)


def _cross(a: np.ndarray, b: np.ndarray, width: float, arc: float) -> bool:
    """Whether two paths touch, no matter when."""
    t = np.linspace(-arc / 2, arc / 2, 60)[:, None]
    p, q = a[:2] + a[2:] * t, b[:2] + b[2:] * t
    return bool(np.hypot(*(p[:, None] - q[None]).transpose(2, 0, 1)).min() < 3 * width)


def _checked(m: Maps, rows: np.ndarray, least: float, check: Callable[[], None]) -> tuple[list[tuple[float, np.ndarray, np.ndarray]], int]:
    """(sum, path, signal-to-noise in every exposure) of what reaches ``least``, is there all the time and looks like a point; and how many do not."""
    arc = float(np.ptp(m.t))
    seen: list[np.ndarray] = []
    good, weak = [], 0
    for row in single_out(rows[rows[:, 0] > 0.85 * least], m.width, arc, KEPT):
        check()
        snr, *place = refine(m, row)
        path = np.array(place)
        if snr < least or any(_same(path[None], b, m.width, arc)[0] for b in seen):
            continue
        seen.append(path)
        each = m.series(*place)
        if steady(m, each) and around(m, *place) <= WIDE * snr:
            good.append((snr, path, each))
        else:
            weak += 1
    return good, weak


def search(
    m: Maps, slow: float, fast: float, check: Callable[[], None] = lambda: None, progress: Callable[[float, str], None] = lambda f, m: None
) -> Outcome:
    """``slow`` and ``fast`` in analysis pixels per minute."""
    slow, fast = slow / m.step, fast / m.step
    arc, n = float(np.ptp(m.t)), len(m.z)
    fine = m.width / arc
    size = m.z[0].size
    notes = []
    groups = math.ceil(n / max(2, round(math.sqrt(n))))
    affordable = math.sqrt(MOST_WORK / 2 / (size * groups) / math.pi) * fine
    if affordable < fast:
        fast = affordable
        notes.append("faster motions were left out, because adding up this many large exposures for them would take too long")
    rows, count = scan(m, m.t, slow, fast, check, lambda f: progress(0.45 * f, "Adding up the exposures along possible motions"))
    places = size / m.width**2
    trials = float(norm.isf(FALSE_ALARMS / max(1.0, places * count)))
    good, out_weak = _checked(m, rows, trials, check)
    _turn_over(m)
    try:
        dark, _ = scan(m, m.t, slow, fast, check, lambda f: progress(0.5 + 0.45 * f, "Control search for dark spots, which cannot be real"))
        fakes, _ = _checked(m, dark, 0.8 * trials, check)
    finally:
        _turn_over(m)
    # A bright object leaves a dark streak in what remains, because the combined image holds a little of it. That says nothing about chance.
    control = max((s for s, p, _ in fakes if not any(b > 1.5 * s and _cross(p, q, m.width, arc) for b, q, _ in good)), default=LOOK_AT)
    need = max(trials, control + ABOVE_CONTROL)
    out = Outcome([], count, fast * m.step, need, control, out_weak, notes)
    for snr, path, each in good:
        if snr < need:
            out.weak += 1
            continue
        x, y, vx, vy = (float(v) * m.step for v in path)
        out.movers.append(Mover(x, y, vx, vy, snr, each))
    out.movers.sort(key=lambda k: -k.snr)
    progress(1.0, "Finished adding up")
    return out


def picture(m: Maps, v: Mover, half: int = 20) -> dict[str, int | str]:
    """The exposures added up along the motion, around the object, small enough to be kept with the finding: grey levels in base64."""
    d = np.arange(-half, half + 1, dtype=float)
    total = np.zeros((len(d), len(d)))
    for z, t in zip(m.z, m.t, strict=True):
        x, y = (v.x + v.vx * t) / m.step, (v.y + v.vy * t) / m.step
        total += map_coordinates(z, np.meshgrid(y + d, x + d, indexing="ij"), order=1, output=np.float32, cval=0)
    total *= m.unit / m.total
    grey = np.clip((total + 3) / (max(v.snr, 6.0) + 3) * 255, 0, 255).astype(np.uint8)
    return {"side": len(d), "grey": base64.b64encode(grey.tobytes()).decode("ascii")}
