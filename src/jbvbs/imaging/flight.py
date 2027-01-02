"""Take a picture apart for a flight into it: its stars one by one, each with its measured distance, and what is left without them.

Every star keeps the look it has in the picture. One without a good distance has none here either, and is drawn at the far background.
What is left, the nebula or galaxy, stays flat: one picture cannot tell how deep it is.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

LY_PER_KPC = 3261.56
SURE = 5.0  # parallax over its error: a distance is then good to about a fifth
LEAST_STARS = 20
YARDSTICK = 41  # this many brighter stars tell how large and bright a star can look
WIDEST = 130  # px, half of the largest piece cut out for one bright star
FAR_LEG = 0.5  # share of the flight spent among the stars when the object is far behind them
NEAREST_GROWTH = 5.0  # the object is at most enlarged this much, or only its pixels would be seen


@dataclass(slots=True)
class Star:
    x: float  # in pixels of the layer
    y: float
    years: float  # light years from the Earth, inf when it is not known well
    mag: float
    peak: float  # brightest value in the picture above the sky, 0 to 1
    patch: np.ndarray  # uint8 (n, n, 3), its light alone, brightened so that the peak is white
    color: tuple[int, int, int]


@dataclass(slots=True)
class Layers:
    flat: np.ndarray  # uint8 (h, w, 3), the picture without its stars
    stars: list[Star]

    @property
    def known(self) -> list[Star]:
        return [s for s in self.stars if math.isfinite(s.years)]


def years_of(plx: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Light years from parallaxes in milliarcseconds; inf where the parallax is not sure."""
    with np.errstate(divide="ignore", invalid="ignore"):
        good = (plx > 0) & (error > 0) & (plx >= SURE * error)
        return np.where(good, LY_PER_KPC / plx, np.inf)


def _shrink(a: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = (a.shape[0] + 1) // 2, (a.shape[1] + 1) // 2
    even = ((0, h * 2 - a.shape[0]), (0, w * 2 - a.shape[1]))
    a, weight = np.pad(a * weight[..., None], (*even, (0, 0))), np.pad(weight, even)
    total = weight.reshape(h, 2, w, 2).sum((1, 3))
    mean = a.reshape(h, 2, w, 2, a.shape[2]).sum((1, 3)) / np.maximum(total, 1e-6)[..., None]
    return mean, np.minimum(total, 1.0)


def fill(a: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Close the holes smoothly from what surrounds them. ``a``: float32 (h, w, 3)."""
    steps = [(a, (~hole).astype(np.float32))]
    while min(steps[-1][0].shape[:2]) > 2 and steps[-1][1].min() < 1:
        steps.append(_shrink(*steps[-1]))
    low = steps[-1][0]
    for fine, weight in reversed(steps[:-1]):
        h, w = weight.shape
        y, x = (np.arange(h) - 0.5) / 2, (np.arange(w) - 0.5) / 2
        y0, x0 = np.clip(np.floor(y).astype(int), 0, low.shape[0] - 1), np.clip(np.floor(x).astype(int), 0, low.shape[1] - 1)
        y1, x1 = np.minimum(y0 + 1, low.shape[0] - 1), np.minimum(x0 + 1, low.shape[1] - 1)
        fy, fx = np.clip(y - y0, 0, 1).astype(np.float32)[:, None, None], np.clip(x - x0, 0, 1).astype(np.float32)[None, :, None]
        up = low[y0] * (1 - fy) + low[y1] * fy
        up = up[:, x0] * (1 - fx) + up[:, x1] * fx
        low = fine * weight[..., None] + up * (1 - weight[..., None])
    return low


def _measure(light: np.ndarray, x: float, y: float, width: float) -> tuple[float, float, float, float] | None:
    """(x, y, radius, height above the sky) of the star near this place as it looks in the picture, None if none stands out there."""
    h, w = light.shape
    reach = max(2, round(width * 0.8))
    cx, cy = round(x), round(y)
    a0, b0 = max(0, cx - reach), max(0, cy - reach)
    near = light[b0 : min(h, cy + reach + 1), a0 : min(w, cx + reach + 1)]
    if near.size == 0:
        return None
    j, i = np.unravel_index(int(np.argmax(near)), near.shape)
    px, py = a0 + int(i), b0 + int(j)
    half = max(6, math.ceil(width * 3))
    while True:
        u0, v0, u1, v1 = max(0, px - half), max(0, py - half), min(w, px + half + 1), min(h, py + half + 1)
        part = light[v0:v1, u0:u1]
        r = np.hypot(np.arange(u0, u1)[None, :] - px, np.arange(v0, v1)[:, None] - py)
        ring = part[(r > half * 0.75) & (r <= half)]
        if ring.size < 8:
            return None
        sky = float(np.median(ring))
        noise = 1.4826 * float(np.median(np.abs(ring - sky)))
        if float(light[py, px]) - sky < max(4 * noise, 8.0):
            return None
        n = r.astype(int).ravel()
        mean = np.bincount(n, part.ravel()) / np.maximum(np.bincount(n), 1)
        over = np.flatnonzero(mean[: half + 1] < sky + 0.5 * noise + 1.0)
        edge = int(over[0]) if over.size else half
        if edge < half * 0.75 or half >= WIDEST:
            return float(px), float(py), float(max(edge, width, 2.0)) + 1, float(light[py, px]) - sky
        half = min(WIDEST, half * 2)


def take_apart(picture: np.ndarray, places: np.ndarray, years: np.ndarray, mags: np.ndarray, width: float, check: Callable[[], None] = lambda: None) -> Layers:
    """``picture``: uint8 (h, w, 3) as shown on the screen. ``places``: (n, 2) pixels of the catalogued stars.
    ``width``: of an ordinary star, in pixels."""
    a = picture.astype(np.float32)
    light = a.mean(2)
    h, w = light.shape
    found: list[tuple[int, float, float, float]] = []
    sizes: list[tuple[float, float]] = []
    usual = np.array([math.inf, math.inf])
    taken = np.zeros((h, w), bool)  # the middle of a star that was found already, so that two entries do not share one
    for k in np.argsort(mags, kind="stable"):
        if len(found) % 200 == 0:
            check()
        x, y = places[k]
        if not (0 <= x < w and 0 <= y < h):
            continue
        m = _measure(light, float(x), float(y), width)
        if m is None or taken[int(m[1]), int(m[0])]:
            continue
        x, y, r, high = m
        if len(sizes) >= YARDSTICK // 2:
            # A faint star on a bright wisp of a nebula would take the wisp along, or be one of its knots.
            # Fainter entries are never given more than the brighter ones, or such mistakes would add up.
            usual = np.minimum(usual, np.median(sizes[-YARDSTICK:], axis=0))
            if high > 1.4 * usual[1]:
                continue
            r = min(r, 1.3 * float(usual[0]))
        sizes.append((r, high))
        taken[max(0, int(m[1]) - 1) : int(m[1]) + 2, max(0, int(m[0]) - 1) : int(m[0]) + 2] = True
        found.append((int(k), x, y, r))
    hole = np.zeros((h, w), bool)
    for _, x, y, r in found:
        n = math.ceil(r)
        u0, v0, u1, v1 = max(0, int(x) - n), max(0, int(y) - n), min(w, int(x) + n + 1), min(h, int(y) + n + 1)
        hole[v0:v1, u0:u1] |= np.hypot(np.arange(u0, u1)[None, :] - x, np.arange(v0, v1)[:, None] - y) <= r
    check()
    smooth = fill(a, hole)
    check()
    left = np.clip(a - smooth, 0, None) * hole[..., None]
    stars = []
    for k, x, y, r in found:
        n = math.ceil(r)
        u0, v0, u1, v1 = max(0, int(x) - n), max(0, int(y) - n), min(w, int(x) + n + 1), min(h, int(y) + n + 1)
        far = np.hypot(np.arange(u0, u1)[None, :] - x, np.arange(v0, v1)[:, None] - y)
        mine = left[v0:v1, u0:u1] * np.clip(r - far + 0.5, 0, 1)[..., None]
        left[v0:v1, u0:u1] -= mine  # the light of two close stars is given out once
        peak = float(mine.max())
        if peak < 2:
            continue
        whole = np.zeros((2 * n + 1, 2 * n + 1, 3), np.float32)
        whole[v0 - int(y) + n : v1 - int(y) + n, u0 - int(x) + n : u1 - int(x) + n] = mine
        total = mine.sum((0, 1))
        color = total / max(float(total.max()), 1e-6) * 255
        stars.append(Star(x, y, float(years[k]), float(mags[k]), peak / 255, np.clip(whole * (255 / peak) + 0.5, 0, 255).astype(np.uint8),
                          (int(color[0]), int(color[1]), int(color[2]))))  # fmt: skip
    flat = np.clip(smooth + _grain(a, smooth, hole) + 0.5, 0, 255).astype(np.uint8)
    return Layers(flat, stars)


def _grain(a: np.ndarray, smooth: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """The closed holes would stand out as smooth discs in a noisy picture, so they get the grain of a place beside them."""
    rough = a - (np.roll(a, 2, 0) + np.roll(a, -2, 0) + np.roll(a, 2, 1) + np.roll(a, -2, 1)) / 4
    rough *= 0.89  # the mean of four neighbours adds a little noise of its own
    limit = 3 * 1.4826 * float(np.median(np.abs(rough[::5, ::5])))
    rough = np.clip(np.where(hole[..., None], 0, rough), -limit, limit)
    out = np.zeros_like(a)
    open_ = hole.copy()
    for dy, dx in ((37, 53), (-61, 29), (17, -83), (-97, -71)):
        there = np.roll(hole, (dy, dx), (0, 1))
        use = open_ & ~there
        out[use] = np.roll(rough, (dy, dx), (0, 1))[use]
        open_ &= there
    return out


# ---- the way through it --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Route:
    """Straight from the Earth towards one place of the picture."""

    x: float  # in pixels of the layer
    y: float
    object_years: float  # of the flat layer, inf when it is not known
    end: float  # light years flown at the end
    stars_end: float = math.inf  # where the stars are passed; beyond the end if the object lies among them

    def gone(self, share: float) -> float:
        """Light years flown after that share of the flight (0 to 1).

        The object grows by the same factor every second, which looks like a steady approach. One that lies far behind the
        stars is reached in a second part: first past the stars, then faster and faster.
        """
        share = min(max(share, 0.0), 1.0)
        if not math.isfinite(self.object_years):
            return self.end * share
        most = self.growth(self.end)
        if self.stars_end >= self.end:
            return self.object_years * (1 - most**-share)
        if share <= FAR_LEG:
            return self.stars_end * share / FAR_LEG
        first, rest = self.growth(self.stars_end), (share - FAR_LEG) / (1 - FAR_LEG)
        return self.object_years * (1 - 1 / (first * (most / first) ** (rest * rest)))

    def growth(self, gone: float) -> float:
        """How much larger the flat layer looks after that many light years."""
        return 1.0 if not math.isfinite(self.object_years) else self.object_years / max(self.object_years - gone, 1e-9)


def route(layers: Layers, at: tuple[float, float], size_px: float, object_years: float | None) -> Route:
    """To where the object nearly fills the view. Through the stars only, when its distance is not known."""
    h, w = layers.flat.shape[:2]
    known = np.array([s.years for s in layers.known] or [1000.0])
    through = float(np.percentile(known, 95))
    if not object_years or object_years <= 0:
        return Route(*at, math.inf, through)
    grow = min(max(min(h, w) / max(size_px * 0.95, 1.0), 1.8), NEAREST_GROWTH)
    return Route(*at, object_years, object_years * (1 - 1 / grow), through)


def eased(t: float) -> float:
    """From 0 to 1, starting and stopping gently."""
    t = min(max(t, 0.0), 1.0)
    soft = 0.15
    top = 1 / (1 - soft)
    if t < soft:
        return top * t * t / (2 * soft)
    if t > 1 - soft:
        return 1 - top * (1 - t) ** 2 / (2 * soft)
    return top * (t - soft / 2)


def rows_to_arrays(rows: Sequence[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(ra, dec, light years, magnitude) of the Gaia rows that have a place and a brightness."""

    def column(name: str) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            try:
                out[i] = float(r.get(name) or "nan")
            except (TypeError, ValueError):
                continue
        return out

    ra, dec, mag, plx, error = (column(n) for n in ("RA_ICRS", "DE_ICRS", "Gmag", "Plx", "e_Plx"))
    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mag)
    return ra[ok], dec[ok], years_of(plx, error)[ok], mag[ok]
