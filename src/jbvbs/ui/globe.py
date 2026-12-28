"""One renderer for every planet and the Moon: a real map wrapped around a ball of the right shape, lit from where the Sun is.

Works on plain arrays, without a graphics card. Places are (right, up, nearer) in radii of the equator; right is west in the sky and
up the planet's north pole. ``flip`` turns the picture as a telescope does. Which pixel shows which place of the map changes only with
size and tilt, so it is kept; from one moment to the next only the longitude moves on, and that is quick.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..planetary import maps

Vector = tuple[float, float, float]
AMBIENT = 0.0025  # of full light on the night side, so that it is not a hole in the sky


@dataclass(frozen=True, slots=True)
class Shadow:
    """Of a moon, on the globe: everything near the line through ``axis`` along the sunlight."""

    axis: Vector
    dark: float
    soft: float


@dataclass(frozen=True, slots=True)
class Scene:
    body: str
    middle: float  # map longitude east in the middle of the disc, degrees
    tilt: float  # degrees, above 0 the north pole leans towards us
    sun: Vector
    shadows: tuple[Shadow, ...] = field(default=())


@lru_cache(maxsize=2)
def _levels(body: str) -> tuple[np.ndarray, ...]:
    """The map, and the map at half the size again and again: far away, a fine one would flicker."""
    a = maps.load(body)
    a = np.dstack([a, np.full(a.shape[:2], 255, "u1")])  # four bytes a point, so that one can be fetched as one number
    out = [a]
    while a.shape[1] > 128 and a.shape[0] % 2 == 0 and a.shape[1] % 2 == 0:
        a = ((a[0::2, 0::2].astype("u2") + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2] + 2) >> 2).astype("u1")
        out.append(a)
    return tuple(out)


def outline(flat: float, tilt: float) -> float:
    """Height of the disc over its width."""
    s = math.sin(math.radians(tilt))
    return math.sqrt(flat**2 * (1 - s * s) + s * s)


def surface(x: np.ndarray, y: np.ndarray, flat: float, tilt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(nearer, share along the pole, and the two parts of the longitude) of the visible surface at (right, up) on the disc."""
    s, c = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
    # the ball stretched along its axis until it is round; k is how much
    k = 1 / flat**2 - 1
    aa, ab, bb = 1 + k * s * s, k * c * s * y, x * x + y * y * (1 + k * c * c) - 1
    z = (-ab + np.sqrt(np.maximum(ab * ab - aa * bb, 0))) / aa
    return z, y * c + z * s, x, z * c - y * s


def place(lat: float, lead: float, tilt: float, flat: float) -> Vector:
    """(right, up, nearer) of a place on the globe. ``lat`` is measured at the centre, ``lead`` in degrees east of the middle."""
    a, b, c = math.radians(lat), math.radians(tilt), math.radians(lead)
    far = 1 / math.hypot(math.cos(a), math.sin(a) / flat)
    x, y, z = far * math.cos(a) * math.sin(c), far * math.sin(a), far * math.cos(a) * math.cos(c)
    return x, y * math.cos(b) - z * math.sin(b), y * math.sin(b) + z * math.cos(b)


class _Shape:
    """Everything about the pixels of one size and tilt that stays the same while the planet turns."""

    def __init__(self, body: str, radius: int, tilt: float, sun: Vector, flip: tuple[int, int]):
        info = maps.BODIES[body]
        self.size, self.tilt = 2 * radius + 4, tilt
        n = self.size
        flat, high = info.flat, outline(info.flat, tilt)
        line = (np.arange(n, dtype="f4") + 0.5 - n / 2) / radius
        x, y = np.meshgrid(line * flip[0], -line * flip[1])
        rho = np.hypot(x, y / high)
        cover = np.clip((1 - rho) * radius + 0.5, 0, 1)
        self.at = np.flatnonzero(cover > 0)
        # the pixels near the edge last: they take a coarser map, because the globe is seen at a slant there
        self.at = self.at[np.argsort(rho.ravel()[self.at] > 0.9, kind="stable")]
        x, y, rho, self.cover = (a.ravel()[self.at] for a in (x, y, rho, cover))
        inside = np.minimum(1, (1 - 0.4 / radius) / np.maximum(rho, 1e-6))  # the soft edge takes the colour just inside
        x, y = x * inside, y * inside
        z, pole, right, front = surface(x, y, flat, tilt)
        ring_shadow = ring_shade(np.stack([x, y, z], axis=-1), tilt, sun, radius) if body == "saturn" else 1.0
        # where the sunlight that ends here comes past, measured across the light: a moon's shadow is a round spot there
        d = np.array(sun, "f8")
        a = np.cross([0.0, 1.0, 0.0], d)
        self.across = a / np.linalg.norm(a), np.cross(d, a / np.linalg.norm(a))
        self.beam = tuple((x * v[0] + y * v[1] + z * v[2]).astype("f4") for v in self.across)
        lat = np.arctan2(pole, np.hypot(right, front))
        lon = np.degrees(np.arctan2(right, front))
        # the way straight up from the ground
        s, c = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
        k = (1 / flat**2 - 1) * pole
        up = np.stack([x, y + k * c, z + k * s], axis=-1)
        up /= np.linalg.norm(up, axis=-1, keepdims=True)
        eye, day = np.clip(up[:, 2], 0.04, 1), up @ np.array(sun, "f4")
        near, day = np.clip(day + info.haze, 0, 2 * info.haze), np.maximum(day, 0)
        day = np.where(near < 2 * info.haze, near**2 / (4 * info.haze), day)  # air carries some light past the edge of the day
        e = info.edge
        self.shine = np.minimum(day, 1)
        self.shine = (self.shine ** e * eye ** (e - 1) * ring_shadow).astype("f4")
        self.factor = np.clip(_screen(self.shine) * self.cover * 256, 0, 256).astype("f4")
        self.alpha = (self.cover * 255).astype("u4") << 24
        # which map is as fine as the picture
        levels = _levels(body)
        want = levels[0].shape[1] / (2 * math.pi * radius)
        self.parts = []
        base = max(0, min(len(levels) - 1, round(math.log2(max(want, 1)))))
        split = int((rho <= 0.9).sum())
        for level, idx in ((base, slice(0, split)), (min(base + 1, len(levels) - 1), slice(split, None))):
            h, w = levels[level].shape[:2]
            row = np.clip((90 - np.degrees(lat[idx])) * h / 180 - 0.5, 0, h - 1.001)
            top = row.astype("i4")
            self.parts.append((level, idx, top * w, (row - top).astype("f4")[:, None], np.rint((lon[idx] * w / 360 - 0.5) * 256).astype("i4"),
                               np.rint(row).astype("i4") * w))  # fmt: skip
        self.levels = levels

    def colours(self, middle: float, quick: bool) -> np.ndarray:
        """Three rows (red, green, blue) of screen values. ``quick`` takes the nearest point of the map, for a moving picture."""
        out = np.empty((len(self.at), 4), "u1")
        for level, idx, row, down, column, nearest in self.parts:
            m = self.levels[level]
            w = m.shape[1]
            c = column + round((middle % 360) * w / 360 * 256)  # between -w / 2 and 3 w / 2 turns of 1 / 256
            if quick:
                c += 128
            c[c < 0] += w * 256
            c[c >= w * 256] -= w * 256
            left = c >> 8
            if quick:
                left += nearest
                m.reshape(-1).view("u4").take(left, out=out.view("u4")[idx, 0], mode="clip")
                continue
            m = m.reshape(-1).view("u4")
            across = ((c & 255) * np.float32(1 / 256))[:, None]
            right = np.where(left + 1 == w, 0, left + 1)

            def four(at: np.ndarray, m: np.ndarray = m) -> np.ndarray:
                return m.take(at).view("u1").reshape(-1, 4).astype("f4")

            a = four(row + left)
            a += (four(row + right) - a) * across
            b = four(row + w + left)
            b += (four(row + w + right) - b) * across
            a += (b - a) * down
            out[idx] = a + 0.5
        return out

    def darkened(self, shadows: Sequence[Shadow]) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each shadow of a moon: which pixels it touches, and the share of sunlight left there."""
        found = []
        for s in shadows:
            u, v = (float(np.dot(s.axis, a)) for a in self.across)
            if math.hypot(u, v) > 1 + s.soft:
                continue
            near = np.flatnonzero(np.abs(self.beam[0] - u) < s.soft)
            off = np.hypot(self.beam[0][near] - u, self.beam[1][near] - v)
            k = np.clip((off - s.dark) / max(s.soft - s.dark, 1e-4), 0, 1)
            found.append((near, k * k * (3 - 2 * k)))
        return found


@lru_cache(maxsize=6)
def _shape(body: str, radius: int, tilt: float, sun: Vector, flip: tuple[int, int]) -> _Shape:
    return _Shape(body, radius, tilt, sun, flip)


# ---- Saturn's rings --------------------------------------------------------------------------------
RING_REACH = 137000 / 60268  # radii of the equator
LEAST = 0.004  # sine: exactly edge-on the rings are thinner than anything that could be drawn


@lru_cache(maxsize=8)
def _ring_sums(slant: float) -> tuple[np.ndarray, np.ndarray]:
    """Running sums along the rings of the light they send back, and of the share they let through at this slant.

    The mean over any stretch is then a difference of two of them, so fine ringlets never break up into dots.
    """
    colour, depth = maps.rings()
    values = np.c_[(colour / 255.0) ** 2.2, np.exp(-depth.astype("f8") / slant)]
    ends = np.pad(np.cumsum(values, axis=0), ((1, 0), (0, 0)))
    return ends[:, :3], ends[:, 3]


def _mean(sums: np.ndarray, far: np.ndarray, wide: np.ndarray | float, outside: float) -> np.ndarray:
    """Mean over ``wide`` around the distance ``far``, both in radii of the equator."""
    n = len(sums) - 1
    middle, half = (far * 60268 - maps.RING_INNER) / maps.RING_STEP, np.maximum(np.asarray(wide) * 60268 / maps.RING_STEP / 2, 0.5)
    a, b = middle - half, middle + half
    low, high = np.clip(a, 0, n).astype("i4"), np.clip(b, 0, n).astype("i4")
    part = np.clip((np.clip(b, 0, n) - np.clip(a, 0, n)) / (b - a), 0, 1)
    found = sums[high] - sums[low]
    count = np.maximum(high - low, 1)
    if sums.ndim == 2:
        return found / count[..., None] * part[..., None]
    return np.where(high > low, found / count, outside) * part + outside * (1 - part)


def _away(v: float) -> float:
    """Never quite nothing."""
    return math.copysign(max(abs(v), LEAST), v)


def ring_shade(place: np.ndarray, tilt: float, sun: Vector, radius: float) -> np.ndarray:
    """Share of the sunlight that comes through the rings to each place on the globe."""
    pole = np.array([0.0, math.cos(math.radians(tilt)), math.sin(math.radians(tilt))])
    d = np.array(sun)
    high = _away(float(d @ pole))
    step = -(place @ pole) / high
    far = np.linalg.norm(place + step[:, None] * d, axis=-1)
    through = _mean(_ring_sums(abs(high))[1], far, 1.5 / radius * min(1 / abs(high), 8), 1.0)
    return np.where(step > 0, through, 1).astype("f4")


@lru_cache(maxsize=3)
def _rings(radius: int, tilt: float, sun: Vector, flip: tuple[int, int], fine: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(light, share let through from behind, whether it is the half nearer than the globe) on a picture RING_REACH wide."""
    flat = maps.BODIES["saturn"].flat
    s, c = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
    s = _away(s)
    d = np.array(sun)
    half = math.ceil(radius * RING_REACH) + 2
    tall = min(half, math.ceil(half * abs(s)) + 3)
    x = (np.arange(2 * half * fine, dtype="f4") + 0.5) / fine - half
    y = (np.arange(2 * tall * fine, dtype="f4") + 0.5) / fine - tall
    x, y = np.meshgrid(x / radius * flip[0], -y / radius * flip[1])
    # the point of the ring plane behind each pixel, and how far out it is
    z = -y * c / s
    far = np.sqrt(x * x + y * y + z * z)
    wide = np.hypot(x, y / s**2) / np.maximum(far, 1e-3) / radius / fine  # how much of the rings one pixel covers, from inside to outside
    lights, shares = _ring_sums(abs(s))
    light, through = _mean(lights, far, wide, 0), _mean(shares, far, wide, 1.0)
    # the globe's shadow: how close the way to the Sun passes to the middle of the ball, stretched along its pole until it is round
    pole = np.array([0.0, c, s])
    dd = d + (1 / flat - 1) * float(d @ pole) * pole
    dd /= np.linalg.norm(dd)
    along = x * dd[0] + y * dd[1] + z * dd[2]
    near = np.sqrt(np.maximum(far * far - along * along, 0))
    sunny = np.where(along < 0, np.clip((near - 0.992) / 0.016, 0, 1), 1)
    lit_side = 1.0 if (d @ pole) * s > 0 else 0.12  # from the dark side only what leaks through
    shine = light * (sunny * lit_side + AMBIENT / 2)[..., None].astype("f4")

    def small(a: np.ndarray) -> np.ndarray:
        return a.reshape(2 * tall, fine, 2 * half, fine, -1).mean((1, 3))

    return small(shine) ** (1 / 2.2), small(through)[..., 0], small((z > 0).astype("f4"))[..., 0]


def _with_rings(globe: np.ndarray, radius: int, tilt: float, sun: Vector, flip: tuple[int, int], quick: bool) -> np.ndarray:
    light, through, nearer = _rings(radius, tilt, sun, flip, 1 if quick else 2)
    h, w = through.shape
    n = globe.shape[0]
    tall = max(h, n)
    out = np.zeros((tall, w, 4), "f4")
    out[(tall - n) // 2 : (tall + n) // 2, (w - n) // 2 : (w + n) // 2] = globe
    band = out[(tall - h) // 2 : (tall + h) // 2]
    # over the globe where the rings are nearer; otherwise the globe hides them
    left = np.where(nearer > 0.5, through, 1)[..., None]
    shows = np.where(nearer > 0.5, 1, 1 - band[..., 3] / 255)[..., None]
    solid = (1 - through[..., None]) * shows
    band[..., :3] = band[..., :3] * left + 255 * light * shows
    band[..., 3:] = 255 - (255 - band[..., 3:]) * (1 - solid)
    band[..., 3] = np.maximum(band[..., 3], band[..., :3].max(-1))  # a picture with its colours already times cover allows no more
    return np.minimum(out + 0.5, 255).astype("u1")


def _screen(shine: np.ndarray) -> np.ndarray:
    """Maps hold screen values, which grow like the light to the power 1 / 2.2."""
    return np.minimum(shine + AMBIENT, 1.0) ** (1 / 2.2)


def render(scene: Scene, radius: int, flip: tuple[int, int] = (1, 1), quick: bool = False) -> np.ndarray:
    """The globe with this radius in pixels, as rows x columns x (red, green, blue, cover), colours already times cover."""
    fine = tuple(round(v / 0.002) * 0.002 for v in scene.sun)
    shape = _shape(scene.body, radius, round(scene.tilt / 0.05) * 0.05, fine, flip)
    k = shape.factor
    dark = shape.darkened(scene.shadows)
    if dark:
        k = k.copy()
        for at, left in dark:
            k[at] = np.minimum(k[at], _screen(shape.shine[at] * left) * shape.cover[at] * 256)
    a = shape.colours(scene.middle, quick).view("u4")[:, 0]
    k = k.astype("u4")
    # red and blue together, then green: two of the four bytes at a time have room to be multiplied
    a = (((a & 0x00FF00FF) * k >> 8) & 0x00FF00FF) | (((a & 0x0000FF00) * k >> 8) & 0x0000FF00) | shape.alpha
    n = shape.size
    out = np.zeros(n * n, "u4")
    out[shape.at] = a
    picture = out.view("u1").reshape(n, n, 4)
    return _with_rings(picture, radius, shape.tilt, fine, flip, quick) if scene.body == "saturn" else picture
