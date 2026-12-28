"""Draws the Moon at any zoom: NASA's picture on a ball, lit through its real heights, with the shadows that mountains throw.

Goes on where ``globe`` stops: that one draws a whole small ball, this one any part of a large one. Works on plain arrays, without a
graphics card. Places on the disc are (right, up) in radii with the Moon's north up, as in ``globe``; ``View`` turns, flips and moves them.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..lunar.relief import PER_DEGREE, RADIUS_M, SLOPE, WEST, Patch, Relief

NIGHT = 0.0022  # of full light on the night side, so that the round shape can just be made out
CONTRAST = 2.6  # the map holds screen values (2.2); a little more brings out the seas as the eye knows them
SHADE = ((np.arange(256) / 255) ** CONTRAST).astype("f4")
SUN_SOFT = 0.0075  # radians: the Sun is no point, so shadows have soft edges
HIGH = 8500 / RADIUS_M  # no shadow is thrown from higher above the ground where it falls


FINE_FROM = 900.0  # pixels in the Moon's radius: from here on the finer heights show
FINEST = 3000.0  # pixels in the Moon's radius: from here on the maps hold nothing finer, and the picture is only enlarged
PIECE = 24000  # pixels worked on at a time, so that everything stays in the fast memory of the processor
_HANDS = ThreadPoolExecutor(2, thread_name_prefix="moon")  # two, so that a small laptop stays cool and usable


@dataclass(frozen=True, slots=True)
class Light:
    """How the Moon stands: the middle of its disc and where the Sun is overhead, degrees; and how deep it is in the Earth's shadow."""

    lon: float
    lat: float
    sun_lon: float
    sun_lat: float
    # an eclipse: middle of the Earth's shadow as (right, up) in radii of the Moon, its dark and its half shadow
    shadow: tuple[float, float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class View:
    """Which part of the disc is on the screen."""

    x: float = 0.0  # in the middle of the picture, in radii, north up
    y: float = 0.0
    radius: float = 200.0  # pixels
    turn: float = 0.0  # degrees by which the north pole leans to the left
    sx: int = 1
    sy: int = 1

    def matrix(self) -> tuple[float, float, float, float]:
        """From a step on the disc to a step on the screen (right, down), without the size."""
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        return self.sx * c, -self.sx * s, -self.sy * s, -self.sy * c

    def to_screen(self, x: float, y: float, wide: float, tall: float) -> tuple[float, float]:
        a, b, c, d = self.matrix()
        u, v = (x - self.x) * self.radius, (y - self.y) * self.radius
        return wide / 2 + a * u + b * v, tall / 2 + c * u + d * v

    def to_disc(self, px: float, py: float, wide: float, tall: float) -> tuple[float, float]:
        a, b, c, d = self.matrix()  # its own inverse, turned over
        u, v = (px - wide / 2) / self.radius, (py - tall / 2) / self.radius
        return self.x + a * u + c * v, self.y + b * u + d * v


def on_disc(lat: float, lon: float, light: Light) -> tuple[float, float, float]:
    """(right, up, nearer) of a place on the Moon."""
    a, b, c = math.radians(lat), math.radians(light.lat), math.radians(lon - light.lon)
    x, y, z = math.cos(a) * math.sin(c), math.sin(a), math.cos(a) * math.cos(c)
    return x, y * math.cos(b) - z * math.sin(b), y * math.sin(b) + z * math.cos(b)


def on_moon(x: float, y: float, light: Light) -> tuple[float, float] | None:
    """(latitude, longitude) at a place on the disc."""
    if x * x + y * y >= 1:
        return None
    z, b = math.sqrt(1 - x * x - y * y), math.radians(light.lat)
    up, front = y * math.cos(b) + z * math.sin(b), z * math.cos(b) - y * math.sin(b)
    return math.degrees(math.asin(min(max(up, -1), 1))), (light.lon + math.degrees(math.atan2(x, front)) + 180) % 360 - 180


def _direction(lon: float, lat: float) -> np.ndarray:
    a, b = math.radians(lon), math.radians(lat)
    return np.array([math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), math.sin(b)], "f4")


def _nearest(m: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    h, w = m.shape
    at = np.clip(row + 0.5, 0, h - 1).astype("i4") * w + np.clip(col + 0.5, 0, w - 1).astype("i4")
    return m.reshape(-1).take(at)


def _corners(row: np.ndarray, col: np.ndarray, shape: tuple[int, int]) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """The four points of a map around each place, and how far along it is between them."""
    h, w = shape
    row, col = np.clip(row, 0, h - 1.001), np.clip(col, 0, w - 1.001)
    r, c = row.astype("i4"), col.astype("i4")
    at = r * w + c
    return (at, at + 1, at + w, at + w + 1), (col - c).astype("f4"), (row - r).astype("f4")


def _between(m: np.ndarray, corners: tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray], decode) -> np.ndarray:
    (a, b, c, d), across, down = corners
    m = m.reshape(-1)
    a, b, c, d = (decode(m.take(k)) for k in (a, b, c, d))
    if a.ndim == 2:
        across, down = across[:, None], down[:, None]
    top = a + (b - a) * across
    return top + ((c + (d - c) * across) - top) * down


def _colours(a: np.ndarray) -> np.ndarray:
    return a.view("u1").reshape(-1, 4)[:, :3].astype("f4")


def _shadows(relief: Relief, up: np.ndarray, high: np.ndarray, sun: np.ndarray, level: int, quick: bool, patch: Patch | None = None) -> np.ndarray:
    """Share of the Sun that each place sees over the ground between it and the Sun.

    Follows the sunlight back: at each step the ray must pass above the highest ground there.
    """
    toward = sun - high[:, None] * up
    toward /= np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-5)
    steps = 7 if quick else 30
    slant = high / np.sqrt(np.maximum(1 - high * high, 1e-6))
    lat, lon = np.degrees(np.arcsin(np.clip(up[:, 2], -1, 1))), np.degrees(np.arctan2(up[:, 1], up[:, 0]))
    per = PER_DEGREE / 2**level
    # the way over the ground: straight ahead, bent as a great circle bends on the map
    flat = np.sqrt(np.maximum(1 - up[:, 2] ** 2, 1e-3))
    ahead_n = toward[:, 2] / flat
    ahead_e = (up[:, 0] * toward[:, 1] - up[:, 1] * toward[:, 0]) / flat
    bend = up[:, 2] / flat
    n1, n2 = np.degrees(ahead_n), np.degrees(-0.5 * bend * ahead_e**2)
    e1, e2 = np.degrees(ahead_e / flat), np.degrees(ahead_e * ahead_n * bend / flat)
    metres = lambda a: a.astype("f4")  # noqa: E731
    if patch is None:
        m = relief.height[level]
        here = _between(m, _corners((90 - lat) * per - 0.5, (lon - WEST) * per - 0.5, m.shape), metres) / RADIUS_M
    else:
        per = PER_DEGREE * 2
        here = _between(patch.height, _corners((90 - lat) * per - 0.5 - patch.top, (lon - WEST) * per - 0.5 - patch.left, patch.height.shape), metres) / RADIUS_M
    least = np.full(len(up), 1.0, "f4")
    first, last = math.radians(1.3 / per), math.sqrt(2 * HIGH)
    far = first * (last / first) ** (np.arange(steps) / (steps - 1))
    on = np.arange(len(up))
    for k, d in enumerate(float(q) for q in far):
        # beyond this the ray is above every mountain, and a place in full shadow stays there
        keep = (d * slant[on] + d * d / 2 < HIGH) & (least[on] > -SUN_SOFT)
        on = on[keep]
        if len(on) == 0:
            break
        wide = d - float(far[k - 1]) if k else first
        want = max(level, min(len(relief.highest) - 1, round(math.log2(max(math.degrees(wide) * PER_DEGREE * 0.6, 1)))))
        m, scale, top, left = relief.highest[want], PER_DEGREE / 2**want, 0, 0
        if patch is not None and math.degrees(wide) * per < 1.5:
            m, scale, top, left = patch.height, per, patch.top, patch.left
        row, col = lat[on] + d * (n1[on] + d * n2[on]), lon[on] + d * (e1[on] + d * e2[on])
        row, col = (90 - row) * scale - 0.5 - top, (col - WEST) * scale - 0.5 - left
        ground = (_nearest(m, row, col) if quick else _between(m, _corners(row, col, m.shape), metres)) / RADIUS_M
        least[on] = np.minimum(least[on], (here[on] - ground) / d + slant[on] + d / 2)
    k = np.clip((least + SUN_SOFT) / (2 * SUN_SOFT), 0, 1)
    return k * k * (3 - 2 * k)


def level_of(radius: float, quick: bool = False) -> int:
    """Which of the maps fits a Moon of this size: at least as fine as the picture, or about so for a quick one."""
    return min(max(round(math.log2(max(math.degrees(1 / radius) * PER_DEGREE, 1)) - (0.0 if quick else 0.5)), 0), 3)


def in_view(light: Light, view: View, wide: int, tall: int) -> tuple[float, float, float, float] | None:
    """(south, north, west, east) of what the picture shows, with room for shadows from beside it."""
    spots = []
    for px in np.linspace(0, wide, 25):
        for py in np.linspace(0, tall, 25):
            x, y = view.to_disc(float(px), float(py), wide, tall)
            r = math.hypot(x, y)
            if r > 1.1:
                continue
            k = min(1, 0.9995 / r) if r else 1
            spots.append(on_moon(x * k, y * k, light))
    spots = [s for s in spots if s is not None]
    if not spots:
        return None
    lat, lon = [s[0] for s in spots], [s[1] for s in spots]
    south, north = min(lat) - 1.5, max(lat) + 1.5
    if max(abs(south), abs(north)) > 84:  # around a pole every longitude is near
        return south, north, -100, 100
    more = 1.5 / math.cos(math.radians(max(abs(south), abs(north))))
    return south, north, min(lon) - more, max(lon) + more


def _paint(relief: Relief, light: Light, radius: float, x: np.ndarray, y: np.ndarray, r: np.ndarray, quick: bool, patch: Patch | None) -> np.ndarray:
    """One number for each place on the disc: red, green, blue and cover."""
    cover = np.clip((1 - r) * radius + 0.5, 0, 1)
    k = np.minimum(1, (1 - 0.35 / radius) / np.maximum(r, 1e-6))
    x, y = x * k, y * k
    z = np.sqrt(np.maximum(1 - x * x - y * y, 0))
    # to directions fixed on the Moon
    s, co = math.sin(math.radians(light.lat)), math.cos(math.radians(light.lat))
    north, front = y * co + z * s, z * co - y * s
    sl, cl = math.sin(math.radians(light.lon)), math.cos(math.radians(light.lon))
    up = np.stack([front * cl - x * sl, front * sl + x * cl, north], axis=1)
    flat = np.sqrt(np.maximum(1 - north * north, 1e-6))
    lat, lon = np.degrees(np.arcsin(np.clip(north, -1, 1))), np.degrees(np.arctan2(up[:, 1], up[:, 0]))
    # the map that is about as fine as the picture
    level = max(level_of(radius, quick), relief.finest)
    per = PER_DEGREE / 2**level
    row, col = (90 - lat) * per - 0.5, (lon - WEST) * per - 0.5
    slopes = lambda q: SLOPE[q.view("u1").reshape(-1, 2)]  # noqa: E731
    if quick:
        albedo, east_up = SHADE[_nearest(relief.colour[level], row, col).view("u1").reshape(-1, 4)[:, :3]], slopes(_nearest(relief.slope[level], row, col))
    else:
        corners = _corners(row, col, relief.colour[level].shape)
        albedo, east_up = (_between(relief.colour[level], corners, _colours) / 255) ** CONTRAST, None
        if patch is None:
            east_up = _between(relief.slope[level], corners, slopes)
        else:
            row, col = (90 - lat) * PER_DEGREE * 2 - 0.5 - patch.top, (lon - WEST) * PER_DEGREE * 2 - 0.5 - patch.left
            east_up = _between(patch.slope, _corners(row, col, patch.slope.shape), slopes)
    e, n = east_up[:, 0], east_up[:, 1]
    long = 1 / np.sqrt(1 + e * e + n * n)
    sun, eye = _direction(light.sun_lon, light.sun_lat), _direction(light.lon, light.lat)

    def lean(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cosine to the ground, level and as it slopes."""
        level_ground = up @ v
        to_east = (up[:, 0] * v[1] - up[:, 1] * v[0]) / flat
        to_north = (v[2] - level_ground * north) / flat
        return level_ground, (level_ground - e * to_east - n * to_north) * long

    high, day = lean(sun)
    facing, seen = lean(eye)
    # a slope that leans away from us at the edge is hidden behind another: what we see there is taken as level
    away = seen < 0.06
    day, seen = np.maximum(np.where(away, high, day), 0), np.where(away, np.maximum(facing, 0.02), seen)
    band = np.flatnonzero((day > 0) & (high < 0.5) & (high > -math.sqrt(2 * HIGH)))
    day[high <= -math.sqrt(2 * HIGH)] = 0
    if len(band):
        day[band] *= _shadows(relief, up[band], high[band], sun, max(level, 1) if quick else level, quick, patch)
    # with the Sun behind us no shadow can be seen, but near the edge the ball drawn here is smoother than the real ground
    phase = math.degrees(math.acos(min(max(float(sun @ eye), -1), 1)))
    if phase < 30:
        k = np.clip(np.maximum(1.6 - 4 * facing, (12 - phase) / 6), 0, 1) * (1 - max(phase - 5, 0) / 25)
        day += (np.maximum(np.minimum(facing, high), 0) - day) * k
    # dust sends light back much as McEwen's lunar-Lambert law says: a full Moon is as bright at its edge as in the middle
    part = min(max(1 - phase / 150, 0.0), 1.0)
    shine = part * 2 * day / (day + seen + 1e-4) + (1 - part) * day
    gain = 1.12 + 0.55 * min(phase, 120) / 120  # a camera and the eye open up when less of it is lit
    lit = albedo * (np.minimum(shine, 1.35) * gain + NIGHT)[:, None]
    if light.shadow:
        lit = lit * _eclipsed(x, y, light.shadow)
    # bright parts are rounded off instead of cut
    lit = np.where(lit > 0.7, 0.7 + 0.3 * np.tanh((lit - 0.7) / 0.3), lit)
    colour = (lit ** (1 / 2.2) * (cover[:, None] * 255) + 0.5).astype("u4")
    return colour[:, 0] | colour[:, 1] << 8 | colour[:, 2] << 16 | (cover * 255 + 0.5).astype("u4") << 24


def render(relief: Relief, light: Light, view: View, wide: int, tall: int, quick: bool = False, patch: Patch | None = None) -> np.ndarray:
    """Rows x columns x (red, green, blue, cover), colours already times cover."""
    a, b, c, d = view.matrix()
    px, py = (np.arange(wide, dtype="f4") + 0.5 - wide / 2) / view.radius, (np.arange(tall, dtype="f4") + 0.5 - tall / 2) / view.radius
    x = (view.x + a * px[None, :] + c * py[:, None]).ravel()
    y = (view.y + b * px[None, :] + d * py[:, None]).ravel()
    far = x * x + y * y
    edge = 1 + 1 / view.radius
    at = np.flatnonzero(far < edge * edge)
    out = np.zeros(wide * tall, "u4")
    if len(at) == 0:
        return out.view("u1").reshape(tall, wide, 4)
    x, y, far = x[at], y[at], far[at]

    def piece(i: int) -> None:
        on = slice(i, i + PIECE)
        out[at[on]] = _paint(relief, light, view.radius, x[on], y[on], np.sqrt(far[on]), quick, patch)

    list(_HANDS.map(piece, range(0, len(at), PIECE)))
    return out.view("u1").reshape(tall, wide, 4)


def _eclipsed(x: np.ndarray, y: np.ndarray, shadow: tuple[float, float, float, float]) -> np.ndarray:
    """What the Earth's shadow leaves of the light. The dark red is only typical: its real shade depends on the air of that day."""
    sx, sy, dark, half = shadow
    r = np.hypot(x - sx, y - sy)
    k = np.clip((r - dark) / (half - dark), 0, 1)
    bright = np.clip((r - dark) / 0.05, 0, 1) * (0.3 + 0.7 * k**0.6)
    deep = np.clip(r / dark, 0, 1) ** 3
    red = np.stack([0.05 + 0.16 * deep, 0.012 + 0.055 * deep, 0.006 + 0.035 * deep], axis=1)
    return np.maximum(bright[:, None], red).astype("f4")
