"""Finds out how the Moon lies in the user's own photo, so that names can be written on it.

First the round edge, or a part of it. Then the picture is turned, and mirrored, until its bright and dark ground agrees with NASA's map.
Last, many small pieces of it are matched with the map one by one. They say how the Moon is tilted towards the camera (libration),
so neither the date nor the place on the Earth is needed. The photo is only read.

Where the Sun stood is read from the shadows: NASA's heights are lit from many sides until they look like the photo. Then the length
of a single shadow in the photo gives the height of what throws it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from . import moon, places
from .drawing import Light, View, on_disc, on_moon, render
from .relief import PER_DEGREE, RADIUS_M, WEST, Relief

SMALL = 120  # pixels across the disc for the first look
LEAST_RADIUS = 60.0  # pixels: a smaller Moon shows nothing worth a name
TILT = 9.0  # degrees: the Moon never tilts further towards us
PIECES = 26  # along the longer side of the picture
LEAST_PIECES = 25
FIXED, GENTLE, FREE = "fixed", "gentle", "free"  # how the tilt may change while matching
# radius, or the longer side of a close-up, in pixels; how far a piece may be from its place; the tilt
ROUNDS = ((300, 450, 0.12, FIXED), (420, 560, 0.08, GENTLE), (900, 900, 0.03, FREE))
GUESSES = 5  # ways to turn the picture that are tried
UNLIKE = "The ground in this photo could not be matched with the map of the Moon."
BLURS = (0.7, 1.1, 1.6, 2.2, 3.0)  # pixels
SUN_ERROR = 1.0  # degrees: how well the shadows of the whole photo tell where the Sun stood
LOW, HIGH = 2.5, 12.0  # degrees of the Sun between which a shadow is measured
DARK = 0.36  # a shadow that is brighter than this share of the ground beside it is blurred or half lit, and tells nothing
WIDE = 10.0  # pixels, the shortest shadow that is measured


class NoMoon(ValueError):
    """The message is for the user."""


@dataclass(frozen=True, slots=True)
class Fit:
    """Pixels are those of the photo, x to the right and y down."""

    x: float  # middle of the disc
    y: float
    radius: float
    turn: float  # degrees by which the Moon's north leans to the left
    mirrored: bool
    light: Light  # tilt, and where the Sun stood as far as the picture tells
    pieces: int = 0  # that agree with the map
    miss: float = math.nan  # typical distance between a piece and its place on the map, pixels
    agrees: float = 0.0  # likeness of the first look, 1: the same
    sun_sure: bool = False  # whether there were shadows enough to tell where the Sun stood

    def view(self) -> View:
        return View(0.0, 0.0, self.radius, self.turn, -1 if self.mirrored else 1, 1)

    def to_picture(self, lat: float, lon: float) -> tuple[float, float, float]:
        """(x, y, 1 in the middle of the disc and below 0 on the far side)"""
        a, b, z = on_disc(lat, lon, self.light)
        px, py = self.view().to_screen(a, b, 0, 0)
        return self.x + px, self.y + py, z

    def to_moon(self, px: float, py: float) -> tuple[float, float] | None:
        return on_moon(*self.view().to_disc(px - self.x, py - self.y, 0, 0), self.light)

    def seen(self, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The same as ``to_picture`` for many directions fixed on the Moon."""
        a, b, m = math.radians(self.light.lon), math.radians(self.light.lat), self.view().matrix()
        x = up[..., 1] * math.cos(a) - up[..., 0] * math.sin(a)
        z = up[..., 0] * math.cos(a) + up[..., 1] * math.sin(a)
        y = up[..., 2] * math.cos(b) - z * math.sin(b)
        return self.x + self.radius * (m[0] * x + m[1] * y), self.y + self.radius * (m[2] * x + m[3] * y)


@dataclass(frozen=True, slots=True)
class Shadow:
    """The shadow that the rim of a crater throws into it."""

    place: places.Place
    metres: float  # the rim over the ground where the shadow ends, from the length of the shadow in the photo
    error: float  # metres
    map_metres: float  # the same between the same two places in NASA's heights
    sun: float  # degrees over the horizon where the shadow ends
    pixels: float  # its length in the photo
    start: tuple[float, float]  # in the photo
    end: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Moment:
    jd: float
    tilt_off: float  # degrees between the tilt in the photo and the one calculated
    sun_off: float

    @property
    def fits(self) -> bool:
        return self.tilt_off < 2.0 and self.sun_off < 5.0


def grey(picture: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(np.asarray(picture, np.float32))
    return a.mean(axis=2) if a.ndim == 3 else a


def edge(a: np.ndarray) -> list[tuple[float, float, float]]:
    """Circles (x, y, radius) that the bright edge may lie on, the best first. The line between day and night is no circle and fades slowly."""
    from scipy import ndimage

    step = max(1, round(max(a.shape) / 900))
    small = ndimage.gaussian_filter(ndimage.uniform_filter(a, step)[::step, ::step] if step > 1 else a, 1.0)
    low, high = float(np.percentile(small, 0.5)), float(np.percentile(small, 99))
    if high <= low:
        raise NoMoon("There is nothing bright in this picture.")
    out = []
    h, w = small.shape
    for limit in (0.25, 0.12, 0.06):
        marks, n = ndimage.label(small > low + limit * (high - low))
        if not n:
            continue
        sizes = np.bincount(marks.ravel())
        sizes[0] = 0
        blob = ndimage.binary_fill_holes(marks == sizes.argmax())
        rim = blob & ~ndimage.binary_erosion(blob, border_value=1)
        ry, rx = np.nonzero(rim)
        inside = (rx > 3) & (rx < w - 4) & (ry > 3) & (ry < h - 4)
        gy, gx = ndimage.sobel(small, 0), ndimage.sobel(small, 1)
        steep = np.hypot(gx, gy)[ry, rx]
        rx, ry, steep = rx[inside], ry[inside], steep[inside]
        if len(rx) < 60:
            continue
        keep = steep > 0.35 * np.percentile(steep, 90)
        x, y = rx[keep].astype(float), ry[keep].astype(float)
        if (c := _circle(x, y)) is not None:
            out.append((c[3], c[0] * step + (step - 1) / 2, c[1] * step + (step - 1) / 2, c[2] * step))
    if not out:
        raise NoMoon("The round edge of the Moon was not found. Some of it has to be in the photo.")
    apart: list[tuple[float, float, float]] = []
    for _, x0, y0, r in sorted(out, reverse=True):
        if all(math.hypot(x0 - q[0], y0 - q[1]) + abs(r - q[2]) > 0.02 * r for q in apart):
            apart.append((x0, y0, r))
    return apart


def _circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, int] | None:
    """The circle through most of the points: three far apart are tried many times."""
    rng = np.random.default_rng(1)
    n, best, most = len(x), None, 0
    if n < 40:
        return None
    for i, j, k in rng.integers(0, n, (1500, 3)):
        d = 2 * (x[i] * (y[j] - y[k]) + x[j] * (y[k] - y[i]) + x[k] * (y[i] - y[j]))
        if abs(d) < 200:
            continue
        s = x[[i, j, k]] ** 2 + y[[i, j, k]] ** 2
        a = (s[0] * (y[j] - y[k]) + s[1] * (y[k] - y[i]) + s[2] * (y[i] - y[j])) / d
        b = (s[0] * (x[k] - x[j]) + s[1] * (x[i] - x[k]) + s[2] * (x[j] - x[i])) / d
        r = math.hypot(x[i] - a, y[i] - b)
        if not 20 < r < 6000:
            continue
        on = np.abs(np.hypot(x - a, y - b) - r) < 1.5
        if on.sum() > most:
            best, most = on, int(on.sum())
    if best is None or most < 40:
        return None
    for _ in range(3):
        m = np.column_stack([2 * x[best], 2 * y[best], np.ones(best.sum())])
        a, b, c = np.linalg.lstsq(m, x[best] ** 2 + y[best] ** 2, rcond=None)[0]
        r = math.sqrt(max(c + a * a + b * b, 1e-9))
        best = np.abs(np.hypot(x - a, y - b) - r) < 1.5
        if best.sum() < 40:
            return None
    return float(a), float(b), r, int(best.sum())


def _flat(a: np.ndarray, known: np.ndarray, wide: float) -> np.ndarray:
    """Only the pattern of the ground: brightness divided by that of the surroundings."""
    from scipy import ndimage

    k = known.astype(np.float32)
    level = ndimage.gaussian_filter(a * k, wide) / np.maximum(ndimage.gaussian_filter(k, wide), 1e-3)
    return np.where(known, a / np.maximum(level, 1e-6) - 1, 0)


def _drawn(ground: Relief, light: Light, view: View, w: int, h: int, quick: bool = False) -> np.ndarray:
    """Brightness as a camera without a tone curve would show it, nearly."""
    return (render(ground, light, view, w, h, quick)[..., 1].astype(np.float32) / 255) ** 1.6


def _first_look(a: np.ndarray, circle: tuple[float, float, float], ground: Relief) -> list[Fit]:
    """The few likeliest ways the picture can be turned, the best first."""
    from scipy import ndimage

    x0, y0, r = circle
    n, half = SMALL, SMALL / 2
    at = (np.arange(n) + 0.5 - half) / half
    u, v = np.meshgrid(at, at)
    soft = ndimage.gaussian_filter(a, max(0.4 * r / half, 0.3))
    photo = ndimage.map_coordinates(soft, [y0 + v * r, x0 + u * r], order=1, cval=-1)
    out = np.hypot(u, v) < 0.93
    lit = float(np.percentile(photo[out & (photo >= 0)], 90)) if (out & (photo >= 0)).any() else 0
    known = out & (photo > 0.12 * lit)
    if known.sum() < 0.08 * out.sum():
        raise NoMoon("Too little of the Moon is in this photo to recognise it.")
    p = _flat(photo, known, 0.22 * half)
    full = Light(0.0, 0.0, 0.0, 0.0)
    the_map = _drawn(ground, full, View(radius=half), n, n, True)
    m = _flat(the_map, out, 0.22 * half)
    pn = p[known] - p[known].mean()
    pn /= np.linalg.norm(pn) or 1
    found = []
    for mirrored in (False, True):
        base = m[:, ::-1] if mirrored else m
        for turn in np.arange(0, 360, 3.0):
            q = ndimage.rotate(base, turn, reshape=False, order=1)[known]
            q = q - q.mean()
            found.append((float(pn @ q / (np.linalg.norm(q) or 1)), float(turn), mirrored))
    best: list[tuple[float, float, bool]] = []
    for f in sorted(found, reverse=True):
        if all(f[2] != b[2] or abs((f[1] - b[1] + 180) % 360 - 180) > 20 for b in best):
            best.append(f)
        if len(best) == GUESSES:
            break
    return [Fit(x0, y0, r, -turn % 360 if mirrored else turn, mirrored, full, agrees=score) for score, turn, mirrored in best]


def _sunlight(small: np.ndarray, fit: Fit, ground: Relief, k: float) -> tuple[Light, float]:
    """Where the Sun stood, by trying: (light, likeness of the brightness)."""
    h, w = small.shape
    view = replace(fit.view(), radius=fit.radius * k)
    mid = view.to_disc(w / 2 - (fit.x + 0.5) * k, h / 2 - (fit.y + 0.5) * k, 0, 0)
    view = replace(view, x=mid[0], y=mid[1])
    rows, cols = np.mgrid[0:h, 0:w]
    on = np.hypot(cols + 0.5 - (fit.x + 0.5) * k, rows + 0.5 - (fit.y + 0.5) * k) < 0.97 * fit.radius * k
    p = np.sqrt(np.maximum(small[on], 0))
    p = p - p.mean()
    p /= np.linalg.norm(p) or 1

    def like(lon: float) -> float:
        q = np.sqrt(_drawn(ground, replace(fit.light, sun_lon=lon), view, w, h, True)[on])
        q = q - q.mean()
        return float(p @ q / (np.linalg.norm(q) or 1))

    lons = [fit.light.lon + d for d in range(-160, 161, 20)]
    scores = [like(v) for v in lons]
    best, step = lons[int(np.argmax(scores))], 10.0
    top = max(scores)
    while step >= 0.6:
        for v in (best - step, best + step):
            if (s := like(v)) > top:
                best, top = v, s
        step /= 2
    return replace(fit.light, sun_lon=(best + 180) % 360 - 180), top


def _pieces(photo: np.ndarray, drawn: np.ndarray, reach: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(places in the drawing, places in the photo) of pieces that look alike, from the best fitting shift of each."""
    h, w = photo.shape
    gap = max(size, round(max(h, w) / PIECES))
    here, there = [], []
    for y in range(reach + size, h - reach - size, gap):
        for x in range(reach + size, w - reach - size, gap):
            t = drawn[y - size : y + size + 1, x - size : x + size + 1]
            if not np.isfinite(t).all() or t.std() < 0.02:
                continue
            area = photo[y - size - reach : y + size + reach + 1, x - size - reach : x + size + reach + 1]
            if not np.isfinite(area).all():
                continue
            c = _likeness(area, t)
            j = int(c.argmax())
            r, q = divmod(j, c.shape[1])
            if c[r, q] < 0.55 or not (0 < r < c.shape[0] - 1 and 0 < q < c.shape[1] - 1):
                continue
            dy = _top(c[r - 1, q], c[r, q], c[r + 1, q])
            dx = _top(c[r, q - 1], c[r, q], c[r, q + 1])
            here.append((x, y))
            there.append((x + q - reach + dx, y + r - reach + dy))
    return np.array(here, float).reshape(-1, 2), np.array(there, float).reshape(-1, 2)


def _top(a: float, b: float, c: float) -> float:
    d = a - 2 * b + c
    return float(np.clip((a - c) / (2 * d), -0.5, 0.5)) if d < 0 else 0.0


def _likeness(area: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Normalised correlation of a piece with every place in an area."""
    from scipy.signal import fftconvolve

    t = t - t.mean()
    ones = np.ones_like(t)
    n = t.size
    s1 = fftconvolve(area, ones, "valid")
    s2 = fftconvolve(area * area, ones, "valid")
    spread = np.sqrt(np.maximum(s2 - s1 * s1 / n, 1e-9 * n))
    return fftconvolve(area, t[::-1, ::-1], "valid") / (spread * np.linalg.norm(t))


def _solve(places: np.ndarray, seen: np.ndarray, fit: Fit, tilt: str) -> tuple[Fit, np.ndarray]:
    """``places``: directions fixed on the Moon, ``seen``: where they are in the photo. Returns the misses too."""
    from scipy.optimize import least_squares

    def put(q: np.ndarray) -> Fit:
        light = replace(fit.light, lon=float(q[4]), lat=float(q[5])) if tilt != FIXED else fit.light
        return replace(fit, x=float(q[0]), y=float(q[1]), radius=float(q[2]), turn=float(q[3]), light=light)

    lat, lon = np.radians(places[:, 0]), np.radians(places[:, 1])

    def misses(q: np.ndarray) -> np.ndarray:
        f = put(q)
        b, c = math.radians(f.light.lat), lon - math.radians(f.light.lon)
        x, y, z = np.cos(lat) * np.sin(c), np.sin(lat), np.cos(lat) * np.cos(c)
        y = y * math.cos(b) - z * math.sin(b)
        m = f.view().matrix()
        return np.concatenate([f.x + f.radius * (m[0] * x + m[1] * y) - seen[:, 0], f.y + f.radius * (m[2] * x + m[3] * y) - seen[:, 1]])

    start = [fit.x, fit.y, fit.radius, fit.turn] + ([fit.light.lon, fit.light.lat] if tilt != FIXED else [])
    soft = max(0.002 * fit.radius, 0.7)
    pull = soft * math.sqrt(2 * len(places)) / 6 if tilt == GENTLE else 0.0  # the Moon is seldom tilted by more than 6 degrees

    def pulled(q: np.ndarray) -> np.ndarray:
        return np.concatenate([misses(q), pull * q[4:]]) if pull else misses(q)

    got = least_squares(pulled, start, loss="soft_l1", f_scale=soft, x_scale=[1, 1, 1, 0.1] + ([0.1, 0.1] if tilt != FIXED else []))
    n = len(places)
    miss = misses(got.x)
    out = put(got.x)
    return replace(out, turn=out.turn % 360), np.hypot(miss[:n], miss[n:])


def _window(fit: Fit, k: float, w: int, h: int) -> View:
    """What a copy of the photo shows that is k times as large."""
    v = replace(fit.view(), radius=fit.radius * k)
    x, y = v.to_disc(w / 2 - (fit.x + 0.5) * k, h / 2 - (fit.y + 0.5) * k, 0, 0)
    return replace(v, x=x, y=y)


def _smaller(a: np.ndarray, k: float) -> np.ndarray:
    from scipy import ndimage

    return ndimage.zoom(ndimage.gaussian_filter(a, 0.45 / k), k, order=1, grid_mode=True, mode="nearest") if k < 1 else ndimage.zoom(a, k, order=3, grid_mode=True, mode="nearest") if k > 1.2 else a


def _match(a: np.ndarray, fit: Fit, ground: Relief, size_of_disc: float, side: float, share: float, tilt: str) -> Fit:
    """One round of matching. ``side``: longer side of a close-up; ``share``: how far a piece may be from its place."""
    small = _smaller(a, min(3.0, max(size_of_disc / fit.radius, side / max(a.shape))))
    h, w = small.shape
    k = w / a.shape[1]
    if tilt != FREE:
        thin = max(1, max(small.shape) // 200)
        fit = replace(fit, light=_sunlight(small[::thin, ::thin], fit, ground, k / thin)[0])
    drawn = _drawn(ground, fit.light, _window(fit, k, w, h), w, h)
    rows, cols = np.mgrid[0:h, 0:w]
    on = np.hypot(cols + 0.5 - (fit.x + 0.5) * k, rows + 0.5 - (fit.y + 0.5) * k) < 0.985 * fit.radius * k
    if not on.any():
        raise NoMoon(UNLIKE)
    scale = min(fit.radius * k, side)
    both = on & (drawn > 0.03 * np.percentile(drawn[on], 95)) & (small > 0.03 * np.percentile(small[on], 95))
    p, d = (np.where(both, _flat(q, both, 0.05 * scale), np.nan) for q in (small, drawn))
    here, there = _pieces(p, d, max(4, round(share * scale)), max(8, round(0.045 * scale)))
    if len(here) < LEAST_PIECES:
        raise NoMoon(UNLIKE)
    on_map = [fit.to_moon((x + 0.5) / k - 0.5, (y + 0.5) / k - 0.5) for x, y in here]
    ok = np.array([m is not None for m in on_map])
    at, seen = np.array([m for m in on_map if m is not None]), (there[ok] + 0.5) / k - 0.5
    new, miss = _solve(at, seen, fit, tilt)
    good = miss < max(3 * float(np.median(miss)), 1.5 / k)
    if good.sum() < max(LEAST_PIECES, 0.6 * len(here)):
        raise NoMoon(UNLIKE)
    new, miss = _solve(at[good], seen[good], fit, tilt)
    return replace(new, pieces=int(good.sum()), miss=float(np.median(miss)))


def _reasonable(fit: Fit, miss: float) -> bool:
    return abs(fit.light.lat) <= TILT and abs(fit.light.lon) <= TILT and fit.miss <= miss * fit.radius


def find(picture: np.ndarray, ground: Relief, tell: Callable[[str], None] = lambda _t: None) -> Fit:
    """How the Moon lies in the photo. Raises NoMoon with the reason if that cannot be told."""
    whole = grey(picture)
    looks, why = [], "The Moon is too small in this photo to put names on it."
    for c in edge(whole):
        if c[2] >= LEAST_RADIUS:
            try:
                looks += _first_look(whole, c, ground)
            except NoMoon as exc:
                why = str(exc)
    if not looks:
        raise NoMoon(why)
    for guess in sorted(looks, key=lambda f: -f.agrees)[:GUESSES]:
        reach = 1.12 * guess.radius  # only the part with the Moon in it
        left, top = max(0, int(guess.x - reach)), max(0, int(guess.y - reach))
        a = whole[top : max(top, int(guess.y + reach) + 1), left : max(left, int(guess.x + reach) + 1)]
        try:
            fit = replace(guess, x=guess.x - left, y=guess.y - top)
            for size_of_disc, side, share, tilt in ROUNDS:
                fit = _match(a, fit, ground, size_of_disc, side, share, tilt)
                tell(f"{guess.turn:.0f} {tilt}: radius {fit.radius:.1f} turn {fit.turn:.2f} tilt {fit.light.lon:.2f} {fit.light.lat:.2f} pieces {fit.pieces} miss {fit.miss:.2f}")
                if tilt != FREE and not _reasonable(fit, 0.03):
                    raise NoMoon(UNLIKE)
        except NoMoon:
            continue
        if _reasonable(fit, 0.006):
            return with_sun(whole, replace(fit, x=fit.x + left, y=fit.y + top), ground, tell)
    raise NoMoon(UNLIKE)


def _toward(lon: float, lat: float) -> np.ndarray:
    a, b = math.radians(lon), math.radians(lat)
    return np.array([math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), math.sin(b)])


def with_sun(picture: np.ndarray, fit: Fit, ground: Relief, tell: Callable[[str], None] = lambda _t: None) -> Fit:
    """Where the Sun stood, from the shadows. Only the longitude is looked for: the latitude is never more than 1.6 degrees."""
    from scipy import ndimage

    a = grey(picture)
    k = min(1.0, 700 / fit.radius)
    small = _smaller(a, k)
    h, w = small.shape
    k = w / a.shape[1]
    v = _window(fit, k, w, h)
    m = v.matrix()
    px, py = np.meshgrid((np.arange(w) + 0.5 - w / 2) / v.radius, (np.arange(h) + 0.5 - h / 2) / v.radius)
    x, y = v.x + m[0] * px + m[2] * py, v.y + m[1] * px + m[3] * py
    far = x * x + y * y
    z = np.sqrt(np.maximum(1 - far, 0))
    b, c = math.radians(fit.light.lat), math.radians(fit.light.lon)
    north, front = y * math.cos(b) + z * math.sin(b), z * math.cos(b) - y * math.sin(b)
    up = np.stack([front * math.cos(c) - x * math.sin(c), front * math.sin(c) + x * math.cos(c), north], axis=-1)

    def low_sun(lon: float) -> np.ndarray:
        high = np.degrees(np.arcsin(np.clip(up @ _toward(lon, fit.light.sun_lat), -1, 1)))
        return (far < 0.97) & (high > 5) & (high < 30)

    zone = low_sun(fit.light.sun_lon)
    if zone.sum() < 4000:
        return replace(fit, sun_sure=False)
    rows, cols = np.flatnonzero(zone.any(axis=1)), np.flatnonzero(zone.any(axis=0))
    edge_ = 40
    r0, r1, c0, c1 = max(rows[0] - edge_, 0), min(rows[-1] + edge_, h), max(cols[0] - edge_, 0), min(cols[-1] + edge_, w)
    part, zone = small[r0:r1, c0:c1], zone[r0:r1, c0:c1]
    tall, wide = part.shape
    middle = v.to_disc((c0 + c1) / 2, (r0 + r1) / 2, w, h)
    window = replace(v, x=middle[0], y=middle[1])

    def pattern(q: np.ndarray) -> np.ndarray:
        around = ndimage.uniform_filter(ndimage.uniform_filter(q, 41), 41)  # as good as a Gaussian here, and many times faster
        g = (q / np.maximum(around, 1e-4 * float(q.max() or 1)))[zone]
        return (g - g.mean()) / (g.std() or 1)

    mine = pattern(np.maximum(part, 0))
    tried: dict[float, list[float]] = {}

    def like(lon: float, blur: int | None = None) -> float:
        """With the blur that fits best, unless one is given: a blurred photo has weaker shadows, as if the Sun were higher."""
        if lon not in tried:
            q = _drawn(ground, replace(fit.light, sun_lon=lon), window, wide, tall)
            tried[lon] = [float((pattern(ndimage.gaussian_filter(q, s)) * mine).mean()) for s in BLURS]
        return max(tried[lon]) if blur is None else tried[lon][blur]

    best = fit.light.sun_lon
    for step in (4.0, 2.0):
        for _ in range(6):
            side = max((best - step, best, best + step), key=like)
            if side == best:
                break
            best = side
    mid = like(best)
    blur = tried[best].index(mid)
    low, high = like(best - 2, blur), like(best + 2, blur)
    bend = low - 2 * mid + high
    top = best + float(np.clip((low - high) / bend, -2, 2)) if bend < 0 else best
    tell(f"sun {top:.2f} likeness {mid:.3f} bend {bend:.4f} blur {BLURS[blur]}")
    if mid < 0.55 or bend > -0.004:
        return replace(fit, sun_sure=False)
    return replace(fit, light=replace(fit.light, sun_lon=(top + 180) % 360 - 180), sun_sure=True)


def moment(fit: Fit, low: float, high: float, site: moon.Site | None = None) -> Moment:
    """When between two times (JD, UTC) the Moon looked most like this."""
    t = np.arange(low, high + 1e-6, 0.5 / 24)
    s = moon.stand(t, site)
    tilt = np.hypot(s.lon - fit.light.lon, s.lat - fit.light.lat)
    sun = np.abs((s.sun_lon - fit.light.sun_lon + 180) % 360 - 180) if fit.sun_sure else np.zeros(len(t))
    i = int((tilt + sun / 2).argmin())
    return Moment(float(t[i]), float(tilt[i]), float(sun[i]))


def sun_latitude(jd: float) -> float:
    return float(moon.stand(jd).sun_lat[0])


# ---- heights -------------------------------------------------------------------------------------------------
def height_from(shadow: float, sun: float) -> float:
    """Metres, from the length of a shadow as an angle at the middle of the Moon and the Sun's height at its end, both in radians."""
    return (math.cos(sun) / math.cos(sun + shadow) - 1) * RADIUS_M


def _along(a: np.ndarray, night: float, fit: Fit, sun: np.ndarray, heights: np.ndarray, per: float, middle: np.ndarray, reach: float) -> tuple[float, ...] | None:
    """One line through a crater, away from the Sun."""
    from scipy import ndimage

    away = -(sun - (sun @ middle) * middle)
    away /= np.linalg.norm(away)
    d = np.linspace(-1.5 * reach, 1.3 * reach, 281)
    p = np.cos(d)[:, None] * middle + np.sin(d)[:, None] * away
    x, y = fit.seen(p)
    if x.min() < 2 or y.min() < 2 or x.max() > a.shape[1] - 3 or y.max() > a.shape[0] - 3:
        return None
    b = ndimage.map_coordinates(a, [y, x], order=1) - night
    i = 60 + int(b[60:200].argmin())
    before, behind, dark = float(b[max(0, i - 70) : i].max()), float(b[i : i + 110].max()), float(b[i])
    if min(before, behind) <= 0 or dark > DARK * min(before, behind):
        return None
    first = last = i  # its ends are where the light is half way between shadow and ground
    while first > 0 and b[first] < (dark + before) / 2:
        first -= 1
    while last < len(d) - 1 and b[last] < (dark + behind) / 2:
        last += 1
    if first == 0 or last == len(d) - 1:
        return None
    high = math.asin(min(max(float(p[last] @ sun), -1), 1))
    lat, lon = np.degrees(np.arcsin(np.clip(p[:, 2], -1, 1))), np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    z = ndimage.map_coordinates(heights, [(90 - lat) * per - 0.5, (lon - WEST) * per - 0.5], order=1, output=np.float32)
    return (height_from(float(d[last] - d[first]), high), float(z[max(0, first - 25) : first + 26].max() - z[last]), math.degrees(high),
            math.hypot(x[last] - x[first], y[last] - y[first]), float(x[first]), float(y[first]), float(x[last]), float(y[last]))  # fmt: skip


def shadows(picture: np.ndarray, fit: Fit, ground: Relief) -> list[Shadow]:
    """Of every crater whose shadow is long and dark enough in the photo, the longest first. Empty when it is not known where the Sun stood."""
    if not fit.sun_sure:
        return []
    from scipy import ndimage

    a = ndimage.gaussian_filter(grey(picture), 0.6)
    sun = _toward(fit.light.sun_lon, fit.light.sun_lat)
    vectors, size = places.table()
    x, y = fit.seen(vectors)
    high, near = np.degrees(np.arcsin(np.clip(vectors @ sun, -1, 1))), vectors @ _toward(fit.light.lon, fit.light.lat)
    pixels = size / RADIUS_M * 1000 * fit.radius
    use = (high > LOW) & (high < HIGH) & (near > 0.2) & (pixels > 2 * WIDE) & (size < 115) & (x > 0) & (y > 0) & (x < a.shape[1]) & (y < a.shape[0])
    night = float(np.percentile(a, 0.5))  # what the camera gives without light
    level = ground.finest
    out = []
    for i in np.flatnonzero(use):
        place = places.places()[i]
        if place.kind not in (places.CRATER, places.SATELLITE):
            continue
        c, reach = vectors[i], size[i] / 2 * 1000 / RADIUS_M
        side = np.cross(c, sun)
        side /= np.linalg.norm(side)
        found = []
        for off in (-0.25, 0.0, 0.25):
            middle = c * math.cos(off * reach) + side * math.sin(off * reach)
            if (q := _along(a, night, fit, sun, ground.height[level], PER_DEGREE / 2**level, middle, reach)) is not None:
                found.append(q)
        if len(found) < 2:
            continue
        m = np.median(np.array(found), axis=0)
        if m[3] < WIDE or m[0] <= 0:
            continue
        spread = float(np.ptp([q[0] for q in found])) / 2
        error = math.hypot(m[0] * SUN_ERROR / m[2], m[0] * 1.5 / m[3], 0.08 * m[0], spread)
        shown = min(found, key=lambda q: abs(q[0] - m[0]))
        out.append(Shadow(place, float(m[0]), error, float(m[1]), float(m[2]), float(m[3]), (shown[4], shown[5]), (shown[6], shown[7])))
    return sorted(out, key=lambda s: -s.pixels)
