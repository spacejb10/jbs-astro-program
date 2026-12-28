"""NASA's picture and height map of the side of the Moon that can be seen from the Earth, ready for drawing. Sources: docs/CREDITS.md."""

from __future__ import annotations

import io
import threading
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).with_name("data")
PER_DEGREE = 8192 / 360
WEST = -100.019531  # longitude of the left edge
RADIUS_M = 1737400.0
STEEPEST = 1.2
# slopes are kept in one byte, finer near level ground, where a low Sun shows the smallest swells
SLOPE = (np.sign(np.arange(256) - 128.0) * ((np.arange(256) - 128.0) / 127) ** 2 * STEEPEST).astype("f4")
CREDIT = ("Moon: NASA's Scientific Visualization Studio, Ernie Wright; pictures by the Lunar Reconnaissance Orbiter (Arizona State University), "
          "heights by its laser altimeter LOLA (NASA Goddard).")  # fmt: skip


@dataclass(slots=True)
class Relief:
    """Each a list from fine to coarse, every one half as large as the one before. Rows from north to south.
    Those finer than ``finest`` may be empty."""

    colour: list[np.ndarray]  # red, green, blue and nothing, as one number
    slope: list[np.ndarray]  # towards east and north, see SLOPE, as one number
    height: list[np.ndarray]  # metres
    highest: list[np.ndarray]  # metres, the highest point within each
    finest: int = 0


def _half(a: np.ndarray) -> np.ndarray:
    """The mean of each four."""
    b = a.astype("i4") if a.dtype.kind == "i" else a.astype("u2")
    return ((b[0::2, 0::2] + b[1::2, 0::2] + b[0::2, 1::2] + b[1::2, 1::2] + 2) >> 2).astype(a.dtype)


def _highest(a: np.ndarray) -> np.ndarray:
    return np.maximum(np.maximum(a[0::2, 0::2], a[1::2, 0::2]), np.maximum(a[0::2, 1::2], a[1::2, 1::2]))


def _slopes(h: np.ndarray, per_degree: float, top: int = 0) -> np.ndarray:
    """``top``: the row of the whole map with which ``h`` begins."""
    rows, cols = h.shape
    step = np.radians(1 / per_degree) * RADIUS_M * 2  # metres over two points
    out = np.zeros((rows, cols, 2), "u1")
    lat = np.radians(90 - (np.arange(rows) + top + 0.5) / per_degree)
    for a in range(0, rows, 512):  # a strip at a time keeps the memory low
        b = min(a + 512, rows)
        up = h[max(a - 1, 0) : b + 1].astype("f4")
        up = np.concatenate([up[:1]] * (a == 0) + [up] + [up[-1:]] * (b == rows))
        north = (up[:-2] - up[2:]) / step
        east = np.zeros_like(north)
        east[:, 1:-1] = (up[1:-1, 2:] - up[1:-1, :-2]) / (step * np.maximum(np.cos(lat[a:b]), 0.02))[:, None]
        for k, s in enumerate((east, north)):
            out[a:b, :, k] = np.rint(np.sign(s) * np.sqrt(np.minimum(np.abs(s) / STEEPEST, 1)) * 127 + 128)
    return out


_lock, _lock_first = threading.Lock(), threading.Lock()
_kept: Relief | None = None
_coarse: Relief | None = None

TILE, RIM = 512, 4  # as packed by tools/pack_moon.py
ROWS, COLS = 8192, 9104  # of the finer heights
LEVELS = 4
FIRST = 2  # the level that is quick to open


def _tile(z: zipfile.ZipFile, row: int, col: int, coarser: int = 0) -> np.ndarray:
    """Metres. While one is opened the window stands still, but that is only some hundredths of a second."""
    from PIL import Image

    rim = RIM >> coarser
    with Image.open(io.BytesIO(z.read(f"{row}-{col}"))) as im:
        im.reduce = coarser  # the file holds the coarser ones inside
        return (np.asarray(im)[rim:-rim, rim:-rim].astype("i4") * 2 - 10000).astype("i2")


def load(finest: int = 0) -> Relief:
    from PIL import Image

    side, rows, cols = TILE >> finest, ROWS // 2, COLS // 2
    h = np.empty((rows >> finest, cols >> finest), "i2")
    with zipfile.ZipFile(FOLDER / "heights.zip") as z:
        for r in range(-(-rows // TILE)):
            for c in range(-(-cols // TILE)):
                t = _tile(z, r, c, finest)
                h[r * side : r * side + t.shape[0], c * side : c * side + t.shape[1]] = t
    with Image.open(FOLDER / "moon.jpg") as im:
        im.draft("RGB", (im.width >> finest, im.height >> finest))
        rgb = np.asarray(im.convert("RGBX"))
    colour, slope, height, highest = ([np.empty((0, 0))] * finest for _ in range(4))
    per = PER_DEGREE / 2**finest
    c, s, top = rgb, _slopes(h, per), h
    for level in range(finest, LEVELS):
        colour.append(np.ascontiguousarray(c).view("u4")[..., 0])
        slope.append(np.ascontiguousarray(s).view("u2")[..., 0])
        height.append(h)
        highest.append(top)
        if level < LEVELS - 1:
            c, h, top, per = _half(c), _half(h), _highest(top), per / 2
            s = _slopes(h, per)
    return Relief(colour, slope, height, highest, finest)


def first() -> Relief:
    """A coarse one within a fraction of a second, good for the whole Moon, until the rest is there. Kept: it takes only some 15 MB."""
    global _coarse
    if _kept is not None:
        return _kept
    with _lock_first:
        if _coarse is None:
            _coarse = load(FIRST)
        return _coarse




def get() -> Relief:
    """Loaded once; takes a second or two, so ask from a worker."""
    global _kept
    with _lock:
        if _kept is None:
            _kept = load()
        return _kept


def ready() -> bool:
    return _kept is not None


def forget() -> None:
    """Gives some 200 MB back while nobody looks at the Moon."""
    global _kept, _patch
    with _lock:
        _kept = None
    with _lock_patch:
        _patch = None
        _tiles.clear()


# ---- heights twice as fine, only where they are looked at ----------------------------------------------
MOST = 24_000_000  # points in one patch: more would take too much memory
KEEP = 64  # tiles, 0.5 MB each


@dataclass(slots=True)
class Patch:
    """A part of the map that has 2 x PER_DEGREE points a degree."""

    top: int
    left: int
    slope: np.ndarray
    height: np.ndarray


_lock_patch = threading.Lock()
_patch: Patch | None = None
_tiles: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()


def _covers(p: Patch, area: tuple[int, int, int, int]) -> bool:
    return p.top <= area[0] and p.left <= area[1] and p.top + p.height.shape[0] >= area[2] and p.left + p.height.shape[1] >= area[3]


def area_of(south: float, north: float, west: float, east: float) -> tuple[int, int, int, int] | None:
    """Rows and columns (from, from, to, to) in whole tiles around these degrees; None if that is more than is good."""
    per = PER_DEGREE * 2
    r0, r1 = (int(np.clip((90 - v) * per, 0, ROWS - 1)) // TILE for v in (north, south))
    c0, c1 = (int(np.clip((v - WEST) * per, 0, COLS - 1)) // TILE for v in (west, east))
    area = r0 * TILE, c0 * TILE, min((r1 + 1) * TILE, ROWS), min((c1 + 1) * TILE, COLS)
    return area if (area[2] - area[0]) * (area[3] - area[1]) <= MOST else None


def ready_patch(area: tuple[int, int, int, int]) -> Patch | None:
    """What was made before, if it reaches over the whole area."""
    p = _patch
    return p if p is not None and _covers(p, area) else None


def patch(area: tuple[int, int, int, int]) -> Patch:
    """Takes up to a second, so ask from a worker."""
    global _patch
    with _lock_patch:
        if (done := ready_patch(area)) is not None:
            return done
        r0, c0, r1, c1 = area
        h = np.empty((r1 - r0, c1 - c0), "i2")
        with zipfile.ZipFile(FOLDER / "heights_fine.zip") as z:
            for r in range(r0 // TILE, -(-r1 // TILE)):
                for c in range(c0 // TILE, -(-c1 // TILE)):
                    t = _tiles.get((r, c))
                    if t is None:
                        t = _tiles[r, c] = _tile(z, r, c)
                    _tiles.move_to_end((r, c))
                    a, b = r * TILE - r0, c * TILE - c0
                    h[a : a + t.shape[0], b : b + t.shape[1]] = t
        while len(_tiles) > KEEP:
            _tiles.popitem(last=False)
        _patch = Patch(r0, c0, np.ascontiguousarray(_slopes(h, PER_DEGREE * 2, r0)).view("u2")[..., 0], h)
        return _patch
