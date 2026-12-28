"""The 21 cm line of hydrogen from the HI4PI survey: a map of the whole sky, and the spectrum of one spot.

Both come from the CDS in Strasbourg, which keeps the survey cut into small tiles (HiPS). Of each tile only the 16 numbers of one
spot are read, a few kilobytes for a whole spectrum. Speeds are relative to the average motion of the stars near the Sun (LSR).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..catalogues.client import Client
from ..catalogues.services import Service
from ..core.errors import JbvbsError
from . import online

REST = 1420.40575177  # MHz
LIGHT = 299792.458  # km/s
CUBE = "https://alasky.cds.unistra.fr/HIPS3D/HI4PI/CDS_C_HI4PI_NHI/"
MAP = "https://alasky.cds.unistra.fr/HI4PI/P_HI4PI_NHI/Norder3/Allsky.png"
NAME = "Hydrogen survey HI4PI (CDS)"

ORDER, WIDTH, DEPTH = 2, 256, 16  # of the tiles: how the sky is cut, spots along an edge, steps of speed
HEAD = 5760  # bytes before the numbers
TILE_BYTES = HEAD + 4 * WIDTH * WIDTH * DEPTH
STEPS = 2**21 / 56  # tiles to a factor of ten in frequency
USUAL, WIDE = 11, 25  # tiles on both sides of the resting frequency: about 210 and 470 km/s
COLUMN = 1.823e18  # hydrogen atoms in a square centimetre for each K km/s
SPOT = 16.2  # arcminutes: the smallest thing the survey can tell apart

# J2000 to galactic coordinates (Hipparcos catalogue, volume 1, section 1.5.3)
TO_GALACTIC = np.array([
    [-0.0548755604, -0.8734370902, -0.4838350155],
    [0.4941094279, -0.4448296300, 0.7469822445],
    [-0.8676661490, -0.1980763734, 0.4559837762],
])  # fmt: skip


def _turn(matrix: np.ndarray, a: float, b: float) -> tuple[float, float]:
    x, y = np.radians(a), np.radians(b)
    v = matrix @ np.array([np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)])
    return float(np.degrees(np.arctan2(v[1], v[0])) % 360), float(np.degrees(np.arcsin(np.clip(v[2], -1, 1))))


def galactic(ra: float, dec: float) -> tuple[float, float]:
    return _turn(TO_GALACTIC, ra, dec)


def equatorial(lon: float, lat: float) -> tuple[float, float]:
    return _turn(TO_GALACTIC.T, lon, lat)


# ---- how the sky is cut (HEALPix, nested) --------------------------------------------------------------------
def cell(lon: np.ndarray, lat: np.ndarray, order: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(tile, steps to the north-east, steps to the north-west) of directions in degrees, with ``width`` steps to a tile's edge."""
    n = 2**order * width
    z = np.sin(np.radians(np.asarray(lat, float)))
    t = np.asarray(lon, float) % 360 / 90
    za = np.abs(z)
    # near the equator
    up, down = n * (0.5 + t - 0.75 * z), n * (0.5 + t + 0.75 * z)
    fu, fd = np.floor(up / n).astype(np.int64), np.floor(down / n).astype(np.int64)
    face = np.where(fu == fd, fu % 4 + 4, np.where(fu < fd, fu % 4, fd % 4 + 8))
    x, y = down % n, n - up % n
    # around the poles
    q = np.minimum(np.floor(t).astype(np.int64), 3)
    r = n * np.sqrt(3 * np.clip(1 - za, 0, None))
    a, b = (t - q) * r, (1 - t + q) * r
    pole = za > 2 / 3
    north = z >= 0
    face = np.where(pole, np.where(north, q, q + 8), face)
    x = np.where(pole, np.where(north, n - b, a), x)
    y = np.where(pole, np.where(north, n - a, b), y)
    ix, iy = (np.clip(v.astype(np.int64), 0, n - 1) for v in (x, y))
    tx, ty = ix // width, iy // width
    number = np.zeros_like(tx)
    for k in range(order):
        number |= (tx >> k & 1) << 2 * k | (ty >> k & 1) << 2 * k + 1
    return face * 4**order + number, ix % width, iy % width


# ---- one spot ------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Spectrum:
    ra: float
    dec: float
    speed: np.ndarray  # km/s, rising; plus is away from us
    kelvin: np.ndarray
    wide: bool
    fetched: float

    @property
    def total(self) -> float:
        """Hydrogen atoms in a column of one square centimetre, if none of it hides behind other hydrogen."""
        return float(np.nansum(self.kelvin) * abs(np.median(np.diff(self.speed))) * COLUMN)

    def peaks(self, least: float = 1.0) -> list[tuple[float, float]]:
        """(speed, strength) of the clear tops, strongest first."""
        k = np.convolve(np.nan_to_num(self.kelvin), np.ones(3) / 3, "same")
        out: list[tuple[float, float]] = []
        floor = max(least, 0.08 * float(k.max()))
        for i in np.argsort(k)[::-1]:
            if k[i] < floor:
                break
            v = float(self.speed[i])
            if k[i] < k[max(i - 1, 0)] or k[i] < k[min(i + 1, len(k) - 1)]:
                continue
            between = [k[min(i, j):max(i, j) + 1].min() for j in (int(np.abs(self.speed - w).argmin()) for w, _ in out)]
            if all(low < 0.8 * k[i] for low in between):
                out.append((v, float(k[i])))
        return out[:5]


def tiles(wide: bool) -> list[int]:
    middle = int((np.log10(REST * 1e6) + 18) * STEPS)
    n = WIDE if wide else USUAL
    return list(range(middle - n, middle + n + 1))


def speeds(tile: int) -> np.ndarray:
    hertz = 10 ** ((tile + np.arange(DEPTH) / DEPTH) / STEPS - 18)
    return LIGHT * (1 - hertz / (REST * 1e6))


def read_part(body: bytes, places: Sequence[int]) -> np.ndarray:
    """The numbers asked for, from an answer in parts, or from the whole file if the server sent that."""
    if len(body) == TILE_BYTES + -TILE_BYTES % 2880:
        return np.array([np.frombuffer(body, ">f4", 1, p)[0] for p in places], float)
    found: dict[int, float] = {}
    for m in re.finditer(rb"[Cc]ontent-[Rr]ange: bytes (\d+)-(\d+)/\d+\r\n(?:[^\r\n]+\r\n)*\r\n", body):
        a, b = int(m[1]), int(m[2])
        piece = body[m.end():m.end() + b - a + 1]
        for p in places:
            if a <= p and p + 3 <= b and len(piece) == b - a + 1:
                found[p] = float(np.frombuffer(piece, ">f4", 1, p - a)[0])
    if len(found) != len(places):
        raise ValueError("numbers are missing")
    return np.array([found[p] for p in places])


def spectrum(client: Client, ra: float, dec: float, wide: bool = False, step: Callable[[float], None] = lambda _share: None) -> Spectrum:
    """The hydrogen towards one spot. The place asked for is the spot's number in the survey, about 3 arcminutes wide."""
    t, x, y = (int(v[()]) for v in cell(np.array(ra), np.array(dec), ORDER, WIDTH))
    places = [HEAD + 4 * (z * WIDTH * WIDTH + (WIDTH - 1 - x) * WIDTH + y) for z in range(DEPTH)]
    part = "bytes=" + ",".join(f"{p}-{p + 3}" for p in places)
    name = f"hydrogen/{t}_{x}_{y}{'_wide' if wide else ''}"

    def ask() -> dict[str, list[float | None]]:
        v, k = [], []
        every = tiles(wide)
        for i, f in enumerate(every):
            step(i / len(every))
            url = f"{CUBE}Norder{ORDER}_20/Dir{t // 10000 * 10000}_{f // 10 * 10}/Npix{t}_{f}.fits"
            got = client.download(Service("hi4pi", NAME, (url,), absent=(404,), part=part, pause=0.1), {}, lambda b: read_part(b, places) if b else None)
            v.append(speeds(f))
            k.append(np.full(DEPTH, np.nan) if got is None else got)
        speed, kelvin = np.concatenate(v), np.concatenate(k)
        if not np.isfinite(kelvin).any():
            raise JbvbsError("The survey has nothing for this spot.")
        order = np.argsort(speed)
        return {"v": [round(float(a), 2) for a in speed[order]], "k": [round(float(a), 3) if np.isfinite(a) else None for a in kelvin[order]]}

    s = online.keep(name, 1e9, ask)
    return Spectrum(ra, dec, np.array(s.data["v"]), np.array([np.nan if a is None else a for a in s.data["k"]], float), wide, s.fetched)


# ---- the whole sky -------------------------------------------------------------------------------------------
def _png(body: bytes) -> None:
    if not body.startswith(b"\x89PNG"):
        raise ValueError("not a picture")


def sky_file(client: Client) -> tuple[str, float]:
    path = online.file(client, NAME, MAP, online.folder("hydrogen") / "sky.png", _png)
    return str(path), online.folder("hydrogen").joinpath("sky.png").stat().st_ctime / 86400 + 2440587.5


def to_map(lon: float, lat: float) -> tuple[float, float]:
    """Mollweide's map, -1 to 1 both ways: the centre of the Milky Way in the middle, longitude growing to the left."""
    b = np.radians(lat)
    t = b
    for _ in range(60):
        slope = 2 + 2 * np.cos(2 * t)
        if slope < 1e-9:
            break
        t -= (2 * t + np.sin(2 * t) - np.pi * np.sin(b)) / slope
    return float(-((lon + 180) % 360 - 180) / 180 * np.cos(t)), float(np.sin(t))


def from_map(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Galactic longitude and latitude; not a number outside the map."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    inside = x * x + y * y <= 1
    t = np.arcsin(np.clip(y, -1, 1))
    c = np.cos(t)
    lon = np.where(inside, -180 * x / np.where(c > 1e-9, c, 1), np.nan) % 360
    return lon, np.where(inside, np.degrees(np.arcsin(np.clip((2 * t + np.sin(2 * t)) / np.pi, -1, 1))), np.nan)


def sky_map(sheet: np.ndarray, width: int = 1000) -> np.ndarray:
    """The survey's sheet of small tiles as one map (rows from the top), not a number outside it."""
    side = sheet.shape[1] // 27
    x = (np.arange(width) + 0.5) / width * 2 - 1
    y = 1 - (np.arange(width // 2) + 0.5) / (width // 2) * 2
    lon, lat = from_map(*np.meshgrid(x, y))
    ok = np.isfinite(lon)
    out = np.full(lon.shape, np.nan, np.float32)
    t, a, b = cell(lon[ok], lat[ok], 3, side)
    out[ok] = sheet[t // 27 * side + a, t % 27 * side + b]
    return out
