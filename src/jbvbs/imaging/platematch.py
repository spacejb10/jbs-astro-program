"""Where a picture points, from the pattern of its stars. Geometry only: the list of known stars comes from the caller.

Four neighbouring stars make a figure whose proportions do not depend on where the picture points, how it is turned or how large it
is. Figures from the picture are looked up among figures of known stars. Every pair that agrees says where the picture would be; places
named several times are then tested with all stars. Only that test decides, so a lucky figure can never become an answer.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import pdtrc

BRIGHTEST = (60, 120, 250)  # stars of the picture that are used, one attempt after another
NEIGHBOURS = 5  # nearest stars, of which each figure takes three
CODE = 0.007  # how far the five proportions of two figures may differ together
SCALE_OFF = 0.15  # share by which the size of a pixel in the file may be wrong
LEAST = 8  # stars that must agree
CHANCE = 1e-12  # accepted probability that so many stars agree by accident; some thousand places are tested
SHARE = 0.4  # of the stars that could agree
SQUARE = 0.015  # how far the pixels may seem stretched. Optics and air stay far below; a fit to accidental pairs seldom does
STRIDE = 1.35  # an unknown size of the pixels is searched in steps, because the known stars must be as dense as those in the picture
CANDIDATES = 12  # places tested in one attempt
MAX_KNOWN = 400_000  # stars from which figures are made at once: memory

_THREE = np.array(list(itertools.combinations(range(1, NEIGHBOURS + 1), 3)))
_PAIRS = np.array(list(itertools.combinations(range(4), 2)))


@dataclass(frozen=True, slots=True)
class Known:
    """Stars of a catalogue, brightest first."""

    place: np.ndarray  # [n, 3] unit vectors, ICRS
    mag: np.ndarray

    def near(self, centre: np.ndarray, degrees: float) -> Known:
        ok = self.place @ centre > math.cos(math.radians(min(180.0, degrees)))
        return Known(self.place[ok], self.mag[ok])


@dataclass(frozen=True, slots=True)
class Solution:
    """x and y are 0-based pixels; the plane touches the sky at the middle of the picture."""

    ra: float
    dec: float
    matrix: np.ndarray  # 2 x 2, degrees (east, north) per pixel
    matched: int
    possible: int
    typical: float  # arcsec, median distance of the matched stars
    worst: float  # arcsec, 95 % are closer

    @property
    def scale(self) -> float:
        return 3600 * math.sqrt(abs(float(np.linalg.det(self.matrix))))

    def cards(self, width: int, height: int) -> dict[str, float | str]:
        (a, b), (c, d) = self.matrix.tolist()
        return {
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg", "RADESYS": "ICRS", "CRVAL1": self.ra, "CRVAL2": self.dec,
            "CRPIX1": (width + 1) / 2, "CRPIX2": (height + 1) / 2, "CD1_1": a, "CD1_2": b, "CD2_1": c, "CD2_2": d,
        }  # fmt: skip


def vector(ra: np.ndarray | float, dec: np.ndarray | float) -> np.ndarray:
    a, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], axis=-1)


def _axes(centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """East and north at each place."""
    out = np.hypot(centre[..., 0], centre[..., 1])
    zero = np.zeros_like(out)
    out = np.maximum(out, 1e-12)
    east = np.stack([-centre[..., 1] / out, centre[..., 0] / out, zero], axis=-1)
    return east, np.cross(centre, east)


def project(place: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """[n, 2] degrees east and north on the plane that touches the sky at ``centre``."""
    east, north = _axes(centre)
    depth = place @ centre
    depth = np.where(depth > 0.05, depth, np.nan)
    return np.degrees(np.stack([place @ east / depth, place @ north / depth], axis=-1))


def unproject(xi: np.ndarray, centre: np.ndarray) -> np.ndarray:
    east, north = _axes(centre)
    v = centre + np.radians(xi[..., :1]) * east + np.radians(xi[..., 1:]) * north
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ---- figures ------------------------------------------------------------------------------------------------
def spread_picture(xy: np.ndarray, width: float, height: float, n: int) -> np.ndarray:
    """Indices of about n stars, brightest first within each quarter, so that one crowded corner does not take them all."""
    cell = (xy[:, 0] > width / 2) * 2 + (xy[:, 1] > height / 2)
    return _best_of(cell, math.ceil(n / 4))


def spread_sky(known: Known, size: float, n: float) -> np.ndarray:
    """The brightest n stars in every patch of ``size`` degrees."""
    dec = np.degrees(np.arcsin(np.clip(known.place[:, 2], -1, 1)))
    ra = np.degrees(np.arctan2(known.place[:, 1], known.place[:, 0])) % 360
    band = np.floor((dec + 90) / size).astype(np.int64)
    middle = np.radians(np.clip((band + 0.5) * size - 90, -89.9, 89.9))
    across = np.maximum(1, np.round(360 * np.cos(middle) / size)).astype(np.int64)
    return _best_of(band * 10**7 + np.minimum((ra / 360 * across).astype(np.int64), across - 1), max(1, math.ceil(n)))


def _best_of(cell: np.ndarray, n: int) -> np.ndarray:
    order = np.argsort(cell, kind="stable")  # stable: still brightest first inside each cell
    c = cell[order]
    first = np.r_[True, c[1:] != c[:-1]]
    rank = np.arange(len(c)) - np.maximum.accumulate(np.where(first, np.arange(len(c)), 0))
    return np.sort(order[rank < n])


def figures(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(four star numbers each, proportions, longest side). The stars of a figure stand in an order that only its shape decides."""
    if len(points) < NEIGHBOURS + 1:
        return np.empty((0, 4), int), np.empty((0, 5)), np.empty(0)
    near = cKDTree(points).query(points, NEIGHBOURS + 1)[1]
    quads = np.concatenate([np.column_stack([near[:, 0], near[:, t]]) for t in _THREE])
    quads = np.unique(np.sort(quads, axis=1), axis=0)
    p = points[quads]
    sides = np.linalg.norm(p[:, _PAIRS[:, 0]] - p[:, _PAIRS[:, 1]], axis=2)
    longest = sides.max(axis=1)
    ok = longest > 0
    quads, p, sides, longest = quads[ok], p[ok], sides[ok], longest[ok]
    code = np.sort(sides / longest[:, None], axis=1)[:, :5]
    total = np.zeros((len(quads), 4))
    for k, (i, j) in enumerate(_PAIRS):
        total[:, i] += sides[:, k]
        total[:, j] += sides[:, k]
    return np.take_along_axis(quads, np.argsort(total, axis=1), axis=1), code, longest


# ---- which place --------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Places:
    centre: np.ndarray  # [n, 3]
    turn: np.ndarray  # complex: degrees per pixel and direction
    mirrored: np.ndarray


def _places(xy: np.ndarray, known: np.ndarray, middle: complex, scale: tuple[float, float], check: Callable[[], None]) -> _Places | None:
    quads, code, size = figures(xy)
    theirs, codes, sizes = figures(known)
    if not len(quads) or not len(theirs):
        return None
    check()
    hits = cKDTree(codes).query_ball_point(code, CODE)
    n = np.array([len(h) for h in hits])
    if not n.sum():
        return None
    mine, other = np.repeat(np.arange(len(quads)), n), np.concatenate([np.asarray(h, int) for h in hits if h])
    ratio = np.degrees(sizes[other]) / size[mine] * 3600
    ok = (ratio > scale[0]) & (ratio < scale[1])
    mine, other = mine[ok], other[ok]
    if not len(mine):
        return None
    z = xy[quads[mine]] @ np.array([1, 1j]) - middle
    v = known[theirs[other]]
    centre = v.mean(axis=1)
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)
    east, north = _axes(centre)
    depth = np.einsum("nki,ni->nk", v, centre)
    w = (np.einsum("nki,ni->nk", v, east) + 1j * np.einsum("nki,ni->nk", v, north)) / depth * (180 / math.pi)
    fits = []
    for z_ in (z, z.conj()):
        zm, wm = z_.mean(axis=1, keepdims=True), w.mean(axis=1, keepdims=True)
        a = ((w - wm) * (z_ - zm).conj()).sum(axis=1) / (np.abs(z_ - zm) ** 2).sum(axis=1)
        b = wm[:, 0] - a * zm[:, 0]
        fits.append((a, b, np.abs(a[:, None] * z_ + b[:, None] - w).max(axis=1) / np.degrees(sizes[other])))
    mirrored = fits[1][2] < fits[0][2]
    a, b, off = (np.where(mirrored, fits[1][k], fits[0][k]) for k in range(3))
    ok = off < 2 * CODE
    if not ok.any():
        return None
    a, b, centre, mirrored = a[ok], b[ok], centre[ok], mirrored[ok]
    east, north = east[ok], north[ok]
    at = centre + np.radians(b.real)[:, None] * east + np.radians(b.imag)[:, None] * north
    return _Places(at / np.linalg.norm(at, axis=1, keepdims=True), a, mirrored)


def _named_often(p: _Places, field: float) -> list[int]:
    """One entry of each group that names the same place, size and direction, the largest group first."""
    feature = np.column_stack([
        np.degrees(p.centre) / (0.06 * field), np.log(np.abs(p.turn)) / 0.02, p.mirrored * 10.0,
        (p.turn / np.abs(p.turn)).real / 0.05, (p.turn / np.abs(p.turn)).imag / 0.05,
    ])  # fmt: skip
    tree = cKDTree(feature)
    votes = tree.query_ball_point(feature, 1.0, return_length=True)
    left, out = np.ones(len(feature), bool), []
    for i in np.argsort(-votes, kind="stable"):
        if left[i]:
            out.append(int(i))
            left[tree.query_ball_point(feature[i], 2.0)] = False
            if len(out) == CANDIDATES:
                break
    return out


# ---- the test -----------------------------------------------------------------------------------------------
def _pairs(xy: np.ndarray, at: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stars of both lists that are each other's nearest: (picture, known, distance in pixels)."""
    d, j = cKDTree(at).query(xy, distance_upper_bound=reach)
    ok = np.flatnonzero(np.isfinite(d))
    back = cKDTree(xy).query(at[j[ok]])[1]
    ok = ok[back == ok]
    return ok, j[ok], d[ok]


def _square(m: np.ndarray) -> np.ndarray:
    """The nearest matrix that only turns, mirrors and enlarges."""
    u, size, v = np.linalg.svd(m)
    return u @ v * size.mean()


def refine(xy: np.ndarray, width: int, height: int, known: Known, centre: np.ndarray, matrix: np.ndarray) -> Solution | None:
    """Fit all stars, starting from a rough place. None unless far more of them agree than chance allows."""
    middle = np.array([(width - 1) / 2, (height - 1) / 2])
    long = math.hypot(width, height)
    reaches = [r for r in (0.02 * long, 0.01 * long, 0.005 * long, 0.0025 * long) if r > 4] + [max(4.0, 0.0015 * long)] * 3
    at = np.empty((0, 2))
    i = j = np.empty(0, int)
    off = np.empty(0)
    sky = known
    for step, reach in enumerate(reaches):
        scale = math.sqrt(abs(np.linalg.det(matrix)))
        if not math.isfinite(scale) or scale <= 0:
            return None
        if step in (0, 2):
            sky = known.near(centre, 0.55 * long * scale)
            most = max(30, round(1.6 * len(xy)))  # about as deep as the picture; the circle is larger than the frame
            sky = Known(sky.place[:most], sky.mag[:most])
        if len(sky.place) < LEAST:
            return None
        plane = project(sky.place, centre)
        at = plane @ np.linalg.inv(matrix).T + middle
        i, j, off = _pairs(xy, np.nan_to_num(at, nan=1e9), reach)
        if len(i) < 5:
            return None
        design = np.column_stack([xy[i] - middle, np.ones(len(i))])
        keep = np.ones(len(i), bool)
        for _ in range(3):
            fit = np.linalg.lstsq(design[keep], plane[j[keep]], rcond=None)[0]
            rest = np.linalg.norm(design @ fit - plane[j], axis=1)
            keep = rest <= max(3 * float(np.median(rest)), 1e-7)
            if keep.sum() < 5:
                return None
        matrix = fit[:2].T if reach == reaches[-1] else _square(fit[:2].T)
        centre = unproject(fit[2], centre)
    stretch = np.linalg.svd(matrix, compute_uv=False)
    if stretch[0] > stretch[1] * (1 + SQUARE):
        return None
    x, y = at[:, 0], at[:, 1]
    inside = int(((x > -0.5) & (x < width - 0.5) & (y > -0.5) & (y < height - 0.5)).sum())
    if inside < LEAST:
        return None
    # By accident a star of the picture has a known one this close with this probability; what is tested is how many do.
    reach = reaches[-1]
    expected = min(len(xy), inside) * min(1.0, math.pi * reach**2 * max(inside, 1) / (width * height)) + 0.05
    n = len(i)
    if n < LEAST or n < SHARE * min(len(xy), inside) or pdtrc(n - 1, expected) > CHANCE:
        return None
    scale = 3600 * math.sqrt(abs(np.linalg.det(matrix)))
    ra, dec = math.degrees(math.atan2(centre[1], centre[0])) % 360, math.degrees(math.asin(max(-1.0, min(1.0, centre[2]))))
    return Solution(ra, dec, matrix, n, min(len(xy), inside), float(np.median(off)) * scale, float(np.percentile(off, 95)) * scale)


def steps(low: float, high: float) -> list[tuple[float, float]]:
    """Narrow ranges that together cover a wide one, the middle first. They overlap a little."""
    n = max(1, math.ceil(math.log(high / low) / math.log(STRIDE) - 1e-9))
    if high / low < 1.45:
        return [(low, high)]
    edges = np.geomspace(low, high, n + 1).tolist()
    return [(edges[k] * 0.98, edges[k + 1] * 1.02) for k in sorted(range(n), key=lambda k: abs(k - (n - 1) / 2))]


def solve(
    xy: np.ndarray, width: int, height: int, known: Known, scale: tuple[float, float], check: Callable[[], None] = lambda: None,
    brightest: tuple[int, ...] = BRIGHTEST,
) -> Solution | None:  # fmt: skip
    """Where the picture is among the ``known`` stars. ``xy``: its stars, brightest first; ``scale``: least and most arcsec per pixel."""
    for band in steps(*scale):
        found = _solve(xy, width, height, known, band, check, brightest)
        if found is not None:
            return found
    return None


def _solve(
    xy: np.ndarray, width: int, height: int, known: Known, scale: tuple[float, float], check: Callable[[], None], brightest: tuple[int, ...]
) -> Solution | None:
    """The same for one narrow range of sizes."""
    middle = complex((width - 1) / 2, (height - 1) / 2)
    typical = math.sqrt(scale[0] * scale[1])
    area = width * height * (typical / 3600) ** 2
    used = 0
    for n in brightest:
        mine = spread_picture(xy, width, height, n)
        if len(mine) <= used or len(mine) < NEIGHBOURS + 1:
            break
        used = len(mine)
        size = math.sqrt(area) / 2
        chosen = spread_sky(known, size, 1.15 * used * size**2 / area)
        if len(chosen) > MAX_KNOWN:
            break
        check()
        p = _places(xy[mine], known.place[chosen], middle, scale, check)
        if p is None:
            continue
        for i in _named_often(p, math.sqrt(area)):
            check()
            a = p.turn[i]
            matrix = np.array([[a.real, a.imag], [a.imag, -a.real]]) if p.mirrored[i] else np.array([[a.real, -a.imag], [a.imag, a.real]])
            found = refine(xy[: max(BRIGHTEST[0], 2 * used)], width, height, known, p.centre[i], matrix)
            if found is not None and scale[0] * 0.98 < found.scale < scale[1] * 1.02:
                return found
    return None
