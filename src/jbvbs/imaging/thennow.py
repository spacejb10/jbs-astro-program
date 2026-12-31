"""The user's picture and an old photographic plate of the same place, laid over each other. For looking at, not for measuring.

The plate is redrawn on the pixels of the user's picture. Positions written into the plate are good to about an arcsecond or two,
so the stars that both show are used to lay it on more exactly.

A colour picture is made of two plates, one in red and one in blue light. There is no green one: green is the mean of the two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from . import display, visible

MAX_SIDE = 2048  # of the picture on the screen
STEP = 32  # pixels between the places whose position is calculated; the rest lies between them
REACH = 6.0  # arcsec within which a star of one picture is looked for in the other
BRIGHTEST = 10  # th star of a plate, which sets the white. A few before it may be marks on the plate
FEWEST = 8  # stars for a shift; for a turn and a change of scale three times as many


class NothingShared(ValueError):
    """The plate does not cover the picture."""


@dataclass(slots=True)
class Window:
    """The part of the picture that is compared, in its own pixels."""

    x0: int
    y0: int
    x1: int
    y1: int


@dataclass(slots=True)
class Pair:
    now: np.ndarray  # uint8, (h, w) or (h, w, 3)
    old: np.ndarray  # float32, (h, w): the plate as it was scanned, NaN beyond its edge
    arcsec: float  # per pixel
    stars: int  # that the two were laid over each other with, 0: only by their written positions
    miss: float  # typical distance between the two places of a star afterwards, arcsec
    whole: bool  # False: only the middle of the picture
    levels: tuple[float, float]  # of the plate: what is shown black and white
    blue: np.ndarray | None = None  # the plate in blue light, like ``old``
    blue_levels: tuple[float, float] = (0.0, 1.0)
    part: Window | None = None  # what the pictures show, in pixels of the user's picture
    look: tuple[str, display.Levels] | None = None  # how the user's picture was brightened
    plates: list[tuple[np.ndarray, Any, np.ndarray]] = field(default_factory=list)  # as scanned, their position, and the correction by the stars
    seen: visible.Lights | None = None  # what was detected on the first plate


def window(shape: tuple[int, int], arcsec: float, widest: float) -> tuple[Window, float]:
    """The middle of the picture as far as a square of ``widest`` arcmin covers it in any direction, and the square's side."""
    h, w = shape
    diagonal = math.hypot(h, w) * arcsec / 60
    k = min(1.0, widest / diagonal)
    a, b = int(w * k), int(h * k)
    x, y = (w - a) // 4 * 2, (h - b) // 4 * 2  # even, so that the colours of a raw photo stay in order
    return Window(x, y, x + a, y + b), min(widest, diagonal * k * 1.02 + 1.0)


def levels(plate: np.ndarray, stars: visible.Lights | None = None) -> tuple[float, float]:
    """What is shown black and what white. The noise comes from pixels close together, so that a nebula all over the plate is not taken for it.

    ``stars`` of the plate: labels and marks on it can be far brighter than anything in the sky, so white is no brighter than the brightest stars.
    """
    known = plate[np.isfinite(plate)][::7]
    sky = float(np.median(known))
    spread = 1.4826 * float(np.median(np.abs(known - sky)))
    steps = (plate[:, 2:] - plate[:, :-2]).ravel()[::7]
    noise = 1.4826 * float(np.median(np.abs(steps[np.isfinite(steps)]))) / math.sqrt(2) or spread or 1.0
    if spread > 3 * noise:  # little empty sky
        sky = float(np.percentile(known, 10))
    white = float(np.percentile(known, 99.97))
    if stars is not None and len(stars.x) >= 3 * BRIGHTEST:
        rows, cols = (np.clip(np.rint(v).astype(int), 0, n - 1) for v, n in zip((stars.y, stars.x), plate.shape, strict=True))
        white = min(white, float(np.sort(plate[rows, cols])[-BRIGHTEST]))
    return sky - 1.5 * noise, max(white, sky + 10 * noise)


def _toned(plate: np.ndarray, level: tuple[float, float], brightness: float) -> np.ndarray:
    low, high = level
    softness = 10 ** (3 * brightness - 1)
    v = np.clip((np.nan_to_num(plate, nan=low) - low) / (high - low), 0, 1)
    v = v ** (1 + 5 * max(0.0, 0.3 - brightness))
    return np.arcsinh(v * softness) / math.asinh(softness) * 255


def plate_picture(pair: Pair, brightness: float, colour: bool) -> np.ndarray:
    """The plate for the screen. ``brightness`` from 0, where bright nebulae show their inside, to 1, where the faintest stars show."""
    red = _toned(pair.old, pair.levels, brightness)
    if not colour or pair.blue is None:
        return red.astype(np.uint8)
    blue = np.where(np.isfinite(pair.blue), _toned(pair.blue, pair.blue_levels, brightness), red)
    return np.dstack([red, (red + blue) / 2, blue]).astype(np.uint8)


def lay_over(p: Any, lights: visible.Lights, part: Window, plate: np.ndarray, wcs: Any, blue: tuple[np.ndarray, Any] | None = None) -> Pair:
    """``p``: an ingest.pictures.Picture with a position, ``lights`` what was detected in it, ``blue`` a second plate and its position."""
    raw = p.raw[..., part.y0 : part.y1, part.x0 : part.x1]
    how = ("auto", None, None) if p.white is None else ("linear", 0.0, p.white)
    shown = display.stretch_to_u8(raw, p.bayer, MAX_SIDE, *how)
    now = shown.data
    plates, seen = [], []

    def redrawn(plate: np.ndarray, wcs: Any) -> tuple[np.ndarray, int, float, tuple[float, float]]:
        theirs = visible.detect(plate.copy())
        fix, stars, miss = _by_stars(p, lights, part, theirs, wcs)
        plates.append((plate, wcs, fix))
        seen.append(theirs)
        at = (part.x0 + shown.offset, part.y0 + shown.offset)
        return _onto(p, now.shape[:2], at, (shown.scale, shown.scale), plate, wcs, fix), stars, miss, levels(plate, theirs)

    old, stars, miss, level = redrawn(plate, wcs)
    if np.isfinite(old).mean() < 0.2:
        raise NothingShared
    pair = Pair(np.ascontiguousarray(now), old, p.scale * shown.scale, stars, miss, raw.shape == p.raw.shape, level, part=part,
                look=(how[0], display.levels_of(shown.linear, *how[1:])), plates=plates, seen=seen[0])  # fmt: skip
    if blue is not None:
        pair.blue, _, _, pair.blue_levels = redrawn(*blue)
    return pair


def _onto(p: Any, shape: tuple[int, int], first: tuple[float, float], step: tuple[float, float], plate: np.ndarray, wcs: Any, fix: np.ndarray,
          order: int = 1) -> np.ndarray:  # fmt: skip
    """The plate on a grid of the user's picture: ``first`` is the pixel (x, y) of the grid's first point, ``step`` the pixels between two."""
    h, w = shape
    mx, my = np.meshgrid(np.arange(0, w + STEP, STEP, float), np.arange(0, h + STEP, STEP, float))
    px, py = wcs.all_world2pix(*p.sky_at(mx * step[0] + first[0], my * step[1] + first[1]), 0)
    px, py = fix[0, 0] * px + fix[0, 1] * py + fix[0, 2], fix[1, 0] * px + fix[1, 1] * py + fix[1, 2]
    rows, cols = np.mgrid[0:h, 0:w].astype(np.float32) / STEP
    fine = [map_coordinates(g.astype(np.float32), (rows, cols), order=1) for g in (py, px)]
    return map_coordinates(plate, fine, order=order, cval=np.nan)


def detail(p: Any, pair: Pair, seen: tuple[float, float, float, float], sides: tuple[int, int]) -> Pair:
    """A part of the pair again, from the pixels of the file instead of those of the screen, for saving.

    ``seen``: left, top, right and bottom edge in pixels of ``pair.now``. ``sides``: the longer side at least and at most.
    """
    from PIL import Image

    assert pair.part is not None and pair.look is not None
    part, k = pair.part, pair.arcsec / p.scale
    x0, x1 = (min(max(part.x0 + v * k, part.x0), part.x1) for v in (seen[0], seen[2]))
    y0, y1 = (min(max(part.y0 + v * k, part.y0), part.y1) for v in (seen[1], seen[3]))
    left, top = int(x0) // 2 * 2, int(y0) // 2 * 2  # even, so that the colours of a raw photo stay in order
    raw = p.raw[..., top : math.ceil(y1), left : math.ceil(x1)]
    longer = max(x1 - x0, y1 - y0)
    side = min(max(longer, sides[0]), sides[1])
    n = max(1, int(longer / side))  # whole pixels to average; the rest is done below
    bayer = p.bayer if raw.ndim == 2 else None
    if bayer and n == 1:
        linear = display.fill_colours(raw, bayer)
    else:
        linear, n = display.downsample(raw, bayer, max(1, math.ceil(max(raw.shape[-2:]) / n)))
    kind, look = pair.look
    shown = display.render(linear, look, kind)
    x1, y1 = min(x1, left + shown.shape[1] * n), min(y1, top + shown.shape[0] * n)  # an incomplete block at the edge is not there
    longer = max(x1 - x0, y1 - y0)
    w, h = (max(1, round(v * side / longer)) for v in (x1 - x0, y1 - y0))
    now = np.asarray(Image.fromarray(shown).resize((w, h), Image.Resampling.BICUBIC, ((x0 - left) / n, (y0 - top) / n, (x1 - left) / n, (y1 - top) / n)))
    step = ((x1 - x0) / w, (y1 - y0) / h)
    first = (x0 + step[0] / 2 - 0.5, y0 + step[1] / 2 - 0.5)
    old, *more = [_onto(p, (h, w), first, step, *plate, order=3) for plate in pair.plates]
    return replace(pair, now=now, old=old, blue=more[0] if more else None, arcsec=p.scale * step[0])


def _by_stars(p: Any, lights: visible.Lights, part: Window, old: visible.Lights, wcs: Any) -> tuple[np.ndarray, int, float]:
    """What to change in plate pixels, how many stars say so, and how well they agree (arcsec)."""
    keep = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    inside = (lights.x > part.x0) & (lights.x < part.x1) & (lights.y > part.y0) & (lights.y < part.y1)
    if np.isfinite(lights.typical):
        inside &= lights.width < 2 * lights.typical  # nebulae and galaxies are no use here
    ours, theirs = np.flatnonzero(inside), np.flatnonzero(old.width < 2 * old.typical) if np.isfinite(old.typical) else np.arange(len(old.x))
    if len(ours) < FEWEST or len(theirs) < FEWEST:
        return keep, 0, float("nan")
    a = np.column_stack(wcs.all_world2pix(*p.sky_at(lights.x[ours], lights.y[ours]), 0))
    b = np.column_stack([old.x[theirs], old.y[theirs]])
    scale = 3600 * math.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))
    tree = cKDTree(b)
    shift = _shift(a, b, REACH / scale)
    fix = np.column_stack([np.eye(2), shift])
    used, miss = 0, float("nan")
    for reach in (3.0, 2.5, 2.0, 2.0):
        moved = a @ fix[:, :2].T + fix[:, 2]
        d, at = tree.query(moved, distance_upper_bound=reach / scale)
        good = np.isfinite(d)
        if good.sum() < FEWEST:
            return keep, 0, float("nan")
        used, miss = int(good.sum()), float(np.median(d[good])) * scale
        if used >= 3 * FEWEST:
            design = np.column_stack([a[good], np.ones(used)])
            fix = np.linalg.lstsq(design, b[at[good]], rcond=None)[0].T
        else:
            fix = np.column_stack([np.eye(2), np.median(b[at[good]] - a[good], axis=0)])
    return fix, used, miss


def _shift(a: np.ndarray, b: np.ndarray, reach: float) -> np.ndarray:
    """The shift from ``a`` to ``b`` that most pairs agree on."""
    pairs = cKDTree(a).sparse_distance_matrix(cKDTree(b), reach, output_type="ndarray")
    if len(pairs) < FEWEST:
        return np.zeros(2)
    d = b[pairs["j"]] - a[pairs["i"]]
    tree = cKDTree(d)
    n = tree.query_ball_point(d, reach / 6, return_length=True)
    return np.median(d[tree.query_ball_point(d[int(np.argmax(n))], reach / 6)], axis=0)
