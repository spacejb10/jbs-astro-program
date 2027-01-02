"""Does a dip show in every colour? A planet dims its star almost alike in all of them; a bad pixel or a star of another colour does not."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..core.errors import FitsReadError
from ..core.models import Exposure
from ..imaging.types import PhotFlag, PhotometrySet
from . import transit_model as tm
from .measure import APERTURE_FACTORS, MIN_APERTURE_PX, inverse_positions, measure_frame

LIMIT = 3.0  # times its uncertainty: below that a dip does not count as seen in a colour
MISSING = 0.5  # a colour in which, its uncertainty allowed for, less than this share of the dip can be there does not show it
DIFFERENT = 0.35  # the edge of a star is darker in blue light, which changes a planet's dip by up to about a fifth
DIFFERENT_SIGMA = 4.0
MAX_EXPOSURES = 200  # read again for the other colours of a colour camera, spread evenly over the dip and its surroundings
COMPARISONS = 40
MIN_COMPARISONS = 3
MIN_FOR_SCATTER = 10  # stars that must show how much depths really scatter at this moment before that counts

SAME, MISSES, OTHER, UNCLEAR = "same", "missing", "different", "unclear"


@dataclass(frozen=True, slots=True)
class Box:
    """A dip as the search measured it. Times in JD (UTC), depths as a share of the star's light."""

    mid: float
    duration: float
    depth: float
    err: float
    beta: float  # how much slow noise enlarges errors


@dataclass(frozen=True, slots=True)
class Seen:
    """The same star at the same time in another colour."""

    colour: str
    depth: float
    err: float
    verdict: str


def compare(own: Box, colour: str, depth: float, err: float) -> Seen:
    if not (math.isfinite(depth) and math.isfinite(err) and err > 0 and own.depth > 0):
        return Seen(colour, math.nan, math.nan, UNCLEAR)
    gap, both = abs(depth - own.depth), math.hypot(err, own.err)
    if depth + LIMIT * err < MISSING * (own.depth - own.err):
        verdict = MISSES
    elif gap > DIFFERENT_SIGMA * both and gap > DIFFERENT * max(depth, own.depth):
        verdict = OTHER
    elif depth >= LIMIT * err:
        verdict = SAME
    else:
        verdict = UNCLEAR
    return Seen(colour, depth, err, verdict)


def depth_at(t: np.ndarray, y: np.ndarray, w: np.ndarray, labels: np.ndarray, row: int, own: Box) -> tuple[float, float]:
    """(depth, error) of one star in the box. The error is never smaller than the other stars show it to be at this very moment."""
    fit = tm.box_at(t, y, w, labels, own.mid, own.duration)
    depth, sigma = float(fit.depth[row]), float(fit.sigma[row])
    if not (math.isfinite(depth) and math.isfinite(sigma) and sigma > 0):
        return math.nan, math.nan
    factor = max(1.0, own.beta)
    with np.errstate(divide="ignore", invalid="ignore"):
        others = np.delete(fit.depth / fit.sigma, row)
    others = others[np.isfinite(others)]
    if others.size >= MIN_FOR_SCATTER:
        factor = max(factor, 1.4826 * float(np.median(np.abs(others - np.median(others)))))
    return depth, sigma * factor


def relative(flux: np.ndarray, err: np.ndarray, good: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each star [M,N] against the average of the others, and the weights of its points. Row 0 is the star asked about: never a comparison."""
    bright = np.where(good, flux, np.nan)
    enough = good.sum(axis=1) >= 0.8 * max(1, int(good[0].sum()))
    with np.errstate(divide="ignore", invalid="ignore"):
        level = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in bright])
        y, e = bright / level[:, None], err / level[:, None]
        typical = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in e])
    usable = enough & np.isfinite(typical) & (typical > 0) & (level > 0)
    usable[0] = False
    if usable.sum() < MIN_COMPARISONS:
        return np.full(flux.shape, np.nan), np.zeros(flux.shape)
    share = np.where(usable, 1.0 / np.where(usable, typical, 1.0) ** 2, 0.0)
    share = np.minimum(share, 4 * np.median(share[usable]))  # no single star decides
    there = np.isfinite(y) & usable[:, None]
    parts, weights = np.where(there, y, 0.0) * share[:, None], there * share[:, None]
    out, w = np.full(flux.shape, np.nan), np.zeros(flux.shape)
    for i in range(len(y)):
        total = weights.sum(axis=0) - weights[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[i] = y[i] / ((parts.sum(axis=0) - parts[i]) / total)
        ok = np.isfinite(out[i]) & (total >= 0.5 * (share.sum() - share[i]))
        if ok.sum() < tm.MIN_IN + tm.MIN_OUT:
            continue
        steps = np.diff(out[i, ok])
        noise = max(float(typical[i]), 1.4826 * float(np.median(np.abs(steps - np.median(steps)))) / math.sqrt(2))
        w[i, ok] = 1.0 / noise**2
    return out, w


def other_planes(
    phot: PhotometrySet, star: int, own: Box, exposures: dict[int, Exposure], transforms: np.ndarray, labels: np.ndarray,
    good: np.ndarray, read: Callable[[Exposure, Sequence[str]], dict], progress: Callable[[float], None] = lambda f: None,
) -> list[Seen]:  # fmt: skip
    """The dip in the other two colours of a colour camera, measured in the exposures around it with the same circles."""
    planes = [p for p in ("R", "G", "B") if p != phot.plane]
    near = np.abs(phot.jd_utc_mid - own.mid) <= own.duration / 2 + tm.pad_for(own.duration)
    frames = np.flatnonzero(near & good & np.isfinite(phot.aperture_px) & np.isfinite(transforms).all(axis=(1, 2)))
    if frames.size > MAX_EXPOSURES:
        frames = frames[np.linspace(0, frames.size - 1, MAX_EXPOSURES).round().astype(int)]
    names = {"R": "red", "G": "green", "B": "blue"}
    nothing = [Seen(names[p], math.nan, math.nan, UNCLEAR) for p in planes]
    if frames.size < tm.MIN_IN + tm.MIN_OUT:
        return nothing
    weight = np.where(np.arange(len(phot.comp_weight)) == star, 0.0, phot.comp_weight)
    rows = np.concatenate([[star], np.argsort(-weight, kind="stable")[: min(COMPARISONS, int((weight > 0).sum()))]])
    xs, ys = inverse_positions(transforms[frames], phot.x_ref[rows], phot.y_ref[rows])
    flux, err = (np.full((len(planes), rows.size, frames.size), np.nan) for _ in range(2))
    ok = np.zeros(flux.shape, dtype=bool)
    bad = int(PhotFlag.SATURATED | PhotFlag.NEAR_EDGE)
    for j, i in enumerate(frames):
        progress(j / frames.size)
        try:
            read_now = read(exposures[int(phot.exposure_ids[i])], planes)
        except (FitsReadError, OSError, KeyError):
            continue
        width = float(phot.fwhm[i]) if np.isfinite(phot.fwhm[i]) else float(np.nanmedian(phot.fwhm))
        sizes = np.array([max(MIN_APERTURE_PX, k * width) for k in APERTURE_FACTORS])
        k = int(np.argmin(np.abs(sizes - phot.aperture_px[i])))
        for p, plane in enumerate(planes):
            f = read_now[plane]
            got = measure_frame(f.data, f.saturated, xs[:, j], ys[:, j], width, 1.0, 0.0, np.full(rows.size, 1.0))
            flux[p, :, j], err[p, :, j] = got.flux[k], got.err[k]
            ok[p, :, j] = np.isfinite(got.flux[k]) & ((got.flags[k] & bad) == 0)
    out = []
    for p, plane in enumerate(planes):
        y, w = relative(flux[p], err[p], ok[p])
        depth, e = depth_at(phot.jd_utc_mid[frames], y, w, labels[frames], 0, own) if w[0].any() else (math.nan, math.nan)
        out.append(compare(own, names[plane], depth, e))
    return out


def reading(own_colour: str, own: Box, seen: Sequence[Seen]) -> tuple[str, list[str]]:
    """(what it means for the rating: "lower", "same" or "", the sentences)."""
    def depths(items: Sequence[Seen]) -> str:
        return ", ".join(f"{s.colour} {s.depth:.2%} +/- {s.err:.2%}" for s in items)

    by = {v: [s for s in seen if s.verdict == v] for v in (SAME, MISSES, OTHER, UNCLEAR)}
    here = f"{own_colour} {own.depth:.2%} +/- {own.err:.2%}"
    text = []
    if by[MISSES]:
        text.append(f"The dip is missing in another colour that should show it: {here}, but {depths(by[MISSES])}. A planet dims all colours.")
    if by[OTHER]:
        text.append(f"The dip has clearly different depths: {here}, but {depths(by[OTHER])}. Two stars of different colours do that, a planet hardly.")
    if by[SAME]:
        text.append(f"The same dip shows in other colours: {here}, {depths(by[SAME])}. Some double stars do that too, so the rating is not raised.")
    if by[UNCLEAR]:
        text.append(f"Too noisy, or not measured, to tell whether the dip shows in {', '.join(s.colour for s in by[UNCLEAR])}.")
    return ("lower" if by[MISSES] or by[OTHER] else "same" if by[SAME] else ""), text
