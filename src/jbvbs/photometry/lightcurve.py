"""Turn one row of a PhotometrySet into a stored, plottable LightCurve."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.models import LightCurve
from ..imaging.types import FrameGroup, FrameProducts, PhotFlag, PhotometrySet
from . import timing
from .differential import MAX_COMPARISON, nanmedian, noise_floor, usable
from .measure import inverse_positions, stack_transforms

if TYPE_CHECKING:
    from ..imaging.products import ProductStore

UNUSUAL_SIGMA = 4.0  # two-sided Gaussian chance 6e-5 per point, so about 0.02 points in a curve of 300
MAX_LISTED_COMPARISON = MAX_COMPARISON  # all of them, so that the correction can be repeated


def curve_key(phot: PhotometrySet, star_index: int) -> str:
    return f"{phot.group_key}:star{int(phot.star_ids[star_index])}"


def to_list(a: np.ndarray) -> list[float | None]:
    """Gaps become None, never a number."""
    return [float(v) if np.isfinite(v) else None for v in np.asarray(a, dtype=float)]


def raw_position(phot: PhotometrySet, x: float, y: float) -> tuple[float, float]:
    k = (phot.scale - 1) / 2
    return float(x) * phot.scale + k, float(y) * phot.scale + k


def raw_track(
    phot: PhotometrySet, star_index: int, frames: dict[int, FrameProducts]
) -> tuple[np.ndarray, np.ndarray]:
    """The star's expected RAW position in every exposure ([N], [N]), NaN where the frame is not registered."""
    t = stack_transforms(frames, [int(i) for i in phot.exposure_ids], phot.reference_id)
    x, y = inverse_positions(t, phot.x_ref[star_index : star_index + 1], phot.y_ref[star_index : star_index + 1])
    k = (phot.scale - 1) / 2
    return x[0] * phot.scale + k, y[0] * phot.scale + k


def percentile_range(values: np.ndarray, low: float = 5.0, high: float = 95.0) -> float:
    """Spread between two percentiles; less affected by single bad points than max - min."""
    v = values[np.isfinite(values)]
    return float(np.percentile(v, high) - np.percentile(v, low)) if v.size >= 3 else float("nan")


def error_scale(phot: PhotometrySet) -> np.ndarray:
    """[M] factor by which noise-model errors must be multiplied to match real scatter at each brightness."""
    good = usable(phot.flags, phot.flux)
    level = nanmedian(np.where(good, phot.flux, np.nan), axis=1)
    floor = noise_floor(level, phot.rms, phot.expected_rms)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = floor / phot.expected_rms
    return np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)


def unusual_points(rel: np.ndarray, err: np.ndarray, good: np.ndarray, scale: float) -> list[int]:
    """Usable points further than UNUSUAL_SIGMA rescaled errors from the star's median."""
    if not good.any():
        return []
    centre = float(np.median(rel[good]))
    with np.errstate(divide="ignore", invalid="ignore"):
        far = good & (np.abs(rel - centre) > UNUSUAL_SIGMA * scale * err)
    return [int(i) for i in np.flatnonzero(far)]


def flag_names(value: int) -> str:
    names = [f.name.lower().replace("_", " ") for f in PhotFlag if f and f.name and int(value) & int(f)]
    return ", ".join(names) or "ok"


def comparison_list(phot: PhotometrySet, star_index: int) -> list[dict[str, Any]]:
    """The comparison stars used for this star, heaviest first; weights are shares without the star itself."""
    w = phot.comp_weight.astype(float).copy()
    w[star_index] = 0.0
    total = w.sum()
    if not total > 0:
        return []
    out = []
    for i in np.argsort(-w, kind="stable")[:MAX_LISTED_COMPARISON]:
        if w[i] <= 0:
            break
        x, y = raw_position(phot, phot.x_ref[i], phot.y_ref[i])
        rms = float(phot.rms[i])
        out.append(
            {
                "id": int(phot.star_ids[i]),
                "x": round(x, 2),
                "y": round(y, 2),
                "weight": float(w[i] / total),
                "rms": rms if np.isfinite(rms) else None,
            }
        )
    return out


def make_lightcurve(
    phot: PhotometrySet,
    star_index: int,
    group: FrameGroup,
    products: ProductStore,
    frames: dict[int, FrameProducts] | None = None,
    scale: float | None = None,
) -> LightCurve:
    """Every exposure of the group appears; unmeasured ones are gaps with a flag.

    `frames` (from products.register) and `scale` (from error_scale) can be passed to avoid repeating that work
    for every star.
    """
    s = int(star_index)
    if frames is None:
        frames = products.register(group, lambda f, m="": None)
    if scale is None:
        scale = float(error_scale(phot)[s])
    rel, err, flags = phot.rel_flux[s], phot.rel_flux_err[s], phot.flags[s]
    good = usable(flags, rel) & np.isfinite(err)
    x_raw, y_raw = raw_position(phot, phot.x_ref[s], phot.y_ref[s])
    xs, ys = raw_track(phot, s, frames)
    ra = float(phot.ra[s]) if np.isfinite(phot.ra[s]) else None
    dec = float(phot.dec[s]) if np.isfinite(phot.dec[s]) else None

    # The set holds BJD for the field centre. A star a degree away can differ by seconds, so use its own position.
    bjd, note = phot.bjd_tdb, phot.time_note
    if ra is not None and dec is not None:
        site = timing.resolve_site(group.exposures, getattr(products, "settings", None))
        own = timing.to_bjd_tdb(phot.jd_utc_mid, ra, dec, site)
        if own is not None:
            bjd, note = own, timing.time_note(ra, dec, site, position="star's own position")
    elif np.isfinite(bjd).any():
        note += (
            " The star may lie away from the field centre, which adds up to "
            f"{timing.field_offset_error_s(1.0):.1f} s per degree."
        )

    values = rel[good]
    amplitude = percentile_range(values)
    faint = float(np.percentile(values, 5)) if values.size >= 3 else float("nan")
    bright = float(np.percentile(values, 95)) if values.size >= 3 else float("nan")
    magnitude = 2.5 * float(np.log10(bright / faint)) if faint > 0 and bright > 0 else None
    stats: dict[str, float | int | str | None] = {
        "n_points": int(np.isfinite(rel).sum()),
        "n_used": int(good.sum()),
        "n_flagged_or_missing": int(rel.size - good.sum()),
        "median_error": float(np.median(err[good])) if good.any() else None,
        "rms": float(phot.rms[s]),
        "expected_rms": float(phot.expected_rms[s]),
        "error_scale": float(scale),
        "amplitude_5_95": amplitude,
        "amplitude_5_95_mag": magnitude,
        "is_comparison_star": "yes" if phot.comp_weight[s] > 0 else "no",
    }
    return LightCurve(
        key=curve_key(phot, s),
        label=f"Star {int(phot.star_ids[s])} at raw pixel ({x_raw:.0f}, {y_raw:.0f})",
        exposure_ids=[int(i) for i in phot.exposure_ids],
        jd_utc_mid=[float(t) for t in phot.jd_utc_mid],
        rel_flux=to_list(rel),
        rel_flux_err=to_list(err),
        flags=[int(f) for f in flags],
        bjd_tdb=to_list(bjd) if np.isfinite(bjd).any() else [],
        time_note=note,
        filter=phot.filter,
        plane=phot.plane,
        x=x_raw,
        y=y_raw,
        ra_deg=ra,
        dec_deg=dec,
        reference_exposure_id=phot.reference_id,
        comparison_stars=comparison_list(phot, s),
        highlighted=unusual_points(rel, err, good, scale),
        aux={
            "airmass": to_list(phot.airmass),
            "fwhm": to_list(phot.fwhm),
            "sky": to_list(phot.sky),
            "zero_point": to_list(phot.zero_point),
            "raw_flux": to_list(phot.flux[s]),
            "x": to_list(xs),
            "y": to_list(ys),
        },
        stats={k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in stats.items()},
    )
