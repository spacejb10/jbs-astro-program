"""Star detection and shape measurement with SEP, and the per-frame quality numbers derived from it.

Raw ASIAIR subs are not dark-subtracted, so hot pixels are detected along with stars. Every detection is kept,
because engines looking for cosmic rays and defects need them; ``star_like`` picks out the ones that behave like
starlight, and only those feed the quality figures and the registration.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import sep
from scipy.spatial import cKDTree

from ..core.errors import FitsReadError
from ..core.models import Exposure
from ..native import stars
from . import background
from .types import SOURCE_DTYPE, Frame, FrameProducts

log = logging.getLogger("jbvbs.imaging")

# 5 sigma after matched filtering with at least 5 connected pixels: over 26 million pixels pure noise yields only
# a handful of 5-sigma values, and the need for 5 touching pixels removes those.
THRESHOLD_SIGMA = 5.0
MIN_AREA = 5
MAX_SOURCES = 5000  # brightest kept per frame: bounds memory for thousands of frames of the Milky Way

# A hot pixel or cosmic-ray hit puts nearly all its light in one pixel: share ~1 and, because half of a uniform
# pixel lies within 0.4 px of its centre, a measured FWHM of ~0.8 px. The sharpest real case is a short refractor
# with a colour camera: FWHM 2 raw px is 1 px on the green plane, with at most ~58 % of the light in one pixel.
_MAX_PEAK_SHARE = 0.75
_MIN_STAR_FWHM = 1.0
_MIN_CLEAN = 5  # fewer stars than this give no meaningful median

_PIXSTACK_MAX = 2_000_000  # about 80 MB inside SEP
_SUB_OBJECTS = 4096


def _set_limits(n_pixels: int) -> None:
    sep.set_extract_pixstack(int(min(_PIXSTACK_MAX, max(300_000, n_pixels // 10))))
    sep.set_sub_object_limit(_SUB_OBJECTS)


def _extract(sub: np.ndarray, rms: np.ndarray, mask: np.ndarray | None, notes: list[str]) -> np.ndarray:
    """SEP extraction; when its buffers overflow (bright nebula, dense field) the threshold is doubled."""
    _set_limits(sub.size)
    threshold = THRESHOLD_SIGMA
    for _ in range(5):
        try:
            found = stars.extract(sub, threshold, rms, mask, MIN_AREA)
        except MemoryError:
            raise
        except Exception as exc:  # SEP raises plain Exception for its internal limits
            if "overflow" not in str(exc) and "buffer full" not in str(exc) and "limit" not in str(exc):
                raise
            threshold *= 2
            continue
        if threshold > THRESHOLD_SIGMA:
            notes.append(
                f"So many pixels are above the sky (nebula, gradient or crowding) that the detection threshold was "
                f"raised from {THRESHOLD_SIGMA:g} to {threshold:g} sigma; faint stars are missing from this frame."
            )
        return found
    raise FitsReadError("Star detection failed: too much of the image is brighter than the sky background.")


def aperture_radius(fwhm: float) -> float:
    """Radius of the circle in which the fluxes of the source list are measured."""
    return float(np.clip(1.5 * fwhm, 3.0, 15.0)) if np.isfinite(fwhm) else 4.0


def detect(
    sub: np.ndarray,
    rms: np.ndarray,
    invalid: np.ndarray | None,
    saturated: np.ndarray | None,
    gain: float | None,
    notes: list[str],
    limit: int = MAX_SOURCES,
) -> np.ndarray:
    """Sources in a background-subtracted float32 image, brightest first, as SOURCE_DTYPE.

    ``invalid`` (NaN) pixels are masked. Saturated pixels are not: masking them would cut the core out of a bright
    star and break it into a ring of false detections. Such stars are flagged ``saturated`` instead.
    ``gain`` is electrons per ADU of this plane; without it flux errors contain sky noise only.
    """
    found = _extract(sub, rms, invalid, notes)
    if len(found) == 0:
        return np.empty(0, SOURCE_DTYPE)
    if len(found) > limit:
        found = found[np.argsort(-found["flux"], kind="stable")[:limit]]
    x, y = found["x"].astype(np.float64), found["y"].astype(np.float64)

    # Half-flux radius inside 6 rms semi-axes (SExtractor's own choice of "all the light"). For a Gaussian the
    # half-flux radius is sigma * sqrt(2 ln 2), which is exactly half the FWHM, hence FWHM = 2 r50. Unlike a
    # moment-based width it hardly depends on how deep the detection isophote reached.
    r_max = np.clip(6.0 * found["a"], 4.0, 40.0)
    r50, r_flag = stars.flux_radius(sub, x, y, r_max, 0.5, invalid, 5)
    fwhm = np.where(np.isfinite(r50) & (r50 > 0), 2.0 * r50, np.nan)

    # Windowed centroids are close to the precision limit; fall back to the barycentre where they wander off.
    sigma = np.where(np.isfinite(fwhm), fwhm, 3.0) / 2.3548
    xw, yw, w_flag = stars.winpos(sub, x, y, sigma, invalid)
    moved = np.hypot(xw - x, yw - y)
    good = np.isfinite(xw) & np.isfinite(yw) & (w_flag & ~sep.APER_HASMASKED == 0)
    good &= moved <= np.maximum(1.0, np.nan_to_num(fwhm, nan=0.0))
    x, y = np.where(good, xw, x), np.where(good, yw, y)

    # One aperture for the whole frame keeps fluxes comparable from star to star: 1.5 FWHM holds over 99 % of a
    # Gaussian profile. The typical width comes from detections that are not single-pixel spikes.
    wide = fwhm[np.isfinite(fwhm) & (fwhm > _MIN_STAR_FWHM)]
    radius = aperture_radius(float(np.median(wide)) if len(wide) else math.nan)
    flux, flux_err, _ = stars.sum_circle(sub, x, y, radius, err=rms, mask=invalid, gain=gain, subpix=5)

    out = np.zeros(len(found), SOURCE_DTYPE)
    out["x"], out["y"], out["flux"], out["flux_err"], out["fwhm"] = x, y, flux, flux_err, fwhm
    for name in ("peak", "a", "b", "theta", "npix", "flag"):
        out[name] = found[name]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["snr"] = np.where(flux_err > 0, flux / flux_err, 0.0)
    if saturated is not None:
        rows, cols = np.nonzero(saturated)
        if len(rows):
            distance, _ = cKDTree(np.column_stack([cols, rows])).query(np.column_stack([x, y]))
            out["saturated"] = distance <= radius
    return out[np.argsort(-out["flux"], kind="stable")]


def star_like(s: np.ndarray, min_snr: float = 10.0) -> np.ndarray:
    """Mask of detections whose light is spread like a star's rather than sitting in one hot pixel."""
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(s["flux"] > 0, s["peak"] / s["flux"], np.inf)
    return (s["fwhm"] > _MIN_STAR_FWHM) & (share < _MAX_PEAK_SHARE) & (s["snr"] >= min_snr)


def clean_stars(s: np.ndarray) -> np.ndarray:
    """Mask of stars fit for judging focus and tracking: isolated, unsaturated, well detected, not streaks."""
    ok = star_like(s, 20.0) & ~s["saturated"] & (s["flag"] == 0) & (s["a"] > 0)
    # Only very long shapes are refused (trails, edge-on galaxies). A tighter roundness cut would hide the
    # tracking errors that the ellipticity is meant to reveal.
    ok &= s["b"] > 0.4 * s["a"]
    if ok.sum() >= _MIN_CLEAN:  # drop galaxies and close pairs, which are wider than the stars
        width = s["fwhm"][ok]
        centre = np.median(width)
        spread = max(1.4826 * np.median(np.abs(width - centre)), 0.05 * centre)
        ok &= np.abs(s["fwhm"] - centre) <= 4 * spread
    return ok


def shape_summary(s: np.ndarray) -> tuple[float, float, float]:
    """(median FWHM, median ellipticity, common elongation angle). NaN where the stars cannot tell."""
    stars = s[clean_stars(s)]
    if len(stars) < _MIN_CLEAN:
        return float("nan"), float("nan"), float("nan")
    fwhm = float(np.median(stars["fwhm"]))
    ellipticity = float(np.median(1.0 - stars["b"] / stars["a"]))
    # An axis repeats every 180 degrees, so angles are doubled before averaging. Rayleigh's test, exp(-n R^2),
    # asks if they cluster at all (1 in 1000 by chance); R >= 0.3 asks that the shared direction dominates.
    mean = np.mean(np.exp(2j * stars["theta"].astype(np.float64)))
    strength = abs(mean)
    significant = strength >= 0.3 and np.exp(-len(stars) * strength**2) < 1e-3
    return fwhm, ellipticity, float(np.angle(mean) / 2) if significant else float("nan")


def plane_gain(exposure: Exposure, plane: str) -> float | None:
    """Electrons per ADU of the analysis plane. Averaging two green pixels doubles the electrons per ADU."""
    if exposure.egain is None:
        return None
    return exposure.egain * (2.0 if plane == "G" and exposure.bayer_pattern else 1.0)


NATIVE_STEPS = (2, 4, 8, 16)  # factors by which 15- to 12-bit values are multiplied to fill 16 bits


def adu_step(data: np.ndarray, averaged: bool) -> int | None:
    """Spacing of the stored values (4 for 14-bit data scaled to 16 bits, 16 for 12-bit data).

    averaged: values are means of two pixels, so twice the value is an integer. None if the values are not
    whole numbers, i.e. the file was calibrated or stacked.
    """
    flat = np.ravel(data)
    sample = flat[:: max(1, flat.size // 20000)].astype(np.float64) * (2 if averaged else 1)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0 or not np.array_equal(sample, np.rint(sample)):
        return None
    step = int(np.gcd.reduce(np.abs(sample).astype(np.int64)))
    return step or None


def measure_frame(frame: Frame) -> tuple[FrameProducts, list[str]]:
    """Background, sources and quality of one frame, plus notes about anything unusual. ``frame`` is unchanged."""
    data, notes = frame.data, []
    invalid = ~np.isfinite(data)
    has_invalid = bool(invalid.any())
    if has_invalid and invalid.mean() > 0.5:
        raise FitsReadError("More than half of the pixels have no value.")
    work = np.where(invalid, np.float32(0), data) if has_invalid else data
    # The sky estimate ignores clipped pixels as well as missing ones.
    ignore = invalid | frame.saturated if frame.saturated is not None else (invalid if has_invalid else None)
    if ignore is not None and ignore.mean() > 0.5:
        raise FitsReadError("More than half of the image is saturated or has no value.")
    sky = background.fit(work, ignore)
    if not np.isfinite(sky.globalrms) or sky.globalrms <= 0:
        raise FitsReadError("The image is completely uniform: there is no sky noise to measure against.")
    full = sky.back(dtype=np.float32)
    mesh = background.sample(full)
    sub = np.subtract(work, full, out=full)  # reuses the map's memory
    if has_invalid:
        sub[invalid] = 0
    rms = sky.rms(dtype=np.float32)
    rms_mesh = background.sample(rms)
    # A box of identical pixels has zero noise, which would make every pixel in it a detection.
    np.maximum(rms, np.float32(0.1 * sky.globalrms), out=rms)
    del work, ignore
    # EGAIN normally refers to native ADC units, so padded 12/14-bit values need it divided by the padding factor.
    # Where a program already did that, the errors come out too large rather than too small.
    step = frame.step or adu_step(data, frame.scale == 2 and frame.plane == "G") or 1
    step = step if step in NATIVE_STEPS else 1
    gain = plane_gain(frame.exposure, frame.plane)
    found = detect(
        sub,
        rms,
        invalid if has_invalid else None,
        frame.saturated,
        None if gain is None else gain / step,
        notes,
    )
    fwhm, ellipticity, theta = shape_summary(found)
    e = frame.exposure
    products = FrameProducts(
        exposure_id=e.id if e.id is not None else -1,
        plane=frame.plane,
        scale=frame.scale,
        shape=(data.shape[0], data.shape[1]),
        bkg_median=float(sky.globalback),
        bkg_rms=float(sky.globalrms),
        bkg_mesh=mesh,
        rms_mesh=rms_mesh,
        sources=found,
        fwhm_px=fwhm,
        ellipticity=ellipticity,
        theta=theta,
        n_saturated_px=int(frame.saturated.sum()) if frame.saturated is not None else 0,
        saturation_adu=float(frame.saturation_adu),
        adu_step=step,
    )
    if len(found) == MAX_SOURCES:
        notes.append(f"Only the {MAX_SOURCES} brightest detections of this crowded frame are kept.")
    return products, notes


def registration_list(s: np.ndarray, limit: int = 1000) -> np.ndarray:
    """Indices of the detections used for alignment, brightest first.

    Hot pixels must stay out: they sit still on the sensor, so in dithered data they would vote for "no shift".
    Saturated stars have poorer centroids and are used only when there are few others.
    """
    ok = star_like(s) & (s["b"] > 0.3 * s["a"])
    good = np.flatnonzero(ok & ~s["saturated"])
    return good[:limit] if len(good) >= 20 else np.flatnonzero(ok)[:limit]
