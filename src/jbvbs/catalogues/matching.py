"""Geometry and arithmetic for comparing a measured position with catalogue entries. Pure Python."""

from __future__ import annotations

import math
from dataclasses import dataclass

J2000_JD = 2451545.0
DAYS_PER_YEAR = 365.25
SOLAR_PARALLAX_ARCSEC = 8.794  # Earth's equatorial radius seen from 1 au
# How far a measured star may lie from its catalogue place. A plate solution without a distortion model is
# typically good to about a pixel near the centre and worse in the corners, hence three pixels.
RADIUS_PIXELS = 3.0
MIN_RADIUS_ARCSEC = 3.0
MAX_RADIUS_ARCSEC = 20.0
UNKNOWN_SCALE_RADIUS_ARCSEC = 10.0


def separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle distance in arcseconds (Vincenty form: accurate for tiny and for large angles)."""
    a1, d1, a2, d2 = (math.radians(v) for v in (ra1, dec1, ra2, dec2))
    da = a2 - a1
    y = math.hypot(
        math.cos(d2) * math.sin(da),
        math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(da),
    )
    x = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(da)
    return math.degrees(math.atan2(y, x)) * 3600.0


def julian_year(jd: float) -> float:
    return 2000.0 + (jd - J2000_JD) / DAYS_PER_YEAR


def move(ra: float, dec: float, pm_ra: float | None, pm_dec: float | None, years: float) -> tuple[float, float]:
    """Position after `years` of proper motion (mas/yr, pm_ra already multiplied by cos dec).

    Linear in the tangent plane, which is ample for the few arcseconds involved. Unknown motion moves nothing.
    """
    if pm_ra is None or pm_dec is None:
        return ra, dec
    new_dec = max(-90.0, min(90.0, dec + pm_dec * years / 3.6e6))
    cos = math.cos(math.radians(dec))
    if abs(cos) < 1e-6:
        return ra, new_dec
    return (ra + pm_ra * years / 3.6e6 / cos) % 360.0, new_dec


def match_radius_arcsec(pixel_scale: float | None, fwhm_arcsec: float | None = None) -> float:
    """Largest separation still called the same star: three pixels, or the star's own width if that is larger."""
    if pixel_scale is None or not math.isfinite(pixel_scale) or pixel_scale <= 0:
        r = UNKNOWN_SCALE_RADIUS_ARCSEC
    else:
        r = RADIUS_PIXELS * pixel_scale
    if fwhm_arcsec is not None and math.isfinite(fwhm_arcsec):
        r = max(r, fwhm_arcsec)
    return min(MAX_RADIUS_ARCSEC, max(MIN_RADIUS_ARCSEC, r))


def chance_probability(n_sources: int, field_radius_arcsec: float, separation: float) -> float:
    """Chance that at least one unrelated source lies this close, for the density found around the position.

    Poisson: 1 - exp(-n (separation / field radius)^2). The matched source itself is counted in n, so the
    result errs on the high side.
    """
    if n_sources <= 0 or field_radius_arcsec <= 0:
        return 0.0
    return 1.0 - math.exp(-n_sources * (max(0.0, separation) / field_radius_arcsec) ** 2)


def sexagesimal_degrees(text: str, hours: bool) -> float | None:
    """"+00 28 46.149" -> degrees; None if it is not three numbers."""
    parts = text.strip().replace(":", " ").split()
    if len(parts) != 3:
        return None
    try:
        a, b, c = (abs(float(p)) for p in parts)
    except ValueError:
        return None
    value = a + b / 60 + c / 3600
    if parts[0].startswith("-"):  # also true for "-00"
        value = -value
    return value * 15.0 if hours else value


@dataclass(slots=True, frozen=True)
class PredictedEvent:
    epoch: int  # whole cycles since the published reference time
    mid: float  # same time system as the reference time
    sigma: float  # 1 sigma, days
    overlaps: bool  # the nominal event itself touches the observed interval


def predict_events(
    t0: float, t0_err: float, period: float, period_err: float, duration: float, start: float, end: float
) -> list[PredictedEvent]:
    """Published events that may touch [start, end], allowing two sigma of timing error on either side.

    The error of cycle n is sqrt(sigma_t0^2 + (n sigma_P)^2), which treats the two as independent. When it
    reaches half a period the phase is unknown: the nearest event to the middle is returned with its large error
    so the caller can say so.
    """
    if not (period > 0 and end >= start) or not all(map(math.isfinite, (t0, period, start, end))):
        return []

    def sigma(n: int) -> float:
        return math.hypot(t0_err, n * period_err)

    n_mid = round(((start + end) / 2 - t0) / period)
    if sigma(n_mid) >= period / 2:
        mid = t0 + n_mid * period
        return [PredictedEvent(n_mid, mid, sigma(n_mid), False)]
    margin = duration / 2 + 2 * max(sigma(n_mid), sigma(round((start - t0) / period)), sigma(round((end - t0) / period)))
    first = math.ceil((start - margin - t0) / period)
    last = math.floor((end + margin - t0) / period)
    out = []
    for n in range(first, min(last, first + 999) + 1):
        mid = t0 + n * period
        out.append(PredictedEvent(n, mid, sigma(n), start - duration / 2 <= mid <= end + duration / 2))
    return out
