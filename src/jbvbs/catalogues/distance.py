"""From catalogue numbers to distances in light years, always with the way it was worked out and how sure it is.

For far galaxies "distance" has several meanings, because space expands while the light is on its way. The one used here
is the light travel time: how many years the light needed. It is also how long ago the light left. Real sizes need
another one, the angular diameter distance, which is kept beside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

H0 = 70.0  # km/s per megaparsec
OMEGA_M = 0.3  # share of matter; the rest is dark energy, and space is flat
C = 299792.458  # km/s
LY_PER_PC = 3.261564
MLY_PER_MPC = LY_PER_PC
OWN_MOTION = 300.0  # km/s: galaxies also move through space, which changes their redshift by about this much
MAX_ERROR = 0.5  # a distance less certain than this is not shown
FAR = 0.01  # redshift from which the kinds of distance differ by more than one percent
MAX_Z = 20.0
ASSUMPTIONS = (
    f"Light travel time, for a flat universe with a Hubble constant of {H0:.0f} km/s per megaparsec, "
    f"{OMEGA_M:.0%} matter and {1 - OMEGA_M:.0%} dark energy. Other accepted values change it by a few percent."
)
ARCMIN = math.pi / 180 / 60

MEASURED, REDSHIFT, COLOURS, PARALLAX, PUBLISHED = "measured", "redshift", "colours", "parallax", "published"


@dataclass(slots=True, frozen=True)
class Distance:
    years: float  # light travel time in years, the same number as the distance in light years
    ruler: float  # light years: angle times this is the real size
    error: float | None  # as a share of the distance
    how: str
    kind: str
    far: bool = False  # far enough that it must be called a light travel time


def _path(z: float) -> tuple[float, float]:
    """(light travel time, comoving distance) in units of c / H0 up to redshift z."""
    a = np.linspace(0.0, math.log1p(z), 2001)
    e = np.sqrt(OMEGA_M * np.exp(3 * a) + 1 - OMEGA_M)
    return float(np.trapezoid(1 / e, a)), float(np.trapezoid(np.exp(a) / e, a))


def _hubble_length() -> float:
    return C / H0 * 1e6 * LY_PER_PC  # light years


def from_redshift(z: float | None, error: float | None = None, colours: bool = False, source: str = "") -> Distance | None:
    """None where a redshift says nothing useful about the distance. ``z`` is relative to the cosmic background if known."""
    if z is None or not 0 < z < MAX_Z:
        return None
    share = math.hypot(OWN_MOTION / C, error or 0.0) / z
    if share > MAX_ERROR:
        return None
    travel, comoving = _path(z)
    if colours:
        how = f"Estimated from the galaxy's colours (photometric redshift {z:.3f}), so it is only rough."
    else:
        how = f"From how far its light is stretched (redshift {z:.4f})."
    if source:
        how += f" {source}."
    unit = _hubble_length()
    return Distance(travel * unit, comoving * unit / (1 + z), share, how, COLOURS if colours else REDSHIFT, z >= FAR)


def seen_from_rest(z: float, ra: float, dec: float) -> float:
    """A redshift as it is measured from the Sun, freed from the Sun's own motion against the cosmic background (Planck 2018: 369.82 km/s)."""
    a, d, a0, d0 = (math.radians(v) for v in (ra, dec, 167.942, -6.944))
    towards = math.sin(d) * math.sin(d0) + math.cos(d) * math.cos(d0) * math.cos(a - a0)
    return (1 + z) * (1 + 369.82 / C * towards) - 1


def from_modulus(modulus: float, error: float | None, method: str, z: float | None = None) -> Distance | None:
    """From a published distance modulus: how much fainter things look there than at 10 parsecs."""
    share = None if error is None else error * math.log(10) / 5
    if share is not None and share > MAX_ERROR:
        return None
    light = 10 ** (modulus / 5 + 1) * LY_PER_PC  # luminosity distance
    ruler, years = light, light
    if z is not None and 0 < z < MAX_Z:  # the same place, expressed as travel time and as a ruler
        travel, comoving = _path(z)
        years, ruler = light * travel / (comoving * (1 + z)), light / (1 + z) ** 2
    return Distance(years, ruler, share, f"Measured without the redshift: {method}.", MEASURED, z is not None and z >= FAR)


def from_parsecs(pc: float | None, low: float | None, high: float | None, how: str, kind: str = PUBLISHED) -> Distance | None:
    """``low`` and ``high`` are the ends of the usual 68 % range, if stated."""
    if pc is None or pc <= 0:
        return None
    share = None if low is None or high is None else max(0.0, high - low) / 2 / pc
    if share is not None and share > MAX_ERROR:
        return None
    return Distance(pc * LY_PER_PC, pc * LY_PER_PC, share, how, kind)


def better(a: Distance | None, b: Distance | None) -> Distance | None:
    """The more certain of two. One without a stated error counts as uncertain."""
    if a is None or b is None:
        return a or b
    return min(a, b, key=lambda d: MAX_ERROR if d.error is None else d.error)


def real_size(d: Distance | None, arcmin: float | None) -> float | None:
    """Light years across."""
    return None if d is None or arcmin is None or arcmin <= 0 else d.ruler * arcmin * ARCMIN


# ---- in words ----------------------------------------------------------------------------------
def _figures(value: float, error: float | None) -> str:
    """No more figures than the error allows: two, or three when it is known to 3 %."""
    figures = 3 if error is not None and error <= 0.03 else 2
    rounded = float(f"{value:.{figures}g}")
    return f"{rounded:,.0f}" if rounded >= 10 ** (figures - 1) else f"{rounded:.{figures}g}"


def number(value: float, error: float | None = None) -> str:
    for size, word in ((1e9, " billion"), (1e6, " million")):
        if float(f"{value:.2g}") >= size:
            return _figures(value / size, error) + word
    return _figures(value, error)


def distance_text(d: Distance | None) -> str:
    return "Not known" if d is None else f"{'about ' if d.kind == COLOURS else ''}{number(d.years, d.error)} light years"


def left_text(d: Distance | None) -> str:
    return "Not known" if d is None else f"{'About ' if d.error is None or d.error > 0.03 else ''}{number(d.years, d.error)} years ago"


def size_text(light_years: float | None) -> str:
    return "Not known" if light_years is None else f"About {number(light_years)} light years across"


def error_text(d: Distance | None) -> str:
    if d is None:
        return ""
    return "Its uncertainty is not stated." if d.error is None else f"Uncertain by about {max(1, round(d.error * 100))} %."
