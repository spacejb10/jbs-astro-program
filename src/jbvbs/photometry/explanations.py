"""The ordinary causes of a change in brightness, and what the data say about each of them.

No test is made here. The modules hand over what their own tests found; this file puts it into one list with the
same causes in the same order for every candidate. "unlikely" is only ever written for a test that was really made
and passed. It does not mean "excluded".
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

from ..core.models import LightCurve
from ..imaging.types import PhotFlag, PhotometrySet
from .measure import BLEND_FRACTION, HOT_PIXELS_FOUND
from .variability import RHO_NOTABLE, Correlation, SplitCheck

if TYPE_CHECKING:
    from .transit_model import Checks


class Cause(StrEnum):
    """In the order shown to the user."""

    CLOUD = "Thin cloud or changing transparency"
    SKY = "Changing sky brightness"
    AIRMASS = "Airmass (height above the horizon)"
    COMPARISON = "Unstable comparison stars"
    TRACKING = "Tracking or guiding (movement on the sensor)"
    FOCUS = "Focus or seeing (star width)"
    FLIP = "Meridian flip or change of pointing"
    DEFECT = "Hot, unstable or defective pixel"
    SATURATION = "Saturation"
    BORDER = "Edge of the image"
    BLEND = "Light from a neighbouring star"
    NOISE = "Noise that only looks like a change"
    BINARY = "Eclipsing binary star"
    COVERAGE = "Too few measurements or incomplete coverage"


# Names of the measured quantities as used by the tests of both modules.
QUANTITY = {
    "airmass": Cause.AIRMASS,
    "star width (FWHM)": Cause.FOCUS,
    "sky brightness": Cause.SKY,
    "transparency (zero point)": Cause.CLOUD,
    "x position on the sensor": Cause.TRACKING,
    "y position on the sensor": Cause.TRACKING,
}
NOT_MEASURED = {
    Cause.AIRMASS: "The airmass is unknown, because the observing site or the sky position is missing, or it hardly changed.",
    Cause.FOCUS: "There were too few measurements of the star width, or it did not change.",
    Cause.SKY: "There were too few measurements of the sky brightness, or it did not change.",
    Cause.CLOUD: "There were too few measurements of the transparency.",
    Cause.TRACKING: "There were too few measurements of the star's place on the sensor, or it did not move.",
}
MIN_OTHERS = 10  # other stars needed before "the others do not do it" says anything


@dataclass(slots=True)
class Concerns:
    """What the tests of one candidate found against it: the reasons for its rating, sorted by cause as well."""

    severe: list[str] = field(default_factory=list)
    minor: list[str] = field(default_factory=list)
    possible: dict[Cause, list[str]] = field(default_factory=dict)
    untested: dict[Cause, str] = field(default_factory=dict)

    def add(self, cause: Cause, text: str, severe: bool = False, why: str = "") -> None:
        """A weakness that lowers the rating. `why` replaces the text in the list of causes, to give the numbers."""
        (self.severe if severe else self.minor).append(text)
        self.mention(cause, why or text)

    def mention(self, cause: Cause, why: str) -> None:
        """Makes a cause possible without touching the rating."""
        self.possible.setdefault(cause, []).append(why)

    def missing(self, cause: Cause, text: str) -> None:
        """A test that could not be made, which is a weakness too."""
        self.minor.append(text)
        self.untested[cause] = text


def sentence(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else ".")


def checklist(
    concerns: Concerns, passed: Mapping[Cause, str], untested: Mapping[Cause, str]
) -> list[dict[str, str]]:
    """One entry per cause: a concern outweighs a missing test, and a missing test outweighs a passed one."""
    out = []
    for cause in Cause:
        if cause in concerns.possible:
            result, why = "possible", " ".join(sentence(t) for t in concerns.possible[cause])
        elif cause in concerns.untested or cause in untested or cause not in passed:
            text = concerns.untested.get(cause) or untested.get(cause) or "This module has no test for it"
            result, why = "not_tested", sentence(text)
        else:
            result, why = "unlikely", sentence(passed[cause])
        out.append({"cause": str(cause), "result": result, "why": why})
    return out


# ---- facts about the star that both modules use --------------------------------------------------------------
@dataclass(slots=True)
class Surroundings:
    """Circumstances of one star. None = not known."""

    hot_points: int | None = None  # exposures left out because of a hot pixel; None if none were looked for
    border_px: float | None = None  # smallest distance to the image border, raw pixels
    peak_share: float | None = None  # brightest pixel in the reference exposure / full scale
    full_scale_known: bool = False


def surroundings(
    phot: PhotometrySet, star: int, window: np.ndarray, x: np.ndarray, y: np.ndarray, size: tuple[int, int],
    peak_share: float | None, full_scale_known: bool,
) -> Surroundings:  # fmt: skip
    """`window` [N]: the exposures that matter. x, y [N]: raw positions. size: (width, height), 0 if unknown."""
    looked = any(HOT_PIXELS_FOUND in n for n in phot.notes)
    hot = int((((phot.flags[star] & int(PhotFlag.HOT_PIXEL)) != 0) & window).sum()) if looked else None
    width, height = size
    on = np.isfinite(x) & np.isfinite(y)
    border = None
    if width and height and on.any():
        border = float(np.minimum.reduce([x[on], y[on], width - 1 - x[on], height - 1 - y[on]]).min())
    return Surroundings(hot, border, peak_share, full_scale_known)


def border_text(distance_px: float | None) -> str:
    text = "the star comes close to the image border"
    if distance_px is None:
        return text
    return (
        f"{text} and leaves the image in some exposures"
        if distance_px < 0
        else f"{text}, at worst {distance_px:.0f} pixels"
    )


def _about_the_star(
    s: Surroundings, concerns: Concerns, passed: dict[Cause, str], untested: dict[Cause, str]
) -> None:
    if s.hot_points is None:
        untested[Cause.DEFECT] = "hot pixels could not be looked for in these exposures"
    elif s.hot_points:
        concerns.mention(
            Cause.DEFECT,
            f"a hot pixel lies in the star's aperture in {s.hot_points} exposure(s). Those are not used, but the pixel can "
            "disturb others by less than the measurement error",
        )
    else:
        passed[Cause.DEFECT] = (
            "the sensor was searched for hot pixels and none disturbs this star. A pixel that misbehaves only now and then "
            "would not be recognised"
        )
    if s.full_scale_known:
        peak = (
            f" and its brightest pixel in the reference exposure reaches {s.peak_share:.0%} of it"
            if s.peak_share
            else ""
        )
        passed[Cause.SATURATION] = f"no pixel of the star reaches full scale in any exposure{peak}"
    else:
        untested[Cause.SATURATION] = "the level at which this camera saturates is not known"
    if s.border_px is None:
        untested[Cause.BORDER] = "the size of the image or the star's place in it is not known"
    else:
        passed[Cause.BORDER] = f"the star stays at least {s.border_px:.0f} pixels away from the border"
    passed[Cause.BLEND] = (
        f"no other detected star adds more than {BLEND_FRACTION:.0%} to the light in the aperture. A companion too close to "
        "be seen separately cannot be excluded"
    )


# ---- transits ------------------------------------------------------------------------------------------------
def transit_checks(c: Checks, concerns: Concerns, star: Surroundings) -> list[dict[str, str]]:
    """`concerns` as returned by transit_model.judge for the same Checks."""
    passed: dict[Cause, str] = {}
    untested: dict[Cause, str] = {}
    _about_the_star(star, concerns, passed, untested)

    left: dict[Cause, list[str]] = {}
    for name, share in c.nuisance.items():
        left.setdefault(QUANTITY[name], []).append(
            f"{share:.0%} of the depth remains when {name} is fitted with the dip"
        )
    for cause, missing in NOT_MEASURED.items():
        if cause in left:
            passed[cause] = ", and ".join(left[cause])
        else:
            untested[cause] = missing
    if c.transparency_drop is None or c.others_tested < MIN_OTHERS:
        untested[Cause.CLOUD] = "there are too few other stars or transparency measurements to compare with"
    else:
        untested.pop(Cause.CLOUD, None)
        passed[Cause.CLOUD] = "; ".join([
            f"the sky's transparency changed by {-c.transparency_drop:+.1%} during the dip, and {c.others_dipping} of "
            f"{c.others_tested} other stars dip at the same time", *left.get(Cause.CLOUD, []),
        ])  # fmt: skip
    if c.half_depths is not None:
        passed[Cause.COMPARISON] = (
            f"two separate halves of the comparison stars give depths of {c.half_depths[0]:.2%} and {c.half_depths[1]:.2%}"
        )
    passed[Cause.FLIP] = "no meridian flip or break between runs falls at the start or end of the dip"
    passed[Cause.NOISE] = (
        f"the dip is {c.snr:.1f} times its uncertainty (limit {c.threshold:.1f}), slow noise included, and no tested star "
        "brightens as strongly"
    )
    often = "seen only once" if c.events < 2 else f"seen {c.events} times"
    edges = " A gap or break falls at its start or end." if c.gap_at_edge or c.flip_near_edge else ""
    passed[Cause.COVERAGE] = (
        f"{c.n_in} exposures lie inside the dip, {c.n_before} before and {c.n_after} after it.{edges} It was {often}"
    )

    shape = (
        "" if c.ingress is None else f", with {c.ingress:.0%} of the duration spent fading (50% = V shape),"
    )
    looks = f"A depth of {c.depth:.2%}{shape}"
    if c.odd_even_sigma is None or c.secondary_sigma is None:
        reason = "only one dip was seen" if c.events < 2 else "too few dips were seen"
        untested[Cause.BINARY] = (
            f"{reason}, so the depths of odd and even dips and a second eclipse half a period later cannot be compared. "
            f"{looks} can come from a planet or from a partial or blended eclipse"
        )
    elif c.ingress is None:
        untested[Cause.BINARY] = "the shape of the dip could not be measured"
    else:
        passed[Cause.BINARY] = (
            f"odd and even dips differ by {c.odd_even_sigma:.1f} sigma and the depth half a period later is "
            f"{c.secondary_sigma:+.1f} sigma. {looks} is possible for a planet. A binary blended with this star can still "
            "look like this"
        )
    return checklist(concerns, passed, untested)


# ---- variable stars ------------------------------------------------------------------------------------------
def variable_checks(
    concerns: Concerns, star: Surroundings, *, correlations: list[Correlation], split: SplitCheck | None,
    within: float | None, runs: int, flips: int, n: int, hours: float, chance: float, limit: float,
    fades: float, brightens: float,
) -> list[dict[str, str]]:  # fmt: skip
    """`fades` and `brightens`: how far the 5th and 95th percentile lie from the median brightness."""
    passed: dict[Cause, str] = {}
    untested: dict[Cause, str] = dict(NOT_MEASURED)
    _about_the_star(star, concerns, passed, untested)

    found: dict[Cause, list[Correlation]] = {}
    for c in correlations:
        found.setdefault(QUANTITY[c.name], []).append(c)
    for cause, several in found.items():
        text = "; ".join(
            f"rank correlation with {c.name} {c.rho:+.2f}"
            + (f" (chance {c.p:.2g}, {c.n} points)" if np.isfinite(c.p) else f" ({c.n} points)")
            for c in several
        )
        # A fair match that does not reach the limit of the test is no evidence against the cause either.
        if any(abs(c.rho) >= RHO_NOTABLE for c in several):
            untested[cause] = f"{text}. This can be a coincidence or not: the data cannot decide"
        else:
            untested.pop(cause, None)
            passed[cause] = text
    if split is not None:
        passed[Cause.COMPARISON] = (
            f"two separate halves of the comparison stars show {split.kept_a:.0%} and {split.kept_b:.0%} of the change, and "
            f"differ from each other by {split.disagreement:.0%} of it"
        )
    if within is not None:
        passed[Cause.FLIP] = (
            f"inside uninterrupted stretches the scatter is still {within:.1f} times the noise"
        )
    elif runs <= 1 and not flips:
        passed[Cause.FLIP] = "all exposures belong to one run without a meridian flip"
    else:
        untested[Cause.FLIP] = "there are too few measurements on each side of the flip or break"
    passed[Cause.NOISE] = (
        f"noise alone would do this in {chance:.1e} of all stars (limit {limit:.1e}), and the change is smooth in time"
    )
    passed[Cause.COVERAGE] = (
        f"{n} usable measurements over {hours:.1f} hours. Slower changes cannot be judged"
    )
    if fades > 2 * brightens:
        concerns.mention(
            Cause.BINARY,
            f"the star fades by {fades:.1%} but brightens by only {brightens:.1%}, as in eclipses. That would be a real "
            "variable star, not an error",
        )
    else:
        untested[Cause.BINARY] = (
            "this module does not look for eclipses. An eclipsing binary would be a real variable star, not an error"
        )
    return checklist(concerns, passed, untested)


# ---- how the light curve was made ------------------------------------------------------------------------------
def describe_correction(phot: PhotometrySet, star: int) -> str:
    """Every step between the counts in the image and the relative brightness, so that it can be repeated."""
    used = int(((phot.comp_weight > 0) & (np.arange(phot.comp_weight.size) != star)).sum())
    radius = phot.aperture_px[np.isfinite(phot.aperture_px)]
    size = f" of {radius.min():.1f} to {radius.max():.1f} pixels radius" if radius.size else ""
    plane = (
        "analysis pixels"
        if phot.scale == 1
        else f"analysis pixels, each {phot.scale} x {phot.scale} raw pixels"
    )
    return (
        f"Counts in a circle{size} ({plane}) minus the sky around the star, per second of exposure and scaled by the camera "
        f"gain, divided by the weighted average of {used} comparison stars in the same exposure. Each comparison star is first "
        "divided by its own typical level and weighted by 1 / variance; the star itself is never included. The result is "
        "divided by the star's median. No trend, airmass, colour or position term was removed. The uncorrected counts are "
        "stored as raw_flux."
    )


def annotate(curve: LightCurve, phot: PhotometrySet, star: int) -> LightCurve:
    """Keep the description of the correction, and the aperture and exposure time it needs, with the light curve."""
    curve.stats["correction"] = describe_correction(phot, star)
    for name, values in (("aperture_px", phot.aperture_px), ("exposure_s", phot.exptime)):
        curve.aux[name] = [float(v) if np.isfinite(v) else None for v in values]
    return curve
