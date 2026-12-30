"""Prepare measured light curves for drawing. Used by the interface, the figures and the exports alike.

Nothing here invents a value: a missing measurement is left out of the drawn points and counted, and lines are
only ever offered between exposures that directly follow each other. Needs numpy only, so the interface can load it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.models import Candidate, LightCurve
from ..imaging.types import PhotFlag, PhotometrySet
from ..photometry.differential import BLOCKING, nanmedian, usable
from .text import jd_to_iso, missing

if TYPE_CHECKING:
    from ..core.models import Exposure
    from ..core.settings import Settings

FLUX, MAG = "flux", "mag"
JD, UTC_CLOCK, BJD = "jd_utc", "utc", "bjd_tdb"

Y_LABELS = {
    FLUX: "Relative flux (median of the star = 1)",
    MAG: "Differential magnitude (0 = median of the star, brighter is up)",
}
TIME_LABELS = {JD: "JD (UTC), mid-exposure", UTC_CLOCK: "UTC, mid-exposure", BJD: "BJD (TDB), mid-exposure"}

FLAG_LABELS: dict[int, str] = {
    PhotFlag.SATURATED: "Saturated",
    PhotFlag.HOT_PIXEL: "Hot pixel in the aperture",
    PhotFlag.BAD_FRAME: "Poor frame (tracking or focus)",
    PhotFlag.CLOUDY: "Cloud or lost light",
    PhotFlag.NEAR_EDGE: "Near the image edge",
    PhotFlag.NOT_REGISTERED: "Frame not aligned",
    PhotFlag.BLENDED: "Light from a neighbour",
    PhotFlag.NO_CENTROID: "Position not refined",
    PhotFlag.LOW_SNR: "Low signal-to-noise",
}  # most serious first: a point with several flags is drawn with the first that applies

# A pause longer than this many typical spacings means exposures are missing, so nothing may bridge it. Two
# neighbouring exposures are one spacing apart and one lost exposure makes two; 1.8 leaves room for uneven
# download and dither times while still breaking at a single lost exposure.
GAP_FACTOR = 1.8
# A pause this long parts two nights. Each night gets a graph of its own, because on one time axis the pauses would leave
# every night a thin stripe.
NIGHT_GAP_D = 0.25  # as in photometry/nights.py
MIN_PER_NIGHT = 4  # with fewer points in most nights, the change from night to night is what there is to see
MAX_NIGHTS = 30  # graphs one above the other; more nights share one time axis
MOST_ODD = 0.1  # share of the used points that can be odd ones
MIN_IN_BIN = 3  # a mean of fewer points says nothing about its own scatter

# name in LightCurve.aux -> (label, unit)
AUX: dict[str, tuple[str, str]] = {
    "airmass": ("Airmass", ""),
    "fwhm": ("Star size (FWHM)", "analysis px"),
    "sky": ("Sky background", "ADU"),
    "zero_point": ("Transparency (ensemble flux relative to its median)", ""),
    "raw_flux": ("Star brightness before correction", "ADU"),
    "x": ("Position x in each exposure", "raw px"),
    "y": ("Position y in each exposure", "raw px"),
}


def aux_label(key: str) -> str:
    name, unit = AUX.get(key, (key.replace("_", " ").capitalize(), ""))
    return f"{name}, {unit}" if unit else name


# ---- flags -------------------------------------------------------------------------------------
def flag_list(value: int) -> list[str]:
    known = [text for bit, text in FLAG_LABELS.items() if value & bit]
    rest = value & ~sum(int(b) for b in FLAG_LABELS)
    return known + ([f"Unknown flag {rest}"] if rest else [])


def flag_text(value: int) -> str:
    return "; ".join(flag_list(value)) or "None"


def main_flag(value: int) -> int:
    """The most serious flag set, or 0."""
    return next((int(bit) for bit in FLAG_LABELS if value & bit), 0)


def is_blocking(value: int) -> bool:
    """Flagged points of this kind are shown but take no part in statistics."""
    return bool(value & BLOCKING)


# ---- numbers -----------------------------------------------------------------------------------
def array(values: Any, n: int | None = None) -> np.ndarray:
    """None becomes NaN. A list of the wrong length is treated as absent rather than shifted against the times."""
    a = np.array([np.nan if v is None else v for v in values], dtype=float)
    return a if n is None or a.size == n else np.full(n, np.nan)


def to_magnitude(flux: np.ndarray, err: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(magnitude, extent towards brighter, extent towards fainter) relative to a flux of 1.

    The flux interval f - e .. f + e is converted end by end, so the extents differ. Where f - e is not positive
    the fainter side has no limit (inf). A flux that is not positive has no magnitude (NaN).
    """
    f, e = np.asarray(flux, dtype=float), np.asarray(err, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = f > 0
        mag = np.where(ok, -2.5 * np.log10(np.where(ok, f, 1.0)), np.nan)
        brighter = np.where(ok, 2.5 * np.log10((f + e) / f), np.nan)
        lower = f - e
        fainter = np.where(lower > 0, -2.5 * np.log10(np.where(lower > 0, lower, 1.0) / f), np.inf)
    return mag, brighter, np.where(ok & np.isfinite(e), fainter, np.nan)


@dataclass(slots=True)
class Points:
    """Only exposures with a time and a value. All arrays are parallel."""

    index: np.ndarray  # position in the LightCurve's own lists
    t: np.ndarray  # days, in the chosen time system, or phase
    y: np.ndarray
    down: np.ndarray  # one-sigma extent towards smaller y; NaN when no uncertainty is known
    up: np.ndarray  # towards larger y; inf when it has no limit
    flags: np.ndarray
    used: np.ndarray  # True where the point may enter statistics
    unusual: np.ndarray
    n_missing: int  # exposures of the curve without a drawable point

    @property
    def size(self) -> int:
        return int(self.t.size)

    def at(self, index: int) -> int | None:
        """Row of the point that belongs to this position in the light curve."""
        hit = np.flatnonzero(self.index == index)
        return int(hit[0]) if hit.size else None

    def of(self, night: Night | None) -> Points:
        """Only the points of one night. ``index`` still counts in the whole light curve."""
        if night is None:
            return self
        i = np.flatnonzero((self.t >= night.start) & (self.t <= night.end))
        return Points(self.index[i], self.t[i], self.y[i], self.down[i], self.up[i], self.flags[i], self.used[i], self.unusual[i], self.n_missing)


@dataclass(frozen=True, slots=True)
class Night:
    """A stretch of measurements without a long pause."""

    number: int  # from 1
    total: int
    start: float  # first and last point, in the time system asked for
    end: float
    first_jd: float  # the same in JD (UTC)
    last_jd: float
    n: int  # points
    word: str  # "Night", or "Part" when a stretch lasts longer than a day, as from a satellite

    @property
    def name(self) -> str:
        return f"{self.word} {self.number} of {self.total}"

    @property
    def title(self) -> str:
        return f"{self.name}, from {jd_to_iso(self.first_jd)[:16].replace('T', ' ')} UTC"

    def away(self, t: float) -> float:
        """Days between a moment and this night, 0 inside it."""
        return max(self.start - t, t - self.end, 0.0)


def has_bjd(lc: LightCurve) -> bool:
    return len(lc.bjd_tdb) == len(lc.jd_utc_mid) and any(not missing(v) for v in lc.bjd_tdb)


def times(lc: LightCurve, system: str = JD) -> np.ndarray:
    return array(lc.bjd_tdb, len(lc.jd_utc_mid)) if system == BJD else array(lc.jd_utc_mid)


def odd_points(lc: LightCurve) -> set[int]:
    """Single points far from the rest. When many are far from the median, the star itself changes and no point is odd."""
    n = len(lc.jd_utc_mid)
    found = {i for i in lc.highlighted if 0 <= i < n}
    used = int(usable(np.asarray(lc.flags if len(lc.flags) == n else [0] * n, dtype=int), array(lc.rel_flux, n)).sum())
    return found if len(found) <= max(2, MOST_ODD * used) else set()


def missing_text(curves: Sequence[LightCurve]) -> str:
    """Why exposures have no point, or an empty text."""
    missing = sum(points(lc).n_missing for lc in curves)
    if not missing:
        return ""
    unaligned = sum(1 for lc in curves for f, v in zip(lc.flags, lc.rel_flux, strict=False) if v is None and f & PhotFlag.NOT_REGISTERED)
    text = f"{missing:,} exposure{'' if missing == 1 else 's'} without a measurement, left open."
    if unaligned:
        text += f" {'They' if unaligned == missing > 1 else f'{unaligned:,}'} could not be aligned with the others."
    return text


def points(lc: LightCurve, unit: str = FLUX, system: str = JD, t: np.ndarray | None = None) -> Points:
    """The measured points in the chosen units. ``t`` replaces the times, for example with phases."""
    t = times(lc, system) if t is None else t
    n = t.size
    f, e = array(lc.rel_flux, n), array(lc.rel_flux_err, n)
    flags = np.asarray(lc.flags if len(lc.flags) == n else [0] * n, dtype=int)
    if unit == MAG:
        y, down, up = to_magnitude(f, e)
    else:
        y, down, up = f, e, e
    unusual = np.zeros(n, dtype=bool)
    unusual[[i for i in odd_points(lc) if i < n]] = True
    keep = np.flatnonzero(np.isfinite(t) & np.isfinite(y))
    return Points(
        keep, t[keep], y[keep], down[keep], up[keep], flags[keep], usable(flags, f)[keep], unusual[keep], n - keep.size
    )


# ---- gaps, lines and bins ----------------------------------------------------------------------
def typical_spacing(t: np.ndarray) -> float:
    d = np.diff(np.sort(t[np.isfinite(t)]))
    d = d[d > 0]
    return float(np.median(d)) if d.size else 0.0


def stretches(t: np.ndarray, factor: float = GAP_FACTOR, longest: float | None = None) -> list[np.ndarray]:
    """Split time-ordered points wherever the pause exceeds ``longest`` days (default: factor x typical spacing)."""
    if t.size == 0:
        return []
    limit = factor * typical_spacing(t) if longest is None else longest
    return np.split(np.arange(t.size), np.flatnonzero(np.diff(t) > limit) + 1)


def split_nights(curves: Sequence[LightCurve], system: str = JD) -> list[Night]:
    """The nights in which these stars were measured, in order of time, whatever their number."""
    jd, t = [np.zeros(0)], [np.zeros(0)]
    for lc in curves:
        i = points(lc, FLUX, system).index
        jd.append(times(lc)[i])
        t.append(times(lc, system)[i])
    a, b = np.concatenate(jd), np.concatenate(t)
    order = np.argsort(b, kind="stable")
    a, b = a[order], b[order]
    parts = [i for i in stretches(b, longest=NIGHT_GAP_D) if i.size]
    word = "Part" if any(b[i[-1]] - b[i[0]] > 1 for i in parts) else "Night"
    return [
        Night(n, len(parts), float(b[i[0]]), float(b[i[-1]]), float(np.nanmin(a[i])), float(np.nanmax(a[i])), int(i.size), word)
        for n, i in enumerate(parts, 1)
    ]


def nights(curves: Sequence[LightCurve], system: str = JD) -> list[Night]:
    """The nights that get a graph each, or nothing where one graph shows everything better."""
    found = split_nights(curves, system)
    enough = len(found) > 1 and np.median([n.n for n in found]) >= MIN_PER_NIGHT * max(1, len(curves))
    return found if enough and len(found) <= MAX_NIGHTS else []


def nearest_night(found: Sequence[Night], t: float | None) -> Night | None:
    return min(found, key=lambda n: n.away(t)) if found and t is not None else None


def why_together(curves: Sequence[LightCurve]) -> str:
    """Why the nights cannot have a graph each, or an empty text."""
    found = split_nights(curves)
    if len(found) < 2:
        return "All of this was measured in one night"
    if nights(curves):
        return ""
    return f"Not with more than {MAX_NIGHTS} nights" if len(found) > MAX_NIGHTS else "Most nights have too few measurements for a graph of their own"


def span_of(parts: Sequence[Points], errors: bool = True) -> tuple[float, float] | None:
    """Lowest and highest value with their error bars, so that several graphs can share one scale."""
    ends = []
    for p in parts:
        for size, sign in ((p.down, -1), (p.up, 1)):
            ends.append(p.y + sign * np.where(np.isfinite(size) & errors, size, 0.0))
    y = np.concatenate(ends) if ends else np.zeros(0)
    if not y.size:
        return None
    lo, hi = float(y.min()), float(y.max())
    return (lo, hi) if hi > lo else (lo - 0.01, hi + 0.01)


def joinable(p: Points) -> list[np.ndarray]:
    """Rows that a line may connect: used points of directly consecutive exposures without a pause between them."""
    order = np.argsort(p.t, kind="stable")
    out: list[np.ndarray] = []
    for part in stretches(p.t[order]):
        rows = order[part]
        rows = rows[p.used[rows]]
        cuts = np.flatnonzero(np.diff(p.index[rows]) != 1) + 1
        out += [r for r in np.split(rows, cuts) if r.size > 1]
    return out


@dataclass(slots=True)
class Bins:
    """Weighted means of real points. Calculated values, never drawn like measurements."""

    t: np.ndarray
    y: np.ndarray
    down: np.ndarray
    up: np.ndarray
    n: np.ndarray

    def of(self, night: Night | None) -> Bins:
        if night is None:
            return self
        i = np.flatnonzero((self.t >= night.start) & (self.t <= night.end))
        return Bins(self.t[i], self.y[i], self.down[i], self.up[i], self.n[i])


def bin_means(t: np.ndarray, f: np.ndarray, e: np.ndarray, width: float) -> np.ndarray:
    """Rows of (mean time, weighted mean, error, count) for time-ordered values in intervals of ``width``.

    Intervals restart after every pause longer than one interval. Weights are 1 / error^2. The error is the larger
    of the propagated one and the one implied by the scatter inside the bin, so slow noise does not make the means
    look better than they are.
    """
    rows: list[tuple[float, float, float, int]] = []
    for part in stretches(t, longest=width) if width > 0 else ():
        which = np.floor((t[part] - t[part[0]]) / width)
        for b in np.unique(which):
            i = part[which == b]
            if i.size < MIN_IN_BIN:
                continue
            w = 1 / e[i] ** 2
            mean = float((w * f[i]).sum() / w.sum())
            formal = float(w.sum() ** -0.5)
            spread = float(np.sqrt((w * (f[i] - mean) ** 2).sum() / ((i.size - 1) * w.sum())))
            rows.append((float(t[i].mean()), mean, max(formal, spread), int(i.size)))
    return np.array(rows, dtype=float).reshape(-1, 4)


def binned(lc: LightCurve, width_d: float, unit: str = FLUX, system: str = JD) -> Bins:
    """Means of the points that may enter statistics. Flagged-out and missing ones contribute nothing."""
    p = points(lc, FLUX, system)
    ok = np.flatnonzero(p.used & np.isfinite(p.up) & (p.up > 0))
    ok = ok[np.argsort(p.t[ok], kind="stable")]
    a = bin_means(p.t[ok], p.y[ok], p.up[ok], width_d)
    y, down, up = to_magnitude(a[:, 1], a[:, 2]) if unit == MAG else (a[:, 1], a[:, 2], a[:, 2])
    good = np.isfinite(y)
    return Bins(a[good, 0], y[good], down[good], up[good], a[good, 3].astype(int))


# ---- periods and transits ----------------------------------------------------------------------
def best_period(lc: LightCurve) -> dict[str, Any] | None:
    """A reliable period first, else the first stored one, else None."""
    found = [p for p in lc.periods if isinstance(p.get("period_d"), (int, float)) and p["period_d"] > 0]
    return next((p for p in found if p.get("reliable")), found[0] if found else None)


def period_text(p: dict[str, Any]) -> str:
    err = p.get("period_err_d")
    value = f"{p['period_d']:.6g}" + (f" ± {err:.2g}" if isinstance(err, (int, float)) else "") + " d"
    return f"Period {value} (modelled), {'rated reliable' if p.get('reliable') else 'NOT reliable'}"


def phases(lc: LightCurve, period: dict[str, Any]) -> np.ndarray:
    """Phase 0 to 1 of every exposure. Barycentric times are used when known, with the zero point moved likewise."""
    jd, t0 = times(lc, JD), period.get("t0_jd")
    finite = np.flatnonzero(np.isfinite(jd))
    if not finite.size:
        return jd
    t0 = float(jd[finite[0]]) if missing(t0) else float(t0)  # type: ignore[arg-type]
    t = jd
    if has_bjd(lc) and np.isfinite(bjd := times(lc, BJD))[finite].all():
        nearest = finite[np.argmin(np.abs(jd[finite] - t0))]
        t, t0 = bjd, t0 + float(bjd[nearest] - jd[nearest])
    return np.mod((t - t0) / float(period["period_d"]), 1.0)


def time_shift(lc: LightCurve, jd: float, system: str = JD) -> float:
    """What to add to this JD (UTC) in the chosen time system, taken from the nearest exposure that has both."""
    if system != BJD:
        return 0.0
    a, b = times(lc, JD), times(lc, BJD)
    ok = np.isfinite(a) & np.isfinite(b)
    return float((b - a)[ok][np.argmin(np.abs(a[ok] - jd))]) if ok.any() else 0.0


def fitted(lc: LightCurve, model: dict[str, Any], unit: str = FLUX, system: str = JD) -> tuple[np.ndarray, np.ndarray]:
    """A stored fitted curve in the chosen units. Only the time correction is carried over from real exposures."""
    t, f = array(model.get("jd", [])), array(model.get("rel_flux", []))
    if t.size != f.size:
        return np.empty(0), np.empty(0)
    if system == BJD and model.get("time_system", JD) == JD:
        jd, bjd = times(lc, JD), times(lc, BJD)
        ok = np.isfinite(jd) & np.isfinite(bjd)
        if not ok.any():
            return np.empty(0), np.empty(0)
        t = t + np.interp(t, jd[ok], (bjd - jd)[ok])
    y = to_magnitude(f, np.zeros_like(f))[0] if unit == MAG else f
    ok = np.isfinite(t) & np.isfinite(y)
    return t[ok], y[ok]


@dataclass(slots=True)
class Dip:
    """A possible transit as the transit module described it."""

    mid_jd: float
    duration_d: float
    depth: float | None  # fraction of the brightness
    modelled: bool  # from the fitted trapezoid, otherwise from the box search


def dip_of(lc: LightCurve | None, cand: Candidate | None) -> Dip | None:
    """From the fitted model, or from the candidate when only the box search succeeded."""
    params = next((m.get("params") or {} for m in (lc.models if lc else []) if m.get("kind") == "transit"), None)
    if params:
        mid, hours = params.get("mid_jd_utc"), params.get("duration_h")
        if not missing(mid) and not missing(hours):
            return Dip(float(mid), float(hours) / 24, params.get("depth"), True)
    stored = cand.extra.get("transit") if cand else None
    if isinstance(stored, dict) and not missing(stored.get("mid_jd_utc")) and not missing(stored.get("duration_d")):
        return Dip(float(stored["mid_jd_utc"]), float(stored["duration_d"]), stored.get("depth"), False)
    return None


@dataclass(frozen=True, slots=True)
class Prediction:
    """A transit that a catalogue predicts. Never a measurement, and drawn so that it cannot be taken for one."""

    planet: str
    mid_jd: float  # JD (UTC)
    mid_bjd: float | None
    sigma_d: float | None  # one sigma; None when the publication gives no errors
    duration_d: float | None  # None when no duration is published
    reference: str

    def mid(self, system: str = JD) -> float | None:
        return self.mid_bjd if system == BJD else self.mid_jd

    def window(self, system: str = JD) -> tuple[float, float] | None:
        mid = self.mid(system)
        return None if mid is None or not self.duration_d else (mid - self.duration_d / 2, mid + self.duration_d / 2)

    def spread(self, system: str = JD) -> tuple[float, float] | None:
        mid = self.mid(system)
        return None if mid is None or not self.sigma_d else (mid - self.sigma_d, mid + self.sigma_d)

    @property
    def labels(self) -> tuple[str, str, str]:
        """Legend texts of the window, the middle and the uncertainty."""
        middle = "Predicted middle" + ("" if self.sigma_d else ", no uncertainty published")
        error = f"Uncertainty of the predicted middle, ± {length_text(self.sigma_d)} (1 sigma)" if self.sigma_d else ""
        return f"Predicted transit of {self.planet} (catalogue, not measured; {self.reference})", middle, error


def length_text(days: float) -> str:
    seconds = abs(days) * 86400
    if seconds < 90:
        return f"{seconds:.2g} s" if seconds < 10 else f"{seconds:.0f} s"
    return f"{seconds / 60:.1f} min" if seconds < 3 * 3600 else f"{seconds / 3600:.1f} h" if seconds < 2 * 86400 else f"{seconds / 86400:,.1f} days"


def predictions(cand: Candidate | None) -> list[Prediction]:
    """Every predicted transit with a time, best match first, as catalogues/ephemeris.py stored them."""
    identity = cand.extra.get("identity") if cand else None
    found = identity.get("transits") if isinstance(identity, dict) else None
    out = []
    for t in found if isinstance(found, list) else ():
        if not isinstance(t, dict) or missing(t.get("mid_jd_utc")):
            continue
        bjd, sigma, duration = (None if missing(t.get(k)) else float(t[k]) for k in ("mid_bjd_tdb", "sigma_d", "duration_d"))
        out.append(Prediction(str(t.get("planet") or "a planet"), float(t["mid_jd_utc"]), bjd, sigma, duration,
                              str(t.get("reference") or "reference not named")))  # fmt: skip
    return out


def _distance(lc: LightCurve, p: Prediction) -> float:
    """Days from the predicted window to the nearest exposure; 0 when an exposure falls into it."""
    t = times(lc)
    t = t[np.isfinite(t)]
    return max(0.0, float(np.abs(t - p.mid_jd).min()) - (p.duration_d or 0.0) / 2) if t.size else float("inf")


def prediction_of(lc: LightCurve | None, cand: Candidate | None) -> Prediction | None:
    """The best prediction close enough to the exposures to be drawn: at most one duration away from the nearest one."""
    if lc is None:
        return None
    return next((p for p in predictions(cand) if _distance(lc, p) <= (p.duration_d or 0.0)), None)


def prediction_text(lc: LightCurve | None, cand: Candidate | None, view: tuple[float, float] | None = None) -> str:
    """The prediction in words, also when it is too far from the exposures to be drawn. "" without one.

    ``view``: the time range, JD (UTC), of a graph that does not show every exposure.
    """
    found = predictions(cand)
    if lc is None or not found:
        return ""
    if (p := prediction_of(lc, cand)) is not None:
        a, b = p.window() or (p.mid_jd, p.mid_jd)
        if view and (b < view[0] or a > view[1]):
            return f"The predicted transit of {p.planet} ({p.reference}) lies outside this view. The view over time shows it."
        words = f"The green band is where {p.reference} predicts a transit of {p.planet}. It is a catalogue prediction, not a measurement."
        return words if p.sigma_d else f"{words} Its uncertainty was not published."
    p = found[0]
    t = times(lc)
    t = t[np.isfinite(t)]
    if not t.size:
        return ""
    gap = p.mid_jd - float(t[np.argmin(np.abs(t - p.mid_jd))])
    return (
        f"The nearest predicted transit of {p.planet} ({p.reference}) has its middle {length_text(gap)} "
        f"{'after' if gap > 0 else 'before'} the nearest exposure, so it is not drawn."
    )


def transit_view(dip: Dip, p: Prediction | None) -> tuple[float, float]:
    """Time range of the transit view: the dip with two durations around it, widened a little for a prediction.

    A prediction further than that away is left to the time view, because the dip would shrink to a few pixels.
    """
    reach = 2.5 * dip.duration_d
    lo, hi = dip.mid_jd - reach, dip.mid_jd + reach
    if p is not None:
        a, b = p.window() or (p.mid_jd, p.mid_jd)
        margin = 0.25 * dip.duration_d
        if a - margin >= lo - reach and b + margin <= hi + reach:
            lo, hi = min(lo, a - margin), max(hi, b + margin)
    return lo, hi


# ---- photometry sets ---------------------------------------------------------------------------
@dataclass(slots=True)
class StarRow:
    """One star of a photometry set, for the list the user picks from."""

    row: int
    star_id: int
    x: float  # raw pixel in the reference exposure
    y: float
    brightness: float | None  # median ADU over usable exposures
    rms: float | None
    expected: float | None
    n_used: int
    comparison: bool


def star_rows(phot: PhotometrySet) -> list[StarRow]:
    good = usable(phot.flags, phot.flux)
    level = nanmedian(np.where(good, phot.flux, np.nan), axis=1) if good.size else np.full(phot.star_ids.size, np.nan)
    used = usable(phot.flags, phot.rel_flux).sum(axis=1)
    k = (phot.scale - 1) / 2

    def known(v: Any) -> float | None:
        return float(v) if np.isfinite(v) else None

    return [
        StarRow(i, int(phot.star_ids[i]), float(phot.x_ref[i]) * phot.scale + k, float(phot.y_ref[i]) * phot.scale + k,
                known(level[i]), known(phot.rms[i]), known(phot.expected_rms[i]), int(used[i]),
                bool(phot.comp_weight[i] > 0))
        for i in range(phot.star_ids.size)
    ]  # fmt: skip


def curve_from_set(phot: PhotometrySet, row: int, exposures: list[Exposure], settings: Settings) -> LightCurve:
    """The same light curve the engines would store for this star, except for its track across the sensor.

    The set does not hold the alignment of each exposure, so only the reference position is known. Imports the
    photometry package (seconds, about 90 MB the first time): call it from a background thread.
    """
    from types import SimpleNamespace

    from ..imaging.types import FrameGroup
    from ..photometry.lightcurve import make_lightcurve

    inside = {int(i) for i in phot.exposure_ids}
    group = FrameGroup(phot.group_key, phot.group_key, [e for e in exposures if e.id in inside], phot.filter, None,
                       phot.reference_id)  # fmt: skip
    lc = make_lightcurve(phot, row, group, SimpleNamespace(settings=settings), frames={})  # type: ignore[arg-type]
    for axis, value in (("x", lc.x), ("y", lc.y)):
        lc.aux[axis] = [value if i == phot.reference_id else None for i in lc.exposure_ids]
    return lc
