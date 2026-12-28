"""Did a published planet transit while the star was being observed, and does the measured dip agree with it?

Pure arithmetic on published solutions: no network, no store. An agreement is only ever "consistent with", because
an eclipsing neighbour or a disturbance of the measurement can fall into the same hours.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any
from urllib.parse import urlsplit

from .matching import DAYS_PER_YEAR, predict_events

CONSISTENT, INCONSISTENT, COVERAGE = "consistent", "inconsistent", "insufficient_coverage"
UNCERTAIN, NOT_PREDICTED = "uncertain_ephemeris", "not_predicted"
NO_EPHEMERIS, NOT_TRANSITING = "no_ephemeris", "not_transiting"
ORDER = (CONSISTENT, COVERAGE, UNCERTAIN, INCONSISTENT, NOT_PREDICTED, NO_EPHEMERIS, NOT_TRANSITING)

SIGMAS = (
    3.0  # differences up to three combined standard errors count as agreement (99.7 % for Gaussian errors)
)
MAX_TIMING_SHARE = 0.5  # the middles may differ by half a duration at most, however large the errors are
MIN_COVERAGE = 0.7  # below this a fading or a recovery (each 10 to 20 % of a transit) and more is unseen
MIN_IN_WINDOW = 5  # the transit module asks for as many exposures inside a dip
MIN_BASELINE_SHARE = (
    0.25  # of the duration, on each side: enough to see that the star was at its normal level
)
BASELINE_REACH_D = 0.5  # normal light is only comparable within the same night
GAP_FACTOR = 1.8  # as for the graphs: a longer pause than this many typical spacings is a gap
# Depths published for one planet differ by more than their errors, because stars are darker at the edge by an amount
# that depends on the filter. For HD 189733 b the archive holds 2.26 to 2.59 %, a scatter of 5 %.
MODEL_ALLOWANCE = 0.05
GROSS_FACTOR = 2.0  # twice or half the published value is no longer a matter of filter or method
OLD_YEARS, MANY_CYCLES = (
    5.0,
    1000,
)  # a small error of the period, or a real change of it, has had time to add up

DAY_S = 86400.0
TDB_MINUS_UTC_S = 69.0  # 32.184 s plus 37 leap seconds since 2017; a few seconds less before
LIGHT_TIME_S = 499.0  # Sun to Earth: the most by which JD and BJD can differ, apart from the clocks

PS_SOURCE = "NASA Exoplanet Archive, Planetary Systems table"
TOI_SOURCE = "TESS list of planet candidates (TOI), NASA Exoplanet Archive"
DISPOSITIONS = {
    "FP": "The TESS follow-up group rates this signal a false positive: something else than a planet causes the dips.",
    "FA": "The TESS follow-up group rates this signal a false alarm: the dips may not be real.",
    "PC": "This is a planet candidate, not an established planet.",
    "APC": "This is an ambiguous planet candidate, not an established planet.",
}


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _positive(value: Any) -> float | None:
    v = _num(value)
    return v if v is not None and v > 0 else None


def _error(row: dict[str, Any], name: str) -> float | None:
    """The larger of the two published errors. A published zero is a missing error, not a perfect measurement."""
    found = [abs(v) for v in (_num(row.get(f"{name}err1")), _num(row.get(f"{name}err2"))) if v]
    return max(found) if found else None


def reference(markup: Any) -> tuple[str, str]:
    """(text, https address or "") of the archive's reference, which is an HTML link without quotes."""
    raw = str(markup or "")
    text = " ".join(html.unescape(re.sub(r"<[^>]*>", " ", raw)).split())[:160]
    hit = re.search(r"""\bhref\s*=\s*["']?([^\s"'<>]+)""", raw, re.IGNORECASE)
    url = html.unescape(hit[1]) if hit else ""
    try:
        parts = urlsplit(url)
        safe = (
            parts.scheme == "https" and bool(parts.hostname) and "@" not in parts.netloc and url.isprintable()
        )
    except ValueError:
        safe = False
    return text or "Reference not named", url if safe else ""


def span_text(days: float) -> str:
    """A length of time in the unit a reader would choose."""
    d = abs(days)
    if d * DAY_S < 90:
        return f"{d * DAY_S:.0f} s"
    if d < 3 / 24:
        return f"{d * 1440:.1f} min"
    return f"{d * 24:.1f} h" if d < 2 else f"{d:,.1f} days"


def _percent(v: float) -> str:
    return f"{v * 100:.3g} %"


def _percent_error(v: float) -> str:
    return f"{v * 100:.2g} %"


def _hours(v: float) -> str:
    return f"{v * 24:.2f} h"


@dataclass(frozen=True, slots=True)
class Solution:
    """What one publication gives for one planet, in days and fractions."""

    reference: str
    url: str
    t0: float | None
    t0_err: float | None
    period: float | None
    period_err: float | None
    duration: float | None
    duration_err: float | None
    depth: float | None
    depth_err: float | None
    system_err: float = 0.0  # days that the time system leaves open
    system_note: str = ""

    def predict(self, at: float) -> tuple[int, float, float | None] | None:
        """(cycle, middle, 1 sigma) of the transit nearest to this BJD_TDB."""
        if self.t0 is None or self.period is None:
            return None
        n = round((at - self.t0) / self.period)
        if self.t0_err is None or self.period_err is None:
            return n, self.t0 + n * self.period, None
        sigma = math.hypot(self.t0_err, n * self.period_err, self.system_err)
        return n, self.t0 + n * self.period, sigma


@dataclass(slots=True)
class Planet:
    name: str
    source: str
    solutions: list[Solution] = field(default_factory=list)
    transits: bool = True
    warnings: list[str] = field(default_factory=list)


def time_system(name: Any) -> tuple[float, str]:
    """(uncertainty in days, sentence) for a stated time system. Nothing to add for BJD in TDB."""
    text = str(name or "").strip()
    key = re.sub(r"[^A-Z]", "", text.upper())
    if key in ("BJDTDB", "TDB"):
        return 0.0, ""
    if key.startswith("BJD"):
        seconds = TDB_MINUS_UTC_S
        why = "are in UTC, not TDB" if key == "BJDUTC" else "do not say whether they are in UTC or TDB"
    elif key.startswith("HJD"):
        seconds, why = (
            TDB_MINUS_UTC_S + 4.0,
            "refer to the centre of the Sun, not to that of the solar system",
        )
    else:
        seconds = TDB_MINUS_UTC_S + LIGHT_TIME_S
        why = "are plain JD, seen from the Earth" if key == "JD" else "have no stated time system"
    return (
        seconds / DAY_S,
        f"The published times {why}. {span_text(seconds / DAY_S)} were added to the uncertainty.",
    )


def _solution(
    row: dict[str, Any],
    names: tuple[str, str, str],
    units: tuple[float, float],
    ref: tuple[str, str],
    system: Any,
) -> Solution:
    """`names`: columns of duration, its error stem, and depth. `units`: what one unit of them is in days, fraction."""
    period, (hours, share) = _positive(row.get("pl_orbper")), units
    duration, duration_err = _positive(row.get(names[0])), _error(row, names[1])
    depth, depth_err = _positive(row.get(names[2])), _error(row, names[2])
    duration = duration * hours if duration else None
    if duration and period and duration >= period:
        duration = None  # the TESS list holds a few lengths that no orbit allows
    depth = depth * share if depth else None
    extra, note = time_system(system)
    return Solution(
        *ref, _positive(row.get("pl_tranmid")), _error(row, "pl_tranmid"), period, _error(row, "pl_orbper"),
        duration, duration_err * hours if duration and duration_err else None,
        depth, depth_err * share if depth and depth_err else None, extra, note,
    )  # fmt: skip


def compare_host(
    rows: Iterable[dict[str, Any]], observed: dict[str, Any], jd_utc: Sequence[float]
) -> list[dict[str, Any]]:
    """Compare a dip with every planet of one star. `rows`: all its solutions in the archive's `ps` table."""
    planets: dict[str, Planet] = {}
    flags: dict[str, list[float]] = {}
    for r in rows:
        name = str(r.get("pl_name") or "").strip()
        if not name:
            continue
        p = planets.setdefault(name, Planet(name, PS_SOURCE))
        names, units = ("pl_trandur", "pl_trandur", "pl_trandep"), (1 / 24, 0.01)
        p.solutions.append(_solution(r, names, units, reference(r.get("pl_refname")), r.get("pl_tsystemref")))
        flags.setdefault(name, []).extend(v for v in [_num(r.get("tran_flag"))] if v is not None)
        doubt = "The archive marks the existence of this planet as disputed."
        if _num(r.get("pl_controv_flag")) and doubt not in p.warnings:
            p.warnings.append(doubt)
    for name, p in planets.items():
        p.transits = not flags[name] or any(flags[name])
    return _ranked(planets.values(), observed, jd_utc)


def compare_toi(
    rows: Iterable[dict[str, Any]], observed: dict[str, Any], jd_utc: Sequence[float]
) -> list[dict[str, Any]]:
    """Compare a dip with entries of the TESS list. `rows`: string values as in the archive's `toi` table.

    The archive gives the unit of these times as "BJD" and names no clock. The entry of HD 189733 (TOI 4470.01) agrees
    with the BJD_TDB ephemeris of Kokori et al. 2023 to 1 +- 5 s, so that one is TDB; the list comes from several
    pipelines, so the difference stays in the uncertainty.
    """
    planets = []
    for r in rows:
        number, tic = str(r.get("toi") or "").strip(), str(r.get("tid") or "").strip()
        if not number:
            continue
        url = (
            f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic}"
            if tic.isascii() and tic.isdigit()
            else ""
        )
        names, units = ("pl_trandurh", "pl_trandurh", "pl_trandep"), (1 / 24, 1e-6)
        s = _solution(r, names, units, (f"TESS Object of Interest {number}", url), "BJD")
        note = DISPOSITIONS.get(str(r.get("tfopwg_disp") or "").strip().upper())
        planets.append(Planet(f"TOI {number}", TOI_SOURCE, [s], warnings=[note] if note else []))
    return _ranked(planets, observed, jd_utc)


def _ranked(
    planets: Iterable[Planet], observed: dict[str, Any], jd_utc: Sequence[float]
) -> list[dict[str, Any]]:
    seen = Observed.of(observed, jd_utc)
    if seen is None:
        return []  # a finding without a time of its own cannot be compared with anything
    out = [_compare(p, seen) for p in planets]
    out.sort(key=lambda c: (ORDER.index(c["verdict"]), abs(c["timing_diff_d"] or 0.0), c["planet"]))
    return out


# ---- what was observed -------------------------------------------------------------------------
def measured_intervals(times: Iterable[float]) -> list[tuple[float, float]]:
    """Stretches really covered by exposures. Each one stands for the typical spacing; longer pauses stay open."""
    t = sorted(v for v in (_num(x) for x in times) if v is not None)
    steps = [b - a for a, b in zip(t, t[1:], strict=False) if b > a]
    if not steps:
        return []
    step = median(steps)
    out = [[t[0] - step / 2, t[0] + step / 2]]
    for a, b in zip(t, t[1:], strict=False):
        if b - a > GAP_FACTOR * step:
            out.append([b - step / 2, b + step / 2])
        else:
            out[-1][1] = b + step / 2
    return [(a, b) for a, b in out]


def covered(intervals: Iterable[tuple[float, float]], start: float, end: float) -> float:
    """Days of [start, end] inside the intervals."""
    return sum(max(0.0, min(b, end) - max(a, start)) for a, b in intervals)


@dataclass(frozen=True, slots=True)
class Observed:
    mid: float  # BJD_TDB
    mid_err: float | None
    offset: float  # BJD_TDB minus JD_UTC
    duration: float | None
    duration_err: float | None
    depth: float | None
    depth_err: float | None
    times: list[float]  # JD_UTC of the usable measurements
    intervals: list[tuple[float, float]]
    time_note: str = ""

    @classmethod
    def of(cls, d: dict[str, Any], jd_utc: Sequence[float]) -> Observed | None:
        jd, bjd, offset = _num(d.get("mid_jd_utc")), _num(d.get("mid_bjd_tdb")), _num(d.get("bjd_minus_jd_d"))
        err, note = _positive(d.get("mid_err_d")), ""
        if offset is None and jd is not None and bjd is not None:
            offset = bjd - jd
        if bjd is None and jd is not None and offset is not None:
            bjd = jd + offset
        if offset is None:
            offset, extra = 0.0, (LIGHT_TIME_S + TDB_MINUS_UTC_S) / DAY_S
            note = f"The barycentric correction of your times is not known, which leaves up to {span_text(extra)} open."
            err = math.hypot(err, extra) if err is not None else None
            bjd = bjd if bjd is not None else jd
        if bjd is None:
            return None
        times = [v for v in (_num(x) for x in jd_utc) if v is not None]
        return cls(
            bjd, err, offset, _positive(d.get("duration_d")), _positive(d.get("duration_err_d")),
            _positive(d.get("depth")), _positive(d.get("depth_err")), times, measured_intervals(times), note,
        )  # fmt: skip


# ---- the comparison ----------------------------------------------------------------------------
def choose(solutions: Sequence[Solution], at: float) -> Solution | None:
    """The one publication with the smallest error at this time; without any errors, the nearest reference transit."""
    whole = [(s, p) for s in solutions if (p := s.predict(at)) is not None]
    known = [(p[2], n) for n, (_, p) in enumerate(whole) if p[2] is not None]
    if known:
        return whole[min(known)[1]][0]
    return min(whole, key=lambda x: abs(x[1][0]))[0] if whole else None


def _borrow(solutions: Sequence[Solution], chosen: Solution | None, name: str) -> Solution | None:
    """The chosen solution when it has this quantity, else the one that gives it with the smallest error."""
    if chosen is not None and getattr(chosen, name) is not None:
        return chosen
    have = [s for s in solutions if getattr(s, name) is not None]

    def share(s: Solution) -> float:
        err = getattr(s, f"{name}_err")
        return err / getattr(s, name) if err is not None else math.inf

    return min(have, key=share) if have else None


def _shape(
    name: str,
    ours: float | None,
    our_err: float | None,
    theirs: float | None,
    their_err: float | None,
    show: Callable[[float], str],
    show_err: Callable[[float], str],
) -> tuple[str, str]:
    """(agree | differ | gross | doubtful | unknown, sentence) for the depth or the duration."""
    if theirs is None:
        return "unknown", f"No {name} is published."
    if ours is None:
        return "unknown", f"The {name} of your dip is not recorded. Published: {show(theirs)}."
    both = (
        f"measured {show(ours)}"
        + (f" ± {show_err(our_err)}" if our_err else "")
        + f", published {show(theirs)}"
    )
    both += f" ± {show_err(their_err)}" if their_err else " without an error"
    far = not 1 / GROSS_FACTOR <= ours / theirs <= GROSS_FACTOR
    if our_err is None:
        text = f"The {name} cannot be tested, because your finding has no {name} error: {both}."
        return ("doubtful", f"{text} The two are far apart.") if far else ("unknown", text)
    sigma = math.hypot(our_err, their_err or 0.0, MODEL_ALLOWANCE * theirs)
    apart = abs(ours - theirs) / sigma
    if apart > SIGMAS:
        return (
            "gross" if far else "differ",
            f"The {name} does not agree: {both}, {apart:.1f} times the combined error.",
        )
    if SIGMAS * our_err > theirs:
        return "unknown", f"The {name} is measured too roughly to test anything: {both}."
    return "agree", f"The {name} agrees within the errors: {both}."


def _empty(planet: Planet, seen: Observed) -> dict[str, Any]:
    return {
        "planet": planet.name, "verdict": NO_EPHEMERIS, "summary": "", "reasons": [], "warnings": list(planet.warnings),
        "reference": "", "reference_url": "", "source": planet.source, "mid_bjd_tdb": None, "mid_jd_utc": None,
        "sigma_d": None, "duration_d": None, "duration_err_d": None, "depth": None, "depth_err": None,
        "period_d": None, "epochs": None, "timing_diff_d": None, "timing_diff_err_d": None,
        "observed": {
            "mid_bjd_tdb": seen.mid, "mid_err_d": seen.mid_err, "depth": seen.depth, "depth_err": seen.depth_err,
            "duration_d": seen.duration, "duration_err_d": seen.duration_err,
        },
        "coverage": None, "n_in": 0, "before_h": 0.0, "after_h": 0.0,
    }  # fmt: skip


def _compare(planet: Planet, seen: Observed) -> dict[str, Any]:
    out = _empty(planet, seen)
    reasons, warnings = out["reasons"], out["warnings"]
    name = planet.name
    if not planet.transits:
        out["verdict"] = NOT_TRANSITING
        out["summary"] = f"{name} is not known to pass in front of its star, so it predicts no dip."
        reasons.append("The archive does not list this planet as transiting.")
        return out
    chosen = choose(planet.solutions, seen.mid)
    for key in ("duration", "depth"):
        if (s := _borrow(planet.solutions, chosen, key)) is None:
            continue
        out[f"{key}_d" if key == "duration" else key] = getattr(s, key)
        out[f"{key}_err_d" if key == "duration" else f"{key}_err"] = getattr(s, f"{key}_err")
        if chosen is not None and s is not chosen:
            warnings.append(f"The {key} comes from another publication than the time: {s.reference}.")
    if (
        chosen is None
        or (nearest := chosen.predict(seen.mid)) is None
        or chosen.period is None
        or chosen.t0 is None
    ):
        n = len(planet.solutions)
        out["summary"] = f"No transit time of {name} can be predicted from what is published."
        reasons.append(
            f"None of the {n} published solutions gives both a period and a transit time." if n > 1
            else "The published solution lacks the period or the transit time."
        )  # fmt: skip
        if any(s.t0 for s in planet.solutions) and any(s.period for s in planet.solutions):
            reasons.append(
                "Values of different publications are not mixed, because their errors belong together."
            )
        return out

    epochs, mid, sigma = nearest
    duration = out["duration_d"] or seen.duration
    if out["duration_d"] is None:
        warnings.append(
            "No transit duration is published."
            + (
                f" The length of your own dip, {_hours(duration)}, was used to judge the times."
                if duration
                else ""
            )
        )
    half = (duration or 0.0) / 2
    reach = half + SIGMAS * (sigma or 0.0)
    touched = covered(seen.intervals, mid - seen.offset - reach, mid - seen.offset + reach) > 0
    elsewhere = False
    if not touched and sigma is not None and seen.intervals:
        # Not the cycle nearest to the dip, but perhaps another one fell on a different night.
        first, last = seen.intervals[0][0] + seen.offset, seen.intervals[-1][1] + seen.offset
        t0_err = math.hypot(chosen.t0_err or 0.0, chosen.system_err)
        events = predict_events(
            chosen.t0, t0_err, chosen.period, chosen.period_err or 0.0, duration or 0.0, first, last
        )
        real = [
            e
            for e in events
            if covered(seen.intervals, e.mid - seen.offset - half, e.mid - seen.offset + half) > 0
        ]
        if real:
            e = min(real, key=lambda e: abs(e.mid - seen.mid))
            epochs, mid, sigma, elsewhere = e.epoch, e.mid, e.sigma, True

    jd = mid - seen.offset
    diff = seen.mid - mid
    combined = math.hypot(sigma, seen.mid_err) if sigma is not None and seen.mid_err is not None else None
    window = 2 * half
    share = covered(seen.intervals, jd - half, jd + half) / window if window else None
    before = 24 * covered(seen.intervals, jd - half - BASELINE_REACH_D, jd - half)
    after = 24 * covered(seen.intervals, jd + half, jd + half + BASELINE_REACH_D)
    n_in = sum(abs(t - jd) <= half for t in seen.times)
    out |= {
        "reference": chosen.reference, "reference_url": chosen.url, "mid_bjd_tdb": mid, "mid_jd_utc": jd, "sigma_d": sigma,
        "period_d": chosen.period, "epochs": epochs, "timing_diff_d": diff, "timing_diff_err_d": combined,
        "coverage": share, "n_in": n_in, "before_h": before, "after_h": after,
    }  # fmt: skip
    warnings += [t for t in (chosen.system_note, seen.time_note) if t]
    warnings += _age(chosen, epochs, mid, sigma) + _rivals(planet.solutions, chosen, mid, sigma)

    side = "later" if diff >= 0 else "earlier"
    when = f"The middle of your dip is {span_text(diff)} {side} than the predicted middle"
    if sigma is None:
        error = f"{chosen.reference} gives no errors, so the uncertainty of the prediction is unknown."
    else:
        error = f"The predicted middle is uncertain by {span_text(sigma)} (1 sigma), from {chosen.reference}."
    if share is None:
        cover = "How much of the transit was observed cannot be said without a duration."
    else:
        cover = (
            f"Your measurements cover {share * 100:.0f} % of the predicted {_hours(window)}, with {n_in} inside it, "
            f"{before:.1f} h before and {after:.1f} h after it in the same night."
        )
    overlap = abs(diff) < half + (seen.duration or 0.0) / 2

    def decide(verdict: str, summary: str, *more: str) -> dict[str, Any]:
        out["verdict"], out["summary"] = verdict, summary
        reasons.extend(more)
        return out

    lost = sigma is not None and SIGMAS * sigma >= chosen.period / 2
    if seen.intervals and not touched and not elsewhere and sigma is not None and not lost:
        return decide(
            NOT_PREDICTED, f"No transit of {name} was expected during your exposures.",
            f"{when}. That is the transit nearest to it.", error,
        )  # fmt: skip
    if sigma is None:
        return decide(
            UNCERTAIN, f"The published times of {name} come without errors, so nothing can be concluded from them.",
            f"{when}.", error, cover,
        )  # fmt: skip
    if lost:
        return decide(
            UNCERTAIN, f"The published times of {name} are too uncertain by now to say when it transits.", error,
            f"Three times that error is more than half of the period of {span_text(chosen.period)}.",
        )  # fmt: skip
    if combined is None:
        if not overlap and abs(diff) > half + (seen.duration or 0.0) / 2 + SIGMAS * sigma:
            return decide(
                INCONSISTENT, f"The dip does not fall into the predicted transit of {name}.", f"{when}.", error, cover,
                "The timing error of your dip is not recorded, but the two do not even overlap.",
            )  # fmt: skip
        return decide(
            UNCERTAIN, f"The dip cannot be compared with {name}, because its own timing error is not recorded.",
            f"{when}.", error, cover, "Running the transit module again records the missing error.",
        )  # fmt: skip
    timing = f"{when}, {abs(diff) / combined:.1f} times the combined error of {span_text(combined)}."
    if not overlap and abs(diff) > SIGMAS * combined:
        return decide(
            INCONSISTENT, f"The dip does not fall into the predicted transit of {name}.", timing, error, cover
        )
    if not duration or SIGMAS * combined > duration:
        text = f"Three times the combined timing error is {span_text(SIGMAS * combined)}"
        text += (
            f", more than the transit itself ({_hours(duration)})."
            if duration
            else ", and no duration is known."
        )
        return decide(
            UNCERTAIN,
            f"The times are too uncertain to tell whether the dip belongs to {name}.",
            timing,
            error,
            text,
            cover,
        )
    if (
        (share or 0.0) < MIN_COVERAGE
        or n_in < MIN_IN_WINDOW
        or min(before, after) < 24 * MIN_BASELINE_SHARE * duration
    ):
        need = (
            f"A comparison needs {MIN_COVERAGE * 100:.0f} % of it, at least {MIN_IN_WINDOW} measurements inside and "
            f"{24 * MIN_BASELINE_SHARE * duration:.1f} h of normal light on both sides."
        )
        return decide(
            COVERAGE,
            f"Too little of the predicted transit of {name} was observed for a comparison.",
            cover,
            need,
            timing,
            error,
        )
    if abs(diff) > min(SIGMAS * combined, MAX_TIMING_SHARE * duration):
        late = "The dip overlaps the predicted transit, but its middle is too far off."
        cause = (
            "Published errors can be too small, and some planets are early or late because of others, so this does not "
            "rule the planet out."
        )
        return decide(
            INCONSISTENT, f"The time of the dip does not agree with the predicted transit of {name}.", timing, late, error,
            cover, cause,
        )  # fmt: skip

    depth = _shape(
        "depth", seen.depth, seen.depth_err, out["depth"], out["depth_err"], _percent, _percent_error
    )
    length = _shape(
        "duration",
        seen.duration,
        seen.duration_err,
        out["duration_d"],
        out["duration_err_d"],
        _hours,
        span_text,
    )
    states = (depth[0], length[0])
    facts = (timing, error, cover, depth[1], length[1])
    if depth[0] in ("differ", "gross", "doubtful"):
        warnings.append(
            "A depth can differ between filters. Light of a neighbouring star in the aperture makes a dip look shallower, "
            "and an eclipse of such a neighbour can imitate a transit."
        )
    if "gross" in states or ("differ" in states and "agree" not in states):
        return decide(
            INCONSISTENT,
            f"The dip comes at the predicted time of {name}, but it does not look like its transit.",
            *facts,
        )
    if "agree" in states and "doubtful" not in states:
        same = " and ".join(n for n, s in zip(("depth", "duration"), states, strict=True) if s == "agree")
        apart = next((n for n, s in zip(("depth", "duration"), states, strict=True) if s == "differ"), None)
        but = f", but the {apart} differs" if apart else ""
        return decide(
            CONSISTENT, f"The dip is consistent with a transit of {name}: its time and its {same} agree within the errors{but}.",
            *facts, "This does not prove that the planet caused it.",
        )  # fmt: skip
    return decide(
        UNCERTAIN,
        f"The dip comes at the predicted time of {name}, but neither depth nor duration can support that.",
        *facts,
    )


def _age(s: Solution, epochs: int, mid: float, sigma: float | None) -> list[str]:
    years = abs(mid - (s.t0 or mid)) / DAYS_PER_YEAR
    if years < OLD_YEARS and abs(epochs) < MANY_CYCLES:
        return []
    grown = f" Its published errors amount to {span_text(sigma)} by now." if sigma is not None else ""
    return [
        f"The prediction is carried over {abs(epochs):,} orbits ({years:.0f} years) from {s.reference}.{grown} "
        "A slow change of the period would not be included."
    ]


def _rivals(solutions: Sequence[Solution], chosen: Solution, mid: float, sigma: float | None) -> list[str]:
    """Publications with errors that put the same transit elsewhere than the chosen one does."""
    if sigma is None:
        return []
    found: dict[str, float] = {}
    for s in solutions:
        p = s.predict(mid)
        if s is chosen or p is None or p[2] is None:
            continue
        if abs(p[1] - mid) > SIGMAS * math.hypot(sigma, p[2]):
            found[s.reference] = p[1] - mid
    if not found:
        return []
    worst = max(found, key=lambda k: abs(found[k]))
    others = ", ".join(list(found)[:4]) + (f" and {len(found) - 4} more" if len(found) > 4 else "")
    side = "later" if found[worst] > 0 else "earlier"
    return [
        f"Other publications disagree with the chosen one by more than {SIGMAS:g} times the combined errors: {others}. "
        f"The largest difference is {span_text(found[worst])} {side} ({worst})."
    ]
