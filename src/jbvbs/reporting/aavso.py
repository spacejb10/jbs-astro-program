"""Measurements of a variable star as a file for the AAVSO, in its Extended File Format.

Written after https://docs.aavso.org/file-formats/aavso-aid-file-format. The magnitude is the standardized one of that
page: (star, instrumental) - (comparison, instrumental) + (comparison, from the chart). Nothing is sent anywhere.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..core.errors import JbvbsError
from ..core.models import LightCurve
from . import curves as cv
from .text import STAMP, atomic

FILTERS = (
    ("V", "Johnson V"), ("B", "Johnson B"), ("R", "Cousins R"), ("I", "Cousins I"), ("SG", "Sloan g"), ("SR", "Sloan r"), ("SI", "Sloan i"),
    ("TG", "Green pixels of a colour camera"), ("TB", "Blue pixels of a colour camera"), ("TR", "Red pixels of a colour camera"),
    ("CV", "No filter, V magnitudes"), ("CR", "No filter, R magnitudes"),
)  # fmt: skip
COLUMNS = "#NAME,DATE,MAG,MERR,FILT,TRANS,MTYPE,CNAME,CMAG,KNAME,KMAG,AMASS,GROUP,CHART,NOTES"
PER_MAG = 2.5 / math.log(10)
ZERO = 25.0  # instrumental magnitudes are -2.5 log(ADU) + this; it cancels


@dataclass(slots=True)
class Details:
    name: str  # of the variable star
    observer: str  # the AAVSO's code for the observer
    filter: str
    comparison: str  # label on the chart, or AUID
    magnitude: float  # of the comparison star, from the chart
    chart: str
    check: str = ""


def likely_filter(lc: LightCurve) -> str:
    if lc.plane in ("G", "B", "R"):
        return f"T{lc.plane}"
    name = (lc.filter or "").strip().casefold()
    known = {"v": "V", "b": "B", "r": "R", "i": "I", "johnson v": "V", "johnson b": "B", "g'": "SG", "r'": "SR", "i'": "SI",
             "sg": "SG", "sr": "SR", "si": "SI", "sloan g": "SG", "sloan r": "SR", "sloan i": "SI"}  # fmt: skip
    return known.get(name, "CV")


def problem_with(d: Details) -> str | None:
    """What is missing or too long, in words, or None."""
    for value, what, most in (
        (d.name, "the name of the star", 30), (d.observer, "your AAVSO observer code", 10),
        (d.comparison, "the label of the comparison star", 20), (d.chart, "the chart ID", 20),
    ):  # fmt: skip
        if not value.strip():
            return f"Enter {what}."
        if len(value.strip()) > most:
            return f"This is too long for {what}: at most {most} characters."
    if len(d.check.strip()) > 20:
        return "This is too long for the label of the check star: at most 20 characters."
    if any(c in f"{d.name}{d.observer}{d.comparison}{d.chart}{d.check}" for c in ",|\n\r#"):
        return "Commas and the signs | and # cannot be used in these fields."
    if d.filter not in dict(FILTERS):
        return "Choose a filter."
    if not math.isfinite(d.magnitude) or not -2 <= d.magnitude <= 25:
        return "Enter the magnitude of the comparison star from the chart, for example 11.3."
    return None


def _light(lc: LightCurve) -> dict[int, tuple[float, float]]:
    """exposure -> (instrumental magnitude, error) of the measurements that may be used."""
    raw = lc.aux.get("raw_flux", [])
    scale = lc.stats.get("error_scale")
    scale = float(scale) if isinstance(scale, (int, float)) and scale > 0 else 1.0
    out = {}
    for i, eid in enumerate(lc.exposure_ids):
        f, rel, err = raw[i] if i < len(raw) else None, lc.rel_flux[i], lc.rel_flux_err[i]
        if f is None or rel is None or err is None or f <= 0 or rel <= 0 or cv.is_blocking(lc.flags[i]):
            continue
        out[eid] = (ZERO - 2.5 * math.log10(f), PER_MAG * scale * err / rel)
    return out


def lines(star: LightCurve, comparison: LightCurve, check: LightCurve | None, d: Details) -> list[str]:
    """The whole file. Raises when there is nothing to report."""
    if problem := problem_with(d):
        raise JbvbsError(problem)
    v, c, k = _light(star), _light(comparison), _light(check) if check else {}
    name, comp, chart, check_name = (t.strip() for t in (d.name, d.comparison, d.chart, d.check))
    out = [
        "#TYPE=EXTENDED", f"#OBSCODE={d.observer.strip().upper()}", f"#SOFTWARE={STAMP.replace(',', ' ')[:255]}", "#DELIM=,", "#DATE=JD",
        f"#OBSTYPE={'DSLR' if star.plane in ('G', 'B', 'R') else 'CCD'}", COLUMNS,
    ]  # fmt: skip
    head = len(out)
    for eid, jd in zip(star.exposure_ids, star.jd_utc_mid, strict=True):
        if eid not in v or eid not in c:
            continue
        mag, error = v[eid][0] - c[eid][0] + d.magnitude, math.hypot(v[eid][1], c[eid][1])
        checked = eid in k and check_name
        out.append(",".join((
            name, f"{jd:.6f}", f"{mag:.3f}", f"{min(max(error, 0.001), 9.999):.3f}", d.filter, "NO", "STD", comp, f"{c[eid][0]:.3f}",
            check_name if checked else "na", f"{k[eid][0]:.3f}" if checked else "na",
            "na",  # the airmass would tell where the observer lives
            "na", chart, "na",
        )))  # fmt: skip
    if len(out) == head:
        raise JbvbsError("No exposure has a usable measurement of both the star and the comparison star.")
    return out


def export(star: LightCurve, comparison: LightCurve, check: LightCurve | None, d: Details, path: Path) -> Path:
    text = "\n".join(lines(star, comparison, check, d)) + "\n"
    with atomic(path) as tmp:
        tmp.write_text(text, encoding="ascii", errors="replace", newline="\r\n")
    return path


def spread(star: LightCurve, others: Sequence[LightCurve]) -> int:
    """Exposures in which all of them were measured."""
    ids = set(_light(star))
    for lc in others:
        ids &= set(_light(lc))
    return len(ids)
