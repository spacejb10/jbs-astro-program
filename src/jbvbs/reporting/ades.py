"""Places of an asteroid as a file for the Minor Planet Center, in ADES (pipe-separated, version 2022).

Written after https://www.minorplanetcenter.net/iau/info/ADES.html and the schema submit.xsd of IAU-ADES. Nothing is sent anywhere.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .. import APP_NAME, __version__
from ..core.errors import JbvbsError
from .text import atomic, jd_to_utc

DESIGNS = ("Reflector", "Refractor", "Schmidt-Cassegrain", "Maksutov-Cassegrain", "Ritchey-Chretien", "Astrograph", "Camera lens")
DETECTORS = (("CMO", "CMOS"), ("CCD", "CCD"))
NEW_CODE = "XXX"  # stands for an observatory that is asking for its code
VERSION = "# version=2022"
COLUMNS = ("permID", "provID", "trkSub", "mode", "stn", "obsTime", "ra", "dec", "rmsRA", "rmsDec", "astCat", "mag", "rmsMag", "band", "photCat",
           "logSNR", "seeing", "exp", "rmsFit", "nStars")  # fmt: skip

# The patterns of the schema for what an amateur can meet
_NUMBER = re.compile(r"\d+[IPD]?(-[A-Z]{1,2})?")
_PROVISIONAL = re.compile(r"\d{4} [A-HJ-Y][A-HJ-Z]\d*|\d{4} (P-L|T-[123])|[ADCPX]/\d{4} [A-Z]{1,2}\d*(-[A-Z])?|A[89]\d{2} [A-HJ-Y][A-HJ-Z]")
_OWN = re.compile(r"(?=.*\d)[-A-Za-z0-9_]{1,8}")
_LED_BY_NUMBER = re.compile(r"\(?(\d+)\)?\s+(?!\d)(?![A-Z]{2}\d*$)[A-Za-z].*")


@dataclass(frozen=True, slots=True)
class Place:
    """One exposure. Degrees (ICRS), errors in arcseconds, magnitudes in Gaia's G."""

    jd_utc: float
    ra: float
    dec: float
    rms_ra: float
    rms_dec: float
    mag: float | None
    rms_mag: float | None
    snr: float
    seeing: float | None  # arcsec
    exposure_s: float | None
    rms_fit: float  # of the stars around the fit
    n_stars: int


@dataclass(slots=True)
class Details:
    designation: str
    code: str  # of the observatory
    observer: str
    design: str
    aperture_m: float
    detector: str  # one of DETECTORS


def identify(text: str) -> tuple[str, str] | None:
    """Which column a designation belongs in, and how it is written there. None if it is none."""
    text = " ".join(text.split())
    if _PROVISIONAL.fullmatch(text):
        return "provID", text
    if m := _LED_BY_NUMBER.fullmatch(text):  # "433 Eros", "(433) Eros"
        return "permID", m[1]
    plain = text.strip("()")
    if _NUMBER.fullmatch(plain):
        return "permID", plain
    return ("trkSub", text) if _OWN.fullmatch(text) else None


def problem_with(d: Details) -> str | None:
    """What is missing or wrong, in words, or None."""
    found = identify(d.designation)
    if not d.designation.strip():
        return "Enter the number or the designation of the asteroid."
    if found is None:
        return "This is no number or designation. Examples: 433, or 2009 KO42. A name alone, such as Eros, is not accepted there."
    code = d.code.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{3,4}", code):
        return f"An observatory code has three or four letters and digits. Without one yet, use {NEW_CODE}."
    if found[0] == "trkSub" and code == NEW_CODE:
        return "To ask for an observatory code, only known asteroids count, so give the number or the designation."
    if not _clean(d.observer):
        return "Enter your name, as first initial and last name."
    if not (math.isfinite(d.aperture_m) and 0.01 <= d.aperture_m <= 12):
        return "Enter the diameter of the telescope in millimetres, for example 200."
    return None


def _clean(text: str) -> str:
    return " ".join(text.replace("|", " ").split())[:100]


def _moment(jd: float) -> str:
    """To a tenth of a second. No amateur's clock is better."""
    t: datetime | None = jd_to_utc(round(jd * 864_000) / 864_000)
    if t is None:
        raise JbvbsError("An exposure has no valid time.")
    return f"{t:%Y-%m-%dT%H:%M:%S}.{t.microsecond // 100_000}Z"


def _row(d: Details, p: Place) -> dict[str, str]:
    column, name = identify(d.designation) or ("", "")
    out = {
        column: name, "mode": d.detector, "stn": d.code.strip().upper(), "obsTime": _moment(p.jd_utc),
        "ra": f"{p.ra % 360:.6f}", "dec": f"{p.dec:.6f}", "rmsRA": f"{p.rms_ra:.3f}", "rmsDec": f"{p.rms_dec:.3f}", "astCat": "Gaia3",
        "logSNR": f"{math.log10(p.snr):.2f}", "rmsFit": f"{p.rms_fit:.3f}", "nStars": str(p.n_stars),
    }  # fmt: skip
    if out["ra"] == "360.000000":
        out["ra"] = "0.000000"
    if p.mag is not None and p.rms_mag is not None:
        out |= {"mag": f"{p.mag:.2f}", "rmsMag": f"{p.rms_mag:.2f}", "band": "G", "photCat": "Gaia3"}
    if p.seeing:
        out["seeing"] = f"{p.seeing:.1f}"
    if p.exposure_s:
        out["exp"] = f"{p.exposure_s:.4g}"
    return out


def block(d: Details, places: Sequence[Place]) -> str:
    """One set of observations with its heading, as text."""
    if problem := problem_with(d):
        raise JbvbsError(problem)
    detector = dict(DETECTORS)[d.detector]
    head = [
        "# observatory", f"! mpcCode {d.code.strip().upper()}", "# submitter", f"! name {_clean(d.observer)}", "# observers",
        f"! name {_clean(d.observer)}", "# measurers", f"! name {_clean(d.observer)}", "# telescope", f"! design {_clean(d.design)}",
        f"! aperture {d.aperture_m:.3g}", f"! detector {detector}", "# software", f"! astrometry {APP_NAME} {__version__}",
        f"! photometry {APP_NAME} {__version__}",
    ]  # fmt: skip
    rows = [_row(d, p) for p in sorted(places, key=lambda p: p.jd_utc)]
    used = [c for c in COLUMNS if any(c in r for r in rows)]
    wide = {c: max(len(c), *(len(r.get(c, "")) for r in rows)) for c in used}
    return "\n".join([*head, "|".join(f"{c:<{wide[c]}}" for c in used), *("|".join(f"{r.get(c, ''):<{wide[c]}}" for c in used) for r in rows)]) + "\n"


def _entries(text: str) -> set[tuple[str, str]]:
    """(name of the asteroid, time) of every line of a report."""
    out, names = set(), []
    for line in text.splitlines():
        if not line.strip() or line[0] in "#!":
            continue
        cells = [c.strip() for c in line.split("|")]
        if "obsTime" in cells:
            names = cells
        elif len(cells) == len(names):
            r = dict(zip(names, cells, strict=True))
            out.add((r.get("permID") or r.get("provID") or r.get("trkSub") or "", r["obsTime"]))
    return out


def export(d: Details, places: Sequence[Place], path: Path, add: bool = False) -> Path:
    """Write a new report, or ``add`` to one that is there already: a first report needs ten asteroids in one file."""
    new, before = block(d, places), VERSION + "\n"
    if add:
        try:
            before = path.read_text("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise JbvbsError(f"{path.name} could not be read.") from exc
        if not before.startswith(VERSION) or not _entries(before):
            raise JbvbsError(f"{path.name} is no report of this kind, so nothing was added to it.")
        if _entries(before) & _entries(new):
            raise JbvbsError(f"{path.name} holds these places already, so nothing was added to it.")
        before = before.rstrip("\n") + "\n"
    with atomic(path) as tmp:
        tmp.write_text(before + new, encoding="utf-8", newline="\n")
    return path
