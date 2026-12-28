"""Wording, number formatting and escaping shared by every export. A missing value is never replaced."""

from __future__ import annotations

import csv
import io
import math
import os
import re
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .. import APP_NAME, __version__
from ..core.errors import JbvbsError
from ..core.models import CATEGORY_LABELS, Measurement

NOT_RECORDED = "Not recorded"
NOT_MEASURED = "Not measured"
STAMP = f"{APP_NAME} {__version__}"

UNVERIFIED = (
    "Candidates are unverified. Each one is a possible detection reported by software, with other explanations still "
    "open. The evidence label describes how strong the evidence is. It is not a probability."
)
NOT_VALIDATED = (
    "The detection methods of this software have been tried on one night of real exposures only (one target, one colour "
    "camera) and are not validated: how much they miss is unknown. Missed events and false "
    "candidates must both be expected."
)
NO_DATA = "No observational data has been supplied for this dataset."

STATUS_LABELS = {"new": "New", "reviewed": "Reviewed", "follow_up": "Follow-up", "dismissed": "Dismissed"}
QUALITY_LABELS = {"high": "Strong evidence", "medium": "Moderate evidence", "low": "Weak evidence"}
PROVENANCE_LABELS = {
    "observed": "Observed",
    "calculated": "Calculated",
    "modelled": "Modelled",
    "catalogue": "Catalogue",
    "interpretation": "Unverified interpretation",
}
PROVENANCE_MEANING = {
    "observed": "Read directly from the FITS pixels or header",
    "calculated": "Derived from observed values",
    "modelled": "A fitted or predicted value",
    "catalogue": "External information, not measured by this telescope",
    "interpretation": "A reading of the evidence that nobody has verified",
}

# Never write a report over an observation, whatever path was asked for.
FITS_SUFFIXES = {".fit", ".fits", ".fts", ".fz", ".gz"}


# ---- values ------------------------------------------------------------------------------------
def missing(value: Any) -> bool:
    return value is None or value == "" or (isinstance(value, float) and not math.isfinite(value))


def number(value: Any, digits: int = 6) -> str:
    """Significant figures for reading. Exports for further calculation use ``csv_value`` instead."""
    if missing(value):
        return NOT_RECORDED
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        if value == 0 or 1e-4 <= abs(value) < 10**digits:
            text = f"{value:.{digits}g}"
            return f"{value:.0f}" if "e" in text else text
        if 10**digits <= abs(value) < 1e9:  # Julian dates need their decimals
            return f"{value:.6f}".rstrip("0").rstrip(".")
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(number(v, digits) for v in value)
    return str(value)


def with_unit(value: Any, unit: str) -> str:
    return NOT_RECORDED if missing(value) else f"{number(value)} {unit}".strip()


def measured(m: Measurement) -> str:
    """Value, one-sigma uncertainty to two significant figures, unit."""
    if missing(m.value):
        return NOT_MEASURED
    v, u = m.value, m.uncertainty
    if isinstance(v, (int, float)) and not isinstance(v, bool) and u and math.isfinite(u) and u > 0:
        places = max(0, 1 - math.floor(math.log10(u)))
        if places <= 9:
            return f"{v:.{places}f} ± {u:.{places}f} {m.unit}".strip()
        return f"{v:.6g} ± {u:.2g} {m.unit}".strip()
    # Four figures at most where no uncertainty is stated, so that no precision is suggested that nobody claimed.
    rounded = isinstance(v, float) and abs(v) < 1000 and m.unit not in KEEP_FIGURES
    return f"{number(v, 4 if rounded else 6)} {m.unit}".strip()


KEEP_FIGURES = {"deg", "°", "d", "days", "JD", "BJD"}  # positions and times
STRENGTH_MEANING = "The strength of the evidence says how well the measurements support a reading. It is not a probability."
_NAME = r'[^\\/\n:*?"<>|]+'
_FOLDERS = re.compile(rf"\b[A-Za-z]:\\(?:{_NAME}\\)*|\b[A-Za-z]:/(?:{_NAME}/)*|\\\\(?:{_NAME}\\)+")
_COLUMNS = {
    "jd_utc_mid": "Mid-exposure (JD, UTC)", "fwhm_px": "Star size (px)", "n_sources": "Stars found", "sky_adu": "Sky (ADU)",
    "sky_rms": "Sky scatter (ADU)", "saturated_px": "Saturated pixels", "gradient_pct": "Sky gradient (%)",
    "shift_x_px": "Shift x (px)", "shift_y_px": "Shift y (px)", "rotation_deg": "Rotation (°)", "snr": "Signal to noise",
    "best_dip_snr": "Best dip, signal to noise", "rms": "Scatter", "x": "x", "y": "y", "ra_deg": "RA (°)", "dec_deg": "Dec (°)",
    "x1": "x1", "y1": "y1", "x2": "x2", "y2": "y2",
}  # fmt: skip
_UNITS = {"px": "px", "adu": "ADU", "pct": "%", "deg": "°", "h": "h", "sigma": "sigma"}


def short_paths(text: str) -> str:
    """File names without the folders they are in."""
    return _FOLDERS.sub("", text)


def column_title(key: str) -> str:
    """A heading people can read for the name a module gave its column."""
    if key in _COLUMNS:
        return _COLUMNS[key]
    words = key.split("_")
    unit = _UNITS.get(words[-1]) if len(words) > 1 else None
    text = " ".join(words[:-1] if unit else words)
    return (text[:1].upper() + text[1:]) + (f" ({unit})" if unit else "")


def category(key: str) -> str:
    return CATEGORY_LABELS.get(key, key.replace("_", " ").capitalize())


def count(n: int, singular: str, plural: str | None = None) -> str:
    return f"{n:,} {singular if n == 1 else plural or singular + 's'}"


def date_time(iso: str | None) -> str:
    """ "2026-12-26 04:19:00" (UTC); text that is not a time is shown as it was written."""
    if not iso:
        return NOT_RECORDED
    try:
        return f"{datetime.fromisoformat(iso.replace('Z', '+00:00')):%Y-%m-%d %H:%M:%S}"
    except ValueError:
        return iso


def jd_to_utc(jd: float | None) -> datetime | None:
    """Calendar date of a Julian date in UTC, to the millisecond (a stored JD resolves about 0.04 ms)."""
    if jd is None or not math.isfinite(jd) or not 1721425.5 <= jd < 5373484.5:  # years 1 to 9999
        return None
    ms = round((jd - 2440587.5) * 86_400_000)  # JD 2440587.5 = 1970-01-01 00:00
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=ms)


def jd_to_iso(jd: float | None) -> str:
    """Empty for a missing time."""
    t = jd_to_utc(jd)
    return t.replace(tzinfo=None).isoformat(timespec="milliseconds") + "Z" if t else ""


# ---- CSV ---------------------------------------------------------------------------------------
_FORMULA = ("=", "+", "-", "@", "\t", "\r", "\n")


def csv_value(value: Any) -> str:
    """Full precision for numbers, an empty field for missing values, and no text a spreadsheet would execute."""
    if missing(value):
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return repr(value) if isinstance(value, float) else str(value)
    if hasattr(value, "item"):  # numpy scalar
        return csv_value(value.item())
    text = str(value)
    return "'" + text if text.startswith(_FORMULA) else text


def csv_comment(text: str) -> str:
    """One '#' line. A separator followed by a formula sign would open a new, live spreadsheet cell."""
    flat = re.sub(r"[\r\n]+", " ", text).replace('"', "'")
    return "# " + re.sub(r"([,;\t]\s*)([=+\-@])", r"\1'\2", flat)


def csv_text(columns: Sequence[str], rows: Iterable[Sequence[Any]], notes: Sequence[str] = ()) -> str:
    """Notes as '#' lines (the first says how many), then one header row, then the data."""
    out = io.StringIO()
    if notes:
        lead = f"The first {len(notes) + 1} lines start with # and describe the table below. An empty field means missing."
        for n in (lead, *notes):
            out.write(csv_comment(n) + "\r\n")
    w = csv.writer(out)
    w.writerow([csv_value(c) for c in columns])
    for r in rows:
        w.writerow([csv_value(v) for v in r])
    return out.getvalue()


def write_csv(path: Path, text: str) -> None:
    """UTF-8 with a byte-order mark, which spreadsheets need to show ± and accents correctly."""
    path.write_bytes(text.encode("utf-8-sig"))


# ---- files -------------------------------------------------------------------------------------
_RESERVED = {"con", "prn", "aux", "nul", *(f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10))}


def safe_filename(text: str, fallback: str = "export", limit: int = 80) -> str:
    """A file name Windows accepts, built from any label. No folder part can survive."""
    name = re.sub(r"[^\w\-. ()+]", "_", text, flags=re.UNICODE)
    name = re.sub(r"_{2,}", "_", name).strip(" ._")[:limit].strip(" ._")
    if not name:
        return fallback
    return f"_{name}" if name.split(".")[0].strip().lower() in _RESERVED else name


def free_name(path: Path) -> Path:
    """The path itself, or "name (2).ext" and so on when something is already there."""
    n, out = 2, path
    while out.exists():
        out = path.with_name(f"{path.stem} ({n}){path.suffix}")
        n += 1
    return out


@contextmanager
def atomic(path: Path) -> Iterator[Path]:
    """Write to a temporary neighbour, then rename: a crash can never leave half a file under the final name."""
    if path.suffix.lower() in FITS_SUFFIXES:
        raise JbvbsError("An export cannot be saved under a FITS file name.")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        yield tmp
        os.replace(tmp, path)
    except PermissionError as exc:
        raise JbvbsError(
            f"{path.name} could not be written. It may be open in another program, or the folder may be protected."
        ) from exc
    except OSError as exc:
        raise JbvbsError(f"{path.name} could not be written: {exc.strerror or exc}.") from exc
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
