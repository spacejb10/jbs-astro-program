"""Turn stored values into text. A missing value always reads "Not recorded"; nothing is guessed."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from ..core.models import CATEGORY_LABELS, Exposure, Measurement

NOT_RECORDED = "Not recorded"

STATUS_LABELS = {"new": "New", "reviewed": "Reviewed", "follow_up": "Follow-up", "dismissed": "Dismissed"}
RUN_STATUS_LABELS = {
    "running": "Running",
    "completed": "Completed",
    "insufficient_data": "Not enough data",
    "failed": "Failed",
    "cancelled": "Cancelled",
    "interrupted": "Interrupted",
    "not_run": "Not run",
}
QUALITY_LABELS = {"high": "Strong evidence", "medium": "Moderate evidence", "low": "Weak evidence"}
PROVENANCE_LABELS = {
    "observed": "Observed",
    "calculated": "Calculated",
    "modelled": "Modelled",
    "catalogue": "Catalogue",
    "interpretation": "Interpretation",
}
IMAGE_TYPE_LABELS = {
    "light": "Light",
    "dark": "Dark",
    "flat": "Flat",
    "bias": "Bias",
    "unknown": "Not labelled",
}


def missing(value: Any) -> bool:
    return value is None or value == "" or (isinstance(value, float) and not math.isfinite(value))


def count(n: int, singular: str, plural: str | None = None) -> str:
    return f"{n:,} {singular if n == 1 else plural or singular + 's'}"


def number(value: Any, digits: int = 6) -> str:
    """Significant-figure formatting without exponent noise for everyday magnitudes."""
    if missing(value):
        return NOT_RECORDED
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}" if abs(value) >= 10000 else str(value)
    if isinstance(value, float):
        if value == 0 or 1e-4 <= abs(value) < 10**digits:
            text = f"{value:.{digits}g}"
            return f"{value:.0f}" if "e" in text else text
        return f"{value:.{min(digits, 4)}g}"
    return str(value)


def with_unit(value: Any, unit: str, digits: int = 6) -> str:
    return NOT_RECORDED if missing(value) else f"{number(value, digits)} {unit}".strip()


def measurement(m: Measurement) -> str:
    """Value, 1-sigma uncertainty rounded to two significant figures, and unit."""
    if missing(m.value):
        return "Not measured"
    if (
        isinstance(m.value, (int, float))
        and not isinstance(m.value, bool)
        and m.uncertainty
        and math.isfinite(m.uncertainty)
    ):
        places = max(0, 1 - math.floor(math.log10(abs(m.uncertainty))))
        if places <= 9:
            return f"{m.value:.{places}f} ± {m.uncertainty:.{places}f} {m.unit}".strip()
    # Without a stated uncertainty more than four figures would suggest a precision nobody claimed. Positions and times
    # keep theirs. ``exact`` gives the stored value, for a tooltip.
    rounded = isinstance(m.value, float) and abs(m.value) < 1000 and m.unit not in _KEEP_FIGURES
    return f"{number(m.value, 4 if rounded else 6)} {m.unit}".strip()


_KEEP_FIGURES = {"deg", "°", "d", "days", "JD", "BJD"}


def exact(m: Measurement) -> str:
    """The value as stored, when ``measurement`` shows it rounded; otherwise an empty text."""
    if not isinstance(m.value, float) or not math.isfinite(m.value):
        return ""
    text = f"{m.value!r} {m.unit}".strip()
    return "" if text == measurement(m) else f"Stored value: {text}"


def duration(seconds: float | None) -> str:
    if missing(seconds):
        return NOT_RECORDED
    assert seconds is not None
    if seconds < 60:
        return f"{seconds:g} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def file_size(n: float) -> str:
    for unit in ("bytes", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit != "MB" else f"{n:.1f} MB"
        n /= 1024
    return f"{n:.2f} GB"


def parse_time(iso: str | None) -> datetime | None:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None


def date(iso: str | None) -> str:
    t = parse_time(iso)
    return f"{t.day} {t:%b %Y}" if t else (iso or NOT_RECORDED)


def date_time(iso: str | None, seconds: bool = True) -> str:
    t = parse_time(iso)
    if t is None:
        return iso or NOT_RECORDED
    return f"{t:%Y-%m-%d %H:%M:%S}" if seconds else f"{t:%Y-%m-%d %H:%M}"


def short_time(iso: str | None) -> str:
    """ "26 Dec 04:19": for lists where the full time is shown elsewhere."""
    t = parse_time(iso)
    return f"{t.day} {t:%b %H:%M}" if t else ""


def date_range(isos: list[str]) -> str:
    stamps = sorted(i for i in isos if parse_time(i))
    if not stamps:
        return NOT_RECORDED
    first, last = date(stamps[0]), date(stamps[-1])
    return first if first == last else f"{first} to {last}"


def _sexagesimal(value: float, width: int, places: int) -> str:
    unit = 10**places
    total = round(abs(value) * 3600 * unit)
    sec, whole = total % (60 * unit), total // (60 * unit)
    return f"{whole // 60:0{width}d} {whole % 60:02d} {sec / unit:0{3 + places if places else 2}.{places}f}"


def ra(deg: float | None) -> str:
    if missing(deg):
        return NOT_RECORDED
    assert deg is not None
    hours = (deg % 360) / 15
    if round(hours * 36000) >= 24 * 36000:  # rounds up to 24 h
        hours = 0.0
    return _sexagesimal(hours, 2, 1)


def dec(deg: float | None) -> str:
    if missing(deg):
        return NOT_RECORDED
    assert deg is not None
    return ("-" if deg < 0 else "+") + _sexagesimal(deg, 2, 0)


def size(e: Exposure) -> str:
    if not e.width or not e.height:
        return NOT_RECORDED
    text = f"{e.width} x {e.height} px"
    return text + (f", {e.channels} colour planes" if e.channels > 1 else "")


def binning(e: Exposure) -> str:
    if e.xbinning is None and e.ybinning is None:
        return NOT_RECORDED
    x, y = e.xbinning or e.ybinning, e.ybinning or e.xbinning
    return f"{x} x {y}"


def category(key: str) -> str:
    return CATEGORY_LABELS.get(key, key.replace("_", " ").capitalize())


def run_status(key: str) -> str:
    return RUN_STATUS_LABELS.get(key, key.replace("_", " ").capitalize())
