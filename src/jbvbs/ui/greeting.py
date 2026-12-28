"""What the home screen says: the greeting, and the smaller line below it. Every number comes from the database."""

from __future__ import annotations

from ..core.models import Status
from ..core.store import Store
from . import format as fmt

MAX_NAME = 40
LATE = ("Up late?", "Just one more sub?")


def clean_name(text: str) -> str:
    return " ".join(text.split())[:MAX_NAME].strip()


def greeting(name: str, hour: int) -> str:
    part = "morning" if 5 <= hour < 12 else "afternoon" if 12 <= hour < 18 else "evening"
    return f"Good {part}, {name}" if name else f"Good {part}"


def late_lines(hour: int) -> list[str]:
    return list(LATE) if hour >= 23 or hour < 5 else []


def facts(store: Store) -> list[str]:
    """Short true sentences about what is stored, over all datasets. Slow enough to belong in the background."""
    datasets = store.datasets()
    exposures = {}
    for d in datasets:
        for e in store.exposures(d.id, include_excluded=False, lights_only=True):
            exposures[e.content_id or e.path] = e  # the same file can be in several datasets
    out = []
    new, later = (len(store.candidates(status=s)) for s in (Status.NEW, Status.FOLLOW_UP))
    if new:
        out.append(f"{fmt.count(new, 'candidate')} {'is' if new == 1 else 'are'} waiting")
    if later:
        out.append(f"{fmt.count(later, 'candidate')} marked for follow-up")
    if exposures:
        seconds = sum(e.exposure_s or 0 for e in exposures.values())
        light = f", {fmt.duration(seconds)} of light in total" if seconds and all(e.exposure_s is not None for e in exposures.values()) else ""
        out.append(f"{fmt.count(len(exposures), 'exposure')}{light}")
        dates = sorted(e.date_obs for e in exposures.values() if fmt.parse_time(e.date_obs))
        if dates:
            out.append(f"Your newest exposure is from {fmt.date(dates[-1])}")
    elif not any(d.n_exposures for d in datasets):
        out.append("No exposures imported yet")
    return out
