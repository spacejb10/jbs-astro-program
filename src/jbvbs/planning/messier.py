"""The 110 objects of Messier's list, when each is best seen from a place, and which of them lie in a picture."""

from __future__ import annotations

import calendar
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache
from typing import Any

import numpy as np

from ..catalogues import events as ev
from ..planetary import tonight as planets
from . import tonight as tn

COUNT = 110
LEAST_PX = 8  # an object smaller than this in a picture is not worth keeping
# Four that the list of targets leaves out, because they are not what people usually photograph, or carry another name there.
ODD = (
    tn.Target("M 24", "IC 4715", "Sagittarius Star Cloud", "Star cloud", 274.2, -18.55, 90.0, None, 4.6, 3),
    tn.Target("M 40", "Winnecke 4", "", "Double star", 185.552, 58.083, 0.9, None, 9.0, 3),
    tn.Target("M 73", "NGC 6994", "", "Group of four stars", 314.75, -12.633, 2.8, None, 9.0, 3),
)
SPINDLE = "NGC 5866"  # M 102
NOTES = {
    24: "Not a cluster but a bright part of the Milky Way, seen through a gap in the dust.",
    40: "Two stars that only happen to stand close together. Messier was looking for a nebula somebody had reported there.",
    73: "Four stars that only look like a group.",
    102: "Messier's own notes are unclear here. Most lists take this galaxy; others say he had seen M 101 a second time.",
}
ENOUGH = 0.7  # a month counts as good with this share of the hours of the best one


def number(t: tn.Target) -> int:
    return int(t.name.split()[1])


@cache
def objects() -> tuple[tn.Target, ...]:
    """All 110 in the order of their numbers."""
    known = [t for t in tn.targets() if t.name.startswith("M ")]
    spindle = next(t for t in tn.targets() if t.name == SPINDLE)
    known += [*ODD, replace(spindle, name="M 102", other=SPINDLE, common="Spindle Galaxy", fame=3)]
    return tuple(sorted(known, key=number))


def inside(picture: Any) -> list[tuple[tn.Target, float, float]]:
    """Those whose middle lies in a picture with a known position, and where. Nothing is asked online for this."""
    found = objects()
    x, y = picture.to_pixels([t.ra for t in found], [t.dec for t in found])
    return [(t, float(a), float(b)) for t, a, b in zip(found, x, y, strict=True) if a == a and (t.size or 0) * 60 / picture.scale >= LEAST_PX]


@dataclass(frozen=True, slots=True)
class Season:
    months: tuple[int, ...]  # 1 to 12
    top: float  # the greatest height it ever reaches


def seasons(site: tn.Site, year: int, wanted: Callable[[], bool] = lambda: True) -> dict[int, Season]:
    """For each number the months in which it stands above 30 degrees for the most hours of darkness or deep twilight."""
    found = objects()
    hours = np.zeros((12, len(found)))
    for m in range(12):
        if not wanted():
            return {}
        night = planets.night_of(datetime(year, m + 1, 15, 12, tzinfo=UTC).timestamp() / 86400 + 2440587.5, site)
        t = night.jd[night.sun < tn.TWILIGHT]  # the same limit in every month, or short summer nights would leave gaps
        if t.size < 2:
            continue
        step = float(night.jd[1] - night.jd[0]) * 24
        for i, g in enumerate(found):
            hours[m, i] = np.count_nonzero(ev.altitude(t, np.radians(g.ra), np.radians(g.dec), *site) >= tn.LOW) * step
    out = {}
    for i, g in enumerate(found):
        best = float(hours[:, i].max())
        good = tuple(int(m) + 1 for m in np.flatnonzero(hours[:, i] >= ENOUGH * best)) if best >= tn.LEAST_HOURS else ()
        out[number(g)] = Season(good, 90 - abs(site[0] - g.dec))
    return out


def months_text(months: Sequence[int]) -> str:
    """ "October to January", with the turn of the year in the middle of a season."""
    if len(months) == 12:
        return "All year"
    chosen = set(months)
    for m in range(12):  # short summer nights can push a month or two out of the middle of a season
        before, *gap, after = [(m + i) % 12 + 1 for i in range(4)]
        if {before, after} <= chosen or (before in chosen and gap[1] in chosen):
            chosen |= set(gap)
    begins = [m for m in sorted(chosen) if (m - 2) % 12 + 1 not in chosen]
    if not begins:
        return "All year"
    parts = []
    for a in begins:
        b = a
        while b % 12 + 1 in chosen:
            b = b % 12 + 1
        parts.append(calendar.month_name[a] if a == b else f"{calendar.month_name[a]} to {calendar.month_name[b]}")
    return ", ".join(parts)


def season_text(s: Season) -> str:
    if s.months:
        return months_text(s.months)
    if s.top < 0:
        return "Never rises at your place"
    return f"Low at your place, {s.top:.0f}° at most" if s.top < tn.LOW + 5 else "Never high for an hour while it is dark"
