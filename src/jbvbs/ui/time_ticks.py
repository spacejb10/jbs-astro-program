"""Round clock marks for time axes. Pure arithmetic, shared by the light curves and the timeline."""

from __future__ import annotations

import math

from ..reporting.text import jd_to_utc

_NICE_S = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200)  # fmt: skip


def nice_seconds(span_s: float, room: int) -> int:
    """The smallest round step that puts at most ``room`` marks on the span. Whole days beyond half a day."""
    need = span_s / max(1, room)
    return next((s for s in _NICE_S if s >= need), 86400 * max(1, math.ceil(need / 86400)))


def clock(jd: float, step_s: float, dated: bool, year: bool = False) -> str:
    """UTC label of a mark. The date is added when the axis covers more than one, and the year likewise."""
    t = jd_to_utc(jd + 0.0005 / 86400)
    if t is None:
        return ""
    day = f"{t.day} {t:%b}" + (f" {t.year}" if year else "")
    if step_s >= 86400:
        return day
    text = f"{t:%H:%M:%S}" if step_s < 60 else f"{t:%H:%M}"
    return f"{day} {text}" if dated else text


def marks(first: float, last: float, step_s: float) -> list[float]:
    """Julian dates between two others that are whole multiples of the step after midnight UTC."""
    midnight = math.floor(first - 0.5) + 0.5
    step = step_s / 86400
    n0, n1 = math.ceil((first - midnight) / step - 1e-6), math.floor((last - midnight) / step + 1e-6)
    return [midnight + n * step for n in range(n0, n1 + 1)]
