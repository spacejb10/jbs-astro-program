"""What NOAA's Space Weather Prediction Center publishes, read into plain values, and what the values mean in plain words.

Every reader raises ValueError on something it does not understand, so that an error page is never stored as data.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from . import sun

GOES_LONG = "0.1-0.8nm"
CLASSES = (("A", 1e-8), ("B", 1e-7), ("C", 1e-6), ("M", 1e-5), ("X", 1e-4))
MAGNETIC = {"A": "Simple, one polarity", "B": "Two polarities, orderly", "BG": "Two polarities, somewhat mixed", "G": "Mixed polarities",
            "BD": "Complex: opposite polarities close together", "BGD": "Very complex", "GD": "Very complex", "D": "Complex"}  # fmt: skip


def jd_of(text: str) -> float:
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    t = t.replace(tzinfo=UTC) if t.tzinfo is None else t
    return t.timestamp() / 86400 + 2440587.5


def _rows(text: str, *needs: str) -> list[dict[str, Any]]:
    rows = json.loads(text)
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows) or not set(needs) <= set(rows[0]):
        raise ValueError("not the expected list")
    return rows


# ---- readers -----------------------------------------------------------------------------------------------
def read_regions(text: str) -> dict[str, Any]:
    """The newest list of sunspot groups. Regions whose spots have faded are left out."""
    rows = _rows(text, "observed_date", "region", "latitude", "carrington_longitude", "number_spots")
    days: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        days.setdefault(str(r["observed_date"]), []).append(r)
    newest = sorted(days, reverse=True)[:2]
    # a day that has only just begun may be listed before its spots are counted
    day = next((d for d in newest if any(r["number_spots"] for r in days[d]) or all(r.get("status") in ("f", "d") for r in days[d])), newest[0])
    keep = ("region", "latitude", "carrington_longitude", "area", "number_spots", "spot_class", "mag_class", "c_flare_probability", "m_flare_probability", "x_flare_probability")
    return {"day": day, "valid": jd_of(day) + 1, "groups": [{k: r.get(k) for k in keep} for r in days[day] if r["number_spots"]]}


def read_xrays(text: str) -> list[list[float]]:
    """[moment, watts per square metre], once a minute."""
    out = [[round(jd_of(r["time_tag"]), 5), float(r["flux"])] for r in _rows(text, "time_tag", "flux", "energy") if r["energy"] == GOES_LONG and r["flux"] and r["flux"] > 0]
    if not out:
        raise ValueError("no measurements in it")
    return sorted(out)


def read_flares(text: str) -> list[dict[str, Any]]:
    """The newest first. A week without any flare gives an empty list."""
    if json.loads(text) == []:
        return []
    rows = _rows(text, "begin_time", "max_time", "max_class", "end_time")
    out = [{"begin": jd_of(r["begin_time"]), "peak": jd_of(r["max_time"]), "end": jd_of(r["end_time"]) if r["end_time"] else None, "size": str(r["max_class"])}
           for r in rows if r["begin_time"] and r["max_time"] and r["max_class"]]  # fmt: skip
    return sorted(out, key=lambda f: -f["peak"])


def read_wind(text: str) -> dict[str, Any]:
    r = _rows(text, "proton_speed", "time_tag")[-1]
    return {"at": jd_of(r["time_tag"]), "speed": float(r["proton_speed"])}


def read_field(text: str) -> dict[str, Any]:
    r = _rows(text, "bt", "bz_gsm", "time_tag")[-1]
    return {"at": jd_of(r["time_tag"]), "total": float(r["bt"]), "north": float(r["bz_gsm"])}


def read_kp(text: str) -> list[list[Any]]:
    """[begin of three hours, Kp, whether it is a forecast]."""
    return [[jd_of(r["time_tag"]), float(r["kp"]), r["observed"] == "predicted"] for r in _rows(text, "time_tag", "kp", "observed")]


def read_aurora(text: str) -> dict[str, Any]:
    d = json.loads(text)
    grid = [0] * (360 * 181)
    points = d["coordinates"]
    if len(points) < 60000:
        raise ValueError("the map of the aurora is incomplete")
    for lon, lat, share in points:
        grid[int(lon) % 360 * 181 + int(lat) + 90] = int(share)
    return {"at": jd_of(d["Observation Time"]), "for": jd_of(d["Forecast Time"]), "grid": grid}


# ---- meaning -----------------------------------------------------------------------------------------------
def flare_class(flux: float) -> str:
    letter, base = next((c for c in reversed(CLASSES) if flux >= c[1]), CLASSES[0])
    size = math.floor(flux / base * 10 + 1e-6) / 10
    return f"{letter}{size:.1f}"


FLARES = {
    "A": "Hardly anything", "B": "Very weak", "C": "Weak, common, not noticed on Earth", "M": "Medium, can disturb radio for some minutes",
    "X": "Strong, can disturb radio for hours",
}  # fmt: skip


def now_words(flux: float) -> str:
    return {"A": "The Sun is very quiet right now.", "B": "The Sun is quiet right now.", "C": "The Sun is a little active right now.",
            "M": "A medium flare is going on.", "X": "A strong flare is going on."}[flare_class(flux)[0]]  # fmt: skip


def risk(g: dict[str, Any]) -> tuple[str, str]:
    """(one word, the chances behind it) for the next day."""
    c, m, x = (g.get(f"{k}_flare_probability") for k in "cmx")
    if c is None or m is None or x is None:
        return "Not stated", "NOAA gives no chance for this group."
    word = "High" if m >= 40 or x >= 10 else "Moderate" if m >= 10 else "Low"
    return word, f"Chance within a day: weak flare (C) {c} %, medium (M) {m} %, strong (X) {x} %"


def earths(area: float) -> float:
    """How many discs of the Earth cover the same area, from millionths of the Sun's visible half."""
    return area * sun.EARTH_DISCS


def earths_words(area: float | None) -> str:
    if area is None:
        return "Not stated"
    n = earths(area)
    if n < 0.75:
        return f"{n:.1f} times the Earth"
    return "As large as the Earth" if n < 1.25 else f"{n:.1f} times the Earth" if n < 10 else f"{n:.0f} times the Earth"


def wind_words(speed: float) -> str:
    return "slow" if speed < 350 else "usual" if speed < 500 else "fast" if speed < 700 else "very fast"


def field_words(north: float) -> str:
    if north <= -10:
        return "points strongly south, which lets a lot of energy in: good for aurora"
    if north <= -5:
        return "points south, which helps aurora"
    return "points slightly south, which hardly matters" if north < -1 else "does not point south, so little energy gets in"


def kp_words(kp: float) -> str:
    if kp < 4:
        return "no storm, aurora stays near the polar regions"
    if kp < 5:
        return "unsettled, aurora a little stronger near the polar regions"
    if kp < 7:
        return "a magnetic storm, aurora can be seen further from the poles than usual"
    return "a strong magnetic storm, aurora can be seen at middle latitudes"


@dataclass(frozen=True, slots=True)
class Chance:
    overhead: int  # percent
    nearby: int  # the best within some 800 km towards the pole: low above the horizon
    words: str


def aurora_at(grid: list[int], site: sun.Site) -> Chance:
    """The chance right above and towards the pole. The map covers the whole Earth, so nobody is told the place."""
    pole = 1 if site[0] >= 0 else -1
    lon, lat = round(site[1]) % 360, round(site[0])
    # NOAA's map carries a stray band of a few percent along the equator, where there is no aurora
    at = lambda x, y: grid[x % 360 * 181 + y + 90] if abs(y) >= 20 else 0  # noqa: E731
    overhead = at(lon, lat)
    nearby = max(at(lon + dx, max(-90, min(90, lat + pole * dy))) for dy in range(8) for dx in range(-5, 6))
    side = "north" if pole > 0 else "south"
    if overhead >= 50:
        words = "Likely overhead, if it is dark and clear"
    elif overhead >= 20:
        words = "Possible overhead, if it is dark and clear"
    elif nearby >= 30:
        words = f"Perhaps low in the {side}, if it is dark and clear"
    elif nearby >= 10:
        words = f"Small, low in the {side} at best"
    else:
        words = "Practically none"
    return Chance(overhead, nearby, words)
