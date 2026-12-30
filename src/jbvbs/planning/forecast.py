"""The clouds of the coming night, from a public weather service. Only when the user has switched it on.

The service has to be told a place. It gets the one the Tonight page uses, rounded to 0.1 degrees (about 11 km), and nothing else.
A forecast is a calculation of the coming weather, not an observation, so it never changes the order or the points of the list.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..catalogues.client import Client
from ..catalogues.services import Service
from ..core import paths
from ..core.privacy import coarse
from ..core.settings import Settings

Site = tuple[float, float]
SERVICE = Service("forecast", "The weather service Open-Meteo", ("https://api.open-meteo.com/v1/forecast",))
CREDIT = "Clouds: Open-Meteo.com, CC BY 4.0."
WHAT_IS_SENT = (
    "The clouds come from Open-Meteo, a free weather service in Switzerland. It has to know the place, so the place this page uses is "
    "sent there, rounded to 0.1 degrees (about 11 km). Nothing else is sent: not your name, your files or what you want to look at. "
    "Like any website, it also sees your internet address.\n\n"
    "It is asked at most once an hour, and only while this page is open. You can switch it off again in Settings."
)
DAYS = 3
PAUSE = 1 / 24  # days between two questions
TOO_OLD = 0.5  # days
CLEAR = 30.0  # percent of cloud, below which an hour counts as clear
STEP = 1 / 144  # days: ten minutes
HOUR = 1 / 24


@dataclass(frozen=True, slots=True)
class Forecast:
    place: Site  # as it was sent
    fetched: float  # JD
    jd: tuple[float, ...]  # every hour
    cloud: tuple[float, ...]  # percent of the sky
    rain: tuple[float, ...]  # percent chance

    def covers(self, start: float, end: float) -> bool:
        return bool(self.jd) and self.jd[0] <= start and end <= self.jd[-1]

    def at(self, jd: float | np.ndarray) -> np.ndarray:
        return np.asarray(np.interp(jd, self.jd, self.cloud))

    def mean(self, start: float, end: float) -> float:
        return float(np.mean(self.at(np.linspace(start, end, max(2, round((end - start) / STEP) + 1)))))

    def wettest(self, start: float, end: float) -> float:
        """The highest chance of rain. Each value stands for the hour before it."""
        return max((r for t, r in zip(self.jd, self.rain, strict=True) if t > start and t - HOUR < end), default=0.0)


def rounded(site: Site) -> Site:
    lat, lon = coarse(site[0]), coarse(site[1])
    assert lat is not None and lon is not None
    return lat, lon


def read(text: str) -> dict[str, list[float]]:
    """{"jd", "cloud", "rain"} by the hour. ValueError on anything else."""
    hourly = json.loads(text)["hourly"]
    rows = [
        (float(t) / 86400 + 2440587.5, float(c), 0.0 if r is None else float(r))
        for t, c, r in zip(hourly["time"], hourly["cloud_cover"], hourly["precipitation_probability"], strict=True)
        if c is not None
    ]
    if len(rows) < 24 or not all(0 <= c <= 100 and 0 <= r <= 100 for _, c, r in rows):
        raise ValueError("no usable forecast in it")
    if any(not 0 < b[0] - a[0] < 0.2 for a, b in zip(rows, rows[1:], strict=False)):
        raise ValueError("hours are missing")
    return {"jd": [r[0] for r in rows], "cloud": [r[1] for r in rows], "rain": [r[2] for r in rows]}


def _file() -> Path:
    return paths.cache_dir() / "forecast.json"  # emptied with everything else that tells the place


def load(site: Site, now: float) -> Forecast | None:
    """The saved one, if it is for this place and not too old."""
    try:
        raw = json.loads(_file().read_text(encoding="utf-8"))
        found = Forecast((raw["place"][0], raw["place"][1]), float(raw["fetched"]), *(tuple(map(float, raw[k])) for k in ("jd", "cloud", "rain")))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    return found if found.place == rounded(site) and -0.01 < now - found.fetched < TOO_OLD else None


def fetch(store: object, cfg: Settings, site: Site, client: Client | None = None) -> Forecast:
    """Ask the service. It has a permission of its own, apart from the one for catalogues."""
    if client is None:
        client = Client(store, replace(cfg, online_enabled=cfg.weather_enabled))  # type: ignore[arg-type]
    place = rounded(site)
    params = {
        "latitude": f"{place[0]:.1f}", "longitude": f"{place[1]:.1f}", "hourly": "cloud_cover,precipitation_probability",
        "forecast_days": str(DAYS), "timeformat": "unixtime", "timezone": "GMT",
    }  # fmt: skip
    data = client.download(SERVICE, params, read)
    now = time.time() / 86400 + 2440587.5
    target = _file()
    partial = target.with_suffix(".partial")
    partial.write_text(json.dumps({"place": place, "fetched": now, **data}, separators=(",", ":")), encoding="utf-8")
    partial.replace(target)
    return Forecast(place, now, tuple(data["jd"]), tuple(data["cloud"]), tuple(data["rain"]))


# ---- in words -------------------------------------------------------------------------------------------
def sky(cloud: float) -> str:
    return "Clear" if cloud < 15 else "Mostly clear" if cloud < CLEAR else "Partly cloudy" if cloud < 60 else "Mostly cloudy" if cloud < 85 else "Overcast"


def clearest(f: Forecast, start: float, end: float) -> tuple[float, float] | None:
    """The longest clear stretch, of an hour or more."""
    t = np.linspace(start, end, max(2, round((end - start) / STEP) + 1))
    best, begin = (0.0, 0.0), None
    for at, good in zip([*t, end], [*(f.at(t) < CLEAR), False], strict=True):
        if good and begin is None:
            begin = float(at)
        elif not good and begin is not None:
            best, begin = max(best, (float(at) - begin, begin)), None
    return (best[1], best[1] + best[0]) if best[0] >= HOUR - 1e-6 else None


def words(f: Forecast, start: float, end: float, clock: Callable[[float], str]) -> str:
    """What the clouds are expected to do while it is dark."""
    text = f"Forecast for the dark hours: {sky(f.mean(start, end)).lower()}, {f.mean(start, end):.0f} % cloud on average."
    spell = clearest(f, start, end)
    if spell is None:
        text += " No clear hour is expected."
    elif spell[1] - spell[0] < end - start - 2 * STEP:
        text += f" Clearest from {clock(spell[0])} to {clock(spell[1])}."
    else:
        text += " It should stay clear all that time."
    if (wet := f.wettest(start, end)) >= 20:
        text += f" The chance of rain or snow reaches {wet:.0f} %."
    return text
