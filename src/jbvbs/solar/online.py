"""Where the measurements and pictures come from, and the saved copies. Nothing saved is ever handed out without its age.

Every request is the same for everybody: none says where the user is. Files are kept in ``<data>/solar``, one per source,
and replace each other, so they take about 2 MB.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..catalogues.client import Client
from ..catalogues.services import Service
from ..core import paths
from ..core.errors import JbvbsError
from . import station, weather

SWPC = "https://services.swpc.noaa.gov/"
SDO = "https://sdo.gsfc.nasa.gov/assets/img/browse/"
MINUTE, HOUR = 1 / 1440, 1 / 24


@dataclass(frozen=True, slots=True)
class Source:
    key: str
    name: str
    url: str
    read: Callable[[str], Any]
    seen: Callable[[Any, float], float]  # (data, when fetched) -> the moment it describes
    fresh: float  # days: older than this it is no longer called the latest
    pause: float  # days between two requests
    always: bool = False  # whether the pause holds even when the user presses Update


@dataclass(frozen=True, slots=True)
class View:
    """One kind of picture from the Solar Dynamics Observatory."""

    key: str
    title: str
    name: str  # as in the file names
    scale: float  # arcseconds a pixel, at 4096 pixels
    about: str


VIEWS = (
    View("visible", "Visible", "HMIIC", 0.504, "Visible light, coloured orange: the surface with its sunspots, as in a telescope with a white-light filter."),
    View("magnetic", "Magnetic", "HMIB", 0.504, "Magnetic field: white points towards us, black away from us. Sunspots are where both are strongest."),
    View("uv171", "UV 17.1 nm", "0171", 0.6, "Extreme ultraviolet, gas at 600,000 °C: loops of the quiet corona. Colours are added."),
    View("uv193", "UV 19.3 nm", "0193", 0.6, "Extreme ultraviolet, gas at 1.2 million °C and more: bright active regions, dark coronal holes where fast solar wind comes from. Colours are added."),
    View("uv304", "UV 30.4 nm", "0304", 0.6, "Extreme ultraviolet, gas at 50,000 °C: prominences at the edge, filaments on the disc. Colours are added."),
)  # fmt: skip
PICTURE = {v.key: v for v in VIEWS}
PICTURE_FRESH, PICTURE_PAUSE = 2 * HOUR, 10 * MINUTE

SOURCES = {s.key: s for s in (
    Source("regions", "Sunspot groups", SWPC + "json/solar_regions.json", weather.read_regions, lambda d, at: min(d["valid"], at), 1.5, 30 * MINUTE),
    Source("xrays", "X-rays from the Sun", SWPC + "json/goes/primary/xrays-3-day.json", weather.read_xrays, lambda d, at: d[-1][0], 30 * MINUTE, 10 * MINUTE),
    Source("flares", "Recent flares", SWPC + "json/goes/primary/xray-flares-7-day.json", weather.read_flares, lambda d, at: at, 1 * HOUR, 10 * MINUTE),
    Source("wind", "Solar wind", SWPC + "products/summary/solar-wind-speed.json", weather.read_wind, lambda d, at: d["at"], 30 * MINUTE, 10 * MINUTE),
    Source("field", "Magnetic field of the solar wind", SWPC + "products/summary/solar-wind-mag-field.json", weather.read_field, lambda d, at: d["at"], 30 * MINUTE, 10 * MINUTE),
    Source("kp", "Magnetic storms", SWPC + "products/noaa-planetary-k-index-forecast.json", weather.read_kp, lambda d, at: at, 12 * HOUR, 1 * HOUR),
    Source("aurora", "Aurora", SWPC + "json/ovation_aurora_latest.json", weather.read_aurora, lambda d, at: d["at"], 90 * MINUTE, 15 * MINUTE),
    # CelesTrak renews it every two hours and asks not to be asked more often
    Source("station", "Orbit of the space station", "https://celestrak.org/NORAD/elements/gp.php", lambda text: _orbit(text), lambda d, at: station.Orbit(*d).epoch, 2.0, 2.1 * HOUR, True),
)}  # fmt: skip
PARAMS = {"station": {"CATNR": "25544", "FORMAT": "TLE"}}
ACTIVITY = ("xrays", "flares", "wind", "field", "kp", "aurora")


def _orbit(text: str) -> list[str]:
    o = station.read(text)
    return [o.line1, o.line2]


@dataclass(frozen=True, slots=True)
class Saved:
    key: str
    data: Any  # for a picture: the bytes of the JPEG
    seen: float  # the moment it describes, not when it was fetched
    fetched: float
    limit: float

    def age(self, now: float) -> float:
        return max(0.0, now - self.seen)

    def fresh(self, now: float) -> bool:
        return self.age(now) <= self.limit


def ago(days: float) -> str:
    """How long ago, in plain words."""
    minutes = days * 1440
    if minutes < 1.5:
        return "just now"
    if minutes < 90:
        return f"{minutes:.0f} minutes ago"
    if minutes < 36 * 60:
        return f"{minutes / 60:.0f} hours ago"
    return f"{days:.0f} days ago"


# ---- the saved copies ----------------------------------------------------------------------------------------
def folder() -> Path:
    p = paths.home() / "solar"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load(key: str) -> Saved | None:
    try:
        raw = json.loads((folder() / f"{key}.json").read_text(encoding="utf-8"))
        seen, fetched, data = float(raw["seen"]), float(raw["fetched"]), raw["data"]
        if key in PICTURE:
            data = (folder() / str(data)).read_bytes()
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return Saved(key, data, seen, fetched, PICTURE_FRESH if key in PICTURE else SOURCES[key].fresh)


def _write(path: Path, content: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def save(key: str, data: Any, seen: float, fetched: float) -> None:
    if key in PICTURE:
        name = f"{key} {round(seen * 86400)}.jpg"  # a new name each time, so picture and time can never be mixed up
        _write(folder() / name, data)
        data = name
    _write(folder() / f"{key}.json", json.dumps({"seen": seen, "fetched": fetched, "data": data}, separators=(",", ":")).encode())
    if key in PICTURE:
        for old in folder().glob(f"{key} *.jpg"):
            if old.name != data:
                old.unlink(missing_ok=True)


# ---- fetching ------------------------------------------------------------------------------------------------
def due(key: str, now: float, pressed: bool = False) -> bool:
    old = load(key)
    if old is None or old.fetched > now:
        return True
    if key in PICTURE:
        return pressed or now - old.fetched > PICTURE_PAUSE
    s = SOURCES[key]
    return now - old.fetched > s.pause or (pressed and not s.always)


def newest_picture(listing: str, view: View) -> str:
    """The last file name in a day's folder, or nothing."""
    return max(re.findall(rf'href="(\d{{8}}_\d{{6}}_1024_{view.name}\.jpg)"', listing), default="")


def picture_time(name: str) -> float:
    return weather.jd_of(f"{name[:4]}-{name[4:6]}-{name[6:8]}T{name[9:11]}:{name[11:13]}:{name[13:15]}Z")


def _picture(client: Client, view: View, now: float) -> tuple[bytes, float]:
    today = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=now - 2440587.5)
    for back in (0, 1):  # just after midnight the folder of the day is still empty
        d = today - timedelta(days=back)
        place = f"{SDO}{d:%Y/%m/%d}/"
        listing = Service("sdo", "Pictures of the Sun (NASA SDO)", (place,), absent=(404,))
        name = client.download(listing, {"P": f"*_1024_{view.name}.jpg"}, lambda body: newest_picture(body.decode("utf-8", "replace"), view))
        if name:
            file = Service("sdo", "Pictures of the Sun (NASA SDO)", (place + name,), absent=())
            return client.download(file, {}, _jpeg), picture_time(name)
    raise JbvbsError("There is no new picture of the Sun of this kind.")


def _jpeg(body: bytes) -> bytes:
    if not body.startswith(b"\xff\xd8") or b"\xff\xd9" not in body[-64:]:
        raise ValueError("not a complete picture")
    return body


def fetch(client: Client, keys: tuple[str, ...], pressed: bool = False, wanted: Callable[[], bool] = lambda: True) -> dict[str, str]:
    """Renew those that are due. Returns what went wrong; the saved copies of those stay as they were."""
    problems: dict[str, str] = {}
    for key in keys:
        now = time.time() / 86400 + 2440587.5
        if not wanted() or not due(key, now, pressed):
            continue
        try:
            if key in PICTURE:
                save(key, *_picture(client, PICTURE[key], now), now)
            else:
                s = SOURCES[key]
                data = client.download(Service(f"solar.{key}", s.name, (s.url,)), PARAMS.get(key, {}), s.read)
                save(key, data, s.seen(data, now), now)
        except (JbvbsError, OSError) as exc:
            problems[key] = str(exc)
    return problems
