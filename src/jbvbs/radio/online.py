"""Public radio data: where they come from, and the saved copies. Only what is asked for is fetched, never a whole survey.

No request says where the user is. Files are kept in ``<data>/radio``; everything handed out carries the moment it was fetched.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from ..catalogues.client import Client
from ..catalogues.services import Service
from ..core import paths
from ..core.errors import JbvbsError

HOUR = 1 / 24
KEEP_RECORDINGS = 60  # of the Sun, about 15 MB; the ones not opened for longest go first

CALLISTO = "https://soleil.i4ds.ch/solarradio/data/"
PSRCAT = "https://www.atnf.csiro.au/research/pulsar/psrcat/downloads/psrcat_pkg.tar.gz"
EPN = "https://psrweb.jb.man.ac.uk/epndb/"


@dataclass(frozen=True, slots=True)
class Saved:
    data: Any
    fetched: float  # Julian date
    problem: str = ""  # why nothing newer could be had


def now() -> float:
    return time.time() / 86400 + 2440587.5


def folder(name: str = "") -> Path:
    p = paths.home() / "radio" / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def write(path: Path, content: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def load(name: str) -> Saved | None:
    """A saved list, by its name without the ending."""
    try:
        raw = json.loads((folder() / f"{name}.json").read_text(encoding="utf-8"))
        return Saved(raw["data"], float(raw["fetched"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save(name: str, data: Any) -> Saved:
    path = folder() / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    s = Saved(data, now())
    write(path, json.dumps({"fetched": s.fetched, "data": data}, separators=(",", ":")).encode())
    return s


def keep(name: str, fresh: float, ask: Callable[[], Any], pressed: bool = False) -> Saved:
    """The saved copy while it is fresh (days), otherwise a new one, otherwise the old one with the reason."""
    old = load(name)
    if old is not None and not pressed and 0 <= now() - old.fetched <= fresh:
        return old
    try:
        data = ask()
    except JbvbsError as exc:
        if old is None:
            raise
        return Saved(old.data, old.fetched, str(exc))
    return save(name, data)


def file(client: Client, title: str, url: str, path: Path, check: Callable[[bytes], object] = lambda _b: None) -> Path:
    """One file, as it is. ``check`` raises ValueError for something that is not such a file."""
    if path.exists():
        path.touch()  # opened just now, so not the next to go
        return path

    def take(body: bytes) -> bytes:
        if not body:
            raise ValueError("the file is not there")
        check(body)
        return body

    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, client.download(Service("radio", title, (url,), absent=(404,)), {}, take))
    return path


# ---- solar bursts (e-CALLISTO) -------------------------------------------------------------------------------
NAME = re.compile(r"^(?P<station>[A-Za-z0-9_\-]+?)_(?P<day>\d{8})_(?P<time>\d{6})_(?P<focus>\w+)\.fit\.gz$")


def read_names(body: bytes) -> list[str]:
    """The recordings in the listing of a day."""
    return sorted({n for n in re.findall(r'href="([^"/?]+)"', body.decode("utf-8", "replace")) if NAME.match(n)})


def read_bursts(body: bytes) -> list[list[Any]]:
    """[day, begin, end, type, stations]; the times in hours UT, or nothing where the list has no burst."""
    out = []
    for line in body.decode("latin-1").splitlines():
        part = [x.strip() for x in line.split("\t")]
        m = re.match(r"^(\d\d):(\d\d)-(\d\d):(\d\d)$", part[1]) if len(part) >= 4 and re.fullmatch(r"\d{8}", part[0]) else None
        if m:
            a, b, c, d = map(int, m.groups())
            stations = [s.strip(" ()") for s in part[3].split(",")]
            out.append([part[0], a + b / 60, c + d / 60, part[2], [s for s in stations if s]])
    return out


def _listing(client: Client, url: str, params: dict[str, str], read: Callable[[bytes], Any]) -> Any:
    return client.download(Service("callisto", "Solar radio recordings (e-CALLISTO)", (url,), absent=(404,)), params, read)


def bursts(client: Client, year: int, month: int, pressed: bool = False) -> Saved:
    """The bursts that e-CALLISTO lists for a month. Some months have no list."""
    ended = now() - (date(year + month // 12, month % 12 + 1, 1).toordinal() + 1721424.5)
    fresh = 6 * HOUR if ended < 45 else 180.0
    url = f"{CALLISTO}BurstLists/2010-yyyy_Monstein/{year}/e-CALLISTO_{year}_{month:02d}.txt"
    return keep(f"bursts/{year}-{month:02d}", fresh, lambda: _listing(client, url, {}, read_bursts), pressed)


def recordings(client: Client, day: date, pressed: bool = False) -> Saved:
    """The names of all recordings of a day."""
    ended = now() - (day.toordinal() + 1 + 1721424.5)
    fresh = 0.25 * HOUR if ended < 3 else 180.0
    return keep(f"days/{day:%Y-%m-%d}", fresh, lambda: _listing(client, f"{CALLISTO}2002-20yy_Callisto/{day:%Y/%m/%d}/", {"F": "0"}, read_names), pressed)


def _gzip(body: bytes) -> None:
    if not body.startswith(b"\x1f\x8b"):
        raise ValueError("not a recording")


def recording(client: Client, name: str) -> Path:
    """One recording of 15 minutes, about 0.3 MB."""
    m = NAME.match(name)
    if m is None:
        raise JbvbsError("This is not the name of a recording.")
    d, box = m["day"], folder("callisto")
    path = file(client, "Solar radio recordings (e-CALLISTO)", f"{CALLISTO}2002-20yy_Callisto/{d[:4]}/{d[4:6]}/{d[6:]}/{name}", box / name, _gzip)
    for old in sorted(box.glob("*.fit.gz"), key=lambda p: p.stat().st_mtime)[:-KEEP_RECORDINGS]:
        old.unlink(missing_ok=True)
    return path


# ---- pulsars -------------------------------------------------------------------------------------------------
def catalogue(client: Client, pressed: bool = False) -> Saved:
    """The ATNF catalogue: 1.3 MB, once. Asked for again only when the user wants the newest version."""
    from . import pulsars

    service = Service("atnf", "ATNF Pulsar Catalogue", (PSRCAT,), absent=())
    return keep("pulsars", 1e9, lambda: client.download(service, {}, pulsars.read_package), pressed)


def shapes(client: Client, pressed: bool = False) -> Saved:
    """Which pulse shapes the EPN database has: pulsar -> [[file, MHz, reference], ...]."""
    from . import pulsars

    service = Service("epn", "EPN Database of Pulsar Profiles", (EPN + "list.php",), absent=())
    return keep("shapes", 1e9, lambda: client.download(service, {}, pulsars.read_index), pressed)


def shape(client: Client, name: str) -> Saved:
    from urllib.parse import quote

    from . import pulsars

    service = Service("epn", "EPN Database of Pulsar Profiles", (f"{EPN}json/{quote(name, safe='/+')}.json",), absent=())
    return keep("shapes/" + re.sub(r"[^\w+.\-]", "_", name), 1e9, lambda: client.download(service, {}, pulsars.read_shape))
