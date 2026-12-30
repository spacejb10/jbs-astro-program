"""Which satellite could have made a trail: the known orbits of that night against the line on the picture.

The orbits come from SatChecker (IAU Centre for the Protection of the Dark and Quiet Sky), which keeps those of CelesTrak and
Space-Track since July 2019. It is only told a date: every orbit of that day is fetched, and the comparison is made here, so the
observing site never leaves the computer.

A satellite fits when its path lies on the trail, in the same direction, while the shutter was open and the Sun shone on it. The
moment inside the exposure is not known, so satellites that follow each other on one path cannot be told apart.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import math
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import erfa
import numpy as np

from ..core import paths
from ..planetary import tonight
from ..solar import sun
from .client import CatalogueError, Client, OfflineMiss, Service

log = logging.getLogger("jbvbs.catalogues")

ARCHIVE = Service("satchecker", "SatChecker (IAU CPS)", ("https://satchecker.cps.iau.org/tools/tles-at-epoch/",), absent=())
FIRST_JD = 2458666.5  # 1 July 2019, when the archive begins
MAX_UNPACKED = 80_000_000  # bytes; a day has 7 million
KEPT_NIGHTS = 40
ENOUGH = 1000  # satellites; with fewer the answer cannot be whole

EARTH_KM = 6378.137
STEP_S = 10.0  # between two of these a path is as good as straight: it bends by 0.1 km
FAST = 6.4  # turns a day; satellites below that are far out, and their orbits stay good for longer
MAX_AGE = 3.0  # days between the orbit and the exposure
MAX_AGE_SLOW = 10.0
AROUND = 5.0  # degrees around the trail in which passing satellites are counted, to see how crowded it is
ANGLE = 1.0  # degrees between the two directions
FLOOR = 0.02  # degrees: the plate solution, starlight aberration (20 arcsec, which satellites do not share), a slow clock
LISTED = 5
ALONG_KM = 15.0  # how early or late an old orbit may be


@dataclass(frozen=True, slots=True)
class Orbits:
    names: list[str]
    numbers: list[str]
    lines: list[tuple[str, str]]
    epoch: np.ndarray  # JD of each orbit
    turns: np.ndarray  # a day


@dataclass(frozen=True, slots=True)
class Trail:
    """One line on one exposure."""

    ends: tuple[tuple[float, float], tuple[float, float]]  # RA, Dec in degrees, J2000
    start: float  # JD, UTC, when the shutter opened
    seconds: float


@dataclass(frozen=True, slots=True)
class Pass:
    name: str
    number: str  # in the catalogue of the US Space Force
    off: float  # degrees from the middle of the trail, at right angles
    allowed: float
    angle: float  # degrees between the directions
    jd: float  # when it was at the middle of the trail
    distance: float  # km from the observer
    height: float  # km above the ground
    age: float  # days from the orbit to that moment


@dataclass(slots=True)
class Match:
    fits: list[Pass] = field(default_factory=list)  # best first
    tested: int = 0  # satellites with a usable orbit
    around: int = 0  # how many passed within AROUND, in sunlight
    dark: int = 0  # how many more did in the shadow of the Earth, where they cannot be seen
    chance: float = 0.0  # unrelated satellites expected to fit by accident


# ---- the orbits of a day --------------------------------------------------------------------------------
def epoch_of(line1: str) -> float:
    year = int(line1[18:20])
    return float(erfa.cal2jd(2000 + year if year < 57 else 1900 + year, 1, 1)[1]) + 2400000.5 + float(line1[20:32]) - 1


def read_archive(body: bytes) -> list[list[str]]:
    """[name, number, line 1, line 2] of every satellite. ValueError when it is not what the archive usually sends."""
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            info = next(i for i in z.infolist() if i.filename.endswith(".csv"))
            if info.file_size > MAX_UNPACKED:
                raise ValueError("unexpectedly large")
            text = z.read(info).decode("utf-8", "replace")
    except (zipfile.BadZipFile, StopIteration, zlib.error) as exc:
        raise ValueError("not the expected archive") from exc
    best: dict[str, list[str]] = {}
    for r in csv.DictReader(io.StringIO(text)):
        one, two = (r.get("tle_line1") or "").rstrip(), (r.get("tle_line2") or "").rstrip()
        if len(one) >= 68 and len(two) >= 63 and one.startswith("1 ") and two.startswith("2 ") and one[2:7] == two[2:7]:
            best[one[2:7]] = [(r.get("satellite_name") or "").strip() or f"Object {one[2:7]}", (r.get("satellite_id") or "").strip(), one, two]
    if len(best) < ENOUGH:
        raise ValueError("too few orbits in it")
    return list(best.values())


def orbits_from(rows: Sequence[Sequence[str]]) -> Orbits:
    names, numbers, lines, epochs, turns = [], [], [], [], []
    for name, number, one, two in rows:
        try:
            epoch, turn = epoch_of(one), float(two[52:63])
        except ValueError:
            continue
        names.append(name)
        numbers.append(number)
        lines.append((one, two))
        epochs.append(epoch)
        turns.append(turn)
    return Orbits(names, numbers, lines, np.array(epochs), np.array(turns))


def day_of(jd: float) -> float:
    """What the archive is asked for: noon or midnight (UTC), whichever is nearer. It says nothing more exact than the night."""
    return round(jd * 2) / 2


def _file(day: float) -> Path:
    folder = paths.cache_dir() / "orbits"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{day:.1f}.json.gz"


def orbits(client: Client, jd: float) -> Orbits:
    """All satellites on that day, from this computer if they were fetched before."""
    if jd < FIRST_JD:
        raise CatalogueError("The archive of satellite orbits begins in July 2019, after this exposure was taken.")
    target = _file(day_of(jd))
    try:
        return orbits_from(json.loads(gzip.decompress(target.read_bytes())))
    except (OSError, ValueError, EOFError, zlib.error):
        pass
    if not client.settings.online_enabled:
        raise OfflineMiss(f"{ARCHIVE.name}: the orbits of that night are not stored.")
    rows = client.download(ARCHIVE, {"epoch": f"{day_of(jd):.1f}", "format": "zip"}, lambda body: read_archive(body))  # type: ignore[arg-type]
    found = orbits_from(rows)
    if np.count_nonzero(np.abs(found.epoch - jd) < MAX_AGE) < ENOUGH:  # very recent nights fill up within a day
        raise CatalogueError("The archive has too few orbits of that night yet. Try again tomorrow.")
    partial = target.with_suffix(".partial")
    partial.write_bytes(gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), 6))
    partial.replace(target)
    for old in sorted(target.parent.glob("*.json.gz"), key=lambda p: p.stat().st_mtime)[:-KEPT_NIGHTS]:
        old.unlink(missing_ok=True)
    return found


# ---- directions -----------------------------------------------------------------------------------------
def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", a, b)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _spin(v: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """From axes that stand still to axes that turn with the Earth."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]], axis=-1)


def _stars(ra: float, dec: float, jd: np.ndarray) -> np.ndarray:
    """Direction of a fixed point in the sky at each moment, on axes that turn with the Earth."""
    matrix, turn = tonight.to_date(jd)
    v = np.array(erfa.s2c(math.radians(ra), math.radians(dec)))
    return _spin(np.einsum("nij,j->ni", matrix, v), turn)


def _places(pairs: Sequence[tuple[str, str]], jd: np.ndarray) -> np.ndarray:
    """[satellite, moment, xyz] in km on axes that turn with the Earth. Not a number where the orbit cannot be carried on."""
    from sgp4.api import Satrec, SatrecArray

    whole = np.floor(jd)
    error, place, _ = SatrecArray([Satrec.twoline2rv(*p) for p in pairs]).sgp4(whole, jd - whole)
    place[error != 0] = np.nan
    return _spin(place, erfa.gmst82(whole, jd - whole)[None, :])


def _nearest(a: np.ndarray, d: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(share of the way, degrees) at which a + share * d, seen from the origin, is nearest to the direction c."""
    ca, cd, aa, ad, dd = _dot(c, a), _dot(c, d), _dot(a, a), _dot(a, d), _dot(d, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = (aa * cd - ca * ad) / (ca * dd - cd * ad)
    share = np.clip(np.nan_to_num(share), 0.0, 1.0)
    v = _unit(a + share[..., None] * d)
    return share, np.degrees(np.arctan2(np.linalg.norm(np.cross(v, c), axis=-1), _dot(v, c)))


def _sunlit(place: np.ndarray, sunward: np.ndarray) -> np.ndarray:
    """Outside the shadow of the Earth, taken as a cylinder."""
    along = _dot(place, sunward)
    aside = np.linalg.norm(place - along[..., None] * sunward, axis=-1)
    return (along > 0) | (aside > EARTH_KM)


def allowed(age: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Degrees at right angles to the path. Public orbits are good to about a kilometre and get worse with every day."""
    return FLOOR + np.degrees(3 * (0.7 + 0.5 * np.abs(age)) / distance)


# ---- the comparison -------------------------------------------------------------------------------------
def compare(o: Orbits, trail: Trail, lat: float, lon: float, elevation: float = 0.0) -> Match:
    """Every satellite of ``o`` against one trail, seen from one place."""
    out = Match()
    age = trail.start - o.epoch
    usable = np.flatnonzero(np.abs(age) <= np.where(o.turns > FAST, MAX_AGE, MAX_AGE_SLOW))
    out.tested = len(usable)
    if not out.tested or trail.seconds <= 0:
        return out
    n = max(1, math.ceil(trail.seconds / STEP_S))
    jd = trail.start + np.linspace(0, trail.seconds, n + 1) / 86400
    home = np.array(erfa.gd2gc(1, math.radians(lon), math.radians(lat), elevation)) / 1000
    seen = _places([o.lines[i] for i in usable], jd) - home
    first, second = (_stars(*end, jd) for end in trail.ends)
    middle = _unit(first + second)

    # In each step the path is a straight piece, and the trail moves with the sky.
    a, d = seen[:, :-1], np.diff(seen, axis=1)
    share, off = _nearest(a, d, middle[:-1][None])
    share, off = _nearest(a, d, _unit(middle[:-1][None] + share[..., None] * np.diff(middle, axis=0)[None]))
    off[~np.isfinite(off)] = 180.0
    k = np.argmin(off, axis=1)
    rows = np.arange(len(usable))
    near = np.flatnonzero(off[rows, k] <= AROUND)
    if not len(near):
        return out

    # Once more for the few that came near, with the exact place at that moment and a second before and after.
    at = jd[k[near]] + share[near, k[near]] * (jd[1] - jd[0])
    sunward = _unit(_sun(at))
    found: list[Pass] = []
    for j, row in enumerate(near):
        i = usable[row]
        t = at[j] + np.array([-1.0, 0.0, 1.0]) / 86400
        place = _places([o.lines[i]], t)[0]
        if not np.isfinite(place).all():
            continue
        if not _sunlit(place[1], sunward[j]):
            out.dark += 1
            continue
        out.around += 1
        v = place - home
        e1, e2 = _stars(*trail.ends[0], t), _stars(*trail.ends[1], t)
        # against the stars: the sky turns by up to 30 arcsec in these two seconds, which matters for slow satellites
        still = _spin(_unit(v), -erfa.gmst82(np.floor(t), t - np.floor(t)))
        line = _spin(np.stack([e1[1], e2[1]]), np.repeat(-erfa.gmst82(math.floor(t[1]), t[1] - math.floor(t[1])), 2))
        travel, along = still[2] - still[0], line[1] - line[0]
        centre = _unit(line[0] + line[1])
        travel, along = (x - (x @ centre) * centre for x in (travel, along))
        angle = math.degrees(math.acos(min(1.0, abs(float(_unit(travel) @ _unit(along))))))
        distance = float(np.linalg.norm(v[1]))
        # the distance at right angles to the trail, at its middle
        pole = _unit(np.cross(line[0], line[1]))
        across = abs(math.degrees(math.asin(float(np.clip(pole @ still[1], -1, 1)))))
        limit = float(allowed(age[i], np.array(distance)))
        if across > limit or angle > ANGLE:
            continue
        # At the very start or end of the exposure it may not have reached the trail: allow for an orbit that runs early or late.
        rest = math.radians(float(off[row, k[row]])) * distance
        if rest > ALONG_KM * (1 + abs(float(age[i]))) + math.radians(limit) * distance:
            continue
        found.append(Pass(o.names[i], o.numbers[i], across, limit, angle, float(at[j]), distance, float(np.linalg.norm(place[1])) - EARTH_KM, float(age[i])))
    out.fits = sorted(found, key=lambda p: p.off / p.allowed + p.angle / ANGLE)
    typical = float(np.median([p.allowed for p in found])) if found else 0.0
    out.chance = out.around * min(1.0, typical / AROUND) * ANGLE / 90
    return out


def _sun(jd: np.ndarray) -> np.ndarray:
    matrix, turn = tonight.to_date(jd)
    return _spin(np.einsum("nij,nj->ni", matrix, sun.apparent("sun", jd)), turn)
