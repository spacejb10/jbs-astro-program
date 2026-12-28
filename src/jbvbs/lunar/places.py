"""What there is on the Moon: the official names of the IAU, with sizes, and the Apollo landing sites.

The IAU lists places and sizes. How deep a crater is, or how high a mountain, was measured from NASA's height map (tools/pack_moon.py)
where that can be told; for the rest it is None and the page says that it is not known.
"""

from __future__ import annotations

import gzip
import json
import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

CRATER, SATELLITE, RILLE, MOUNTAIN, RIDGE, MARE, LAKE, CHAIN, VALLEY = "crater", "satellite", "rille", "mountain", "ridge", "mare", "lake", "chain", "valley"
BAY, CAPE, CLIFF, MARSH, OCEAN, PLAIN, SMALL, LANDING, MARKING, APOLLO = "bay", "cape", "cliff", "marsh", "ocean", "plain", "small", "landing", "marking", "apollo"
WORDS = {
    CRATER: "Crater", SATELLITE: "Small crater near a named one", RILLE: "Rille, a long narrow trench", MOUNTAIN: "Mountain", RIDGE: "Wrinkle ridge",
    MARE: "Dark lava plain (sea)", LAKE: "Small lava plain (lake)", CHAIN: "Chain of craters", VALLEY: "Valley", BAY: "Bay of a lava plain", CAPE: "Cape",
    CLIFF: "Cliff", MARSH: "Lava plain (marsh)", OCEAN: "Largest lava plain (ocean)", PLAIN: "Plain", SMALL: "Tiny feature named for an Apollo mission",
    LANDING: "Landing site", MARKING: "Bright marking, flat", APOLLO: "Apollo landing site",
}  # fmt: skip
SEAS = (MARE, OCEAN, BAY, LAKE, MARSH)
# where the lunar modules stand: Wagner and others 2017, from pictures by the Lunar Reconnaissance Orbiter
LANDINGS = (("Apollo 11", 0.67416, 23.47314, "20 July 1969"), ("Apollo 12", -3.0128, -23.4219, "19 November 1969"), ("Apollo 14", -3.64589, -17.47194, "5 February 1971"),
            ("Apollo 15", 26.13239, 3.63330, "30 July 1971"), ("Apollo 16", -8.9734, 15.5011, "21 April 1972"), ("Apollo 17", 20.1911, 30.7723, "11 December 1972"))  # fmt: skip


@dataclass(frozen=True, slots=True)
class Place:
    name: str
    plain: str  # the same without marks on the letters
    kind: str
    lat: float
    lon: float  # east
    size: float  # km
    tall: int | None  # metres: depth of a crater, height of a mountain over the low ground around it
    origin: str

    @property
    def reachable(self) -> bool:
        """Whether it can ever be seen from the Earth."""
        return facing(self.lat, self.lon, 0, 0) > -0.12

    @property
    def is_range(self) -> bool:
        return self.kind == MOUNTAIN and self.name.startswith("Montes")

    @property
    def word(self) -> str:
        return "Mountain range" if self.is_range else WORDS[self.kind]


def facing(lat: float, lon: float, mid_lon: float, mid_lat: float) -> float:
    a, b = math.radians(lat), math.radians(mid_lat)
    return math.sin(a) * math.sin(b) + math.cos(a) * math.cos(b) * math.cos(math.radians(lon - mid_lon))


@lru_cache(maxsize=1)
def places() -> tuple[Place, ...]:
    """Largest first."""
    raw = json.loads(gzip.decompress((Path(__file__).with_name("data") / "names.json.gz").read_bytes()))
    apollo = [Place(n, n, APOLLO, lat, lon, 0.0, None, f"People landed here on {on}.") for n, lat, lon, on in LANDINGS]
    return tuple(Place(*r) for r in raw) + tuple(apollo)


@lru_cache(maxsize=1)
def table() -> tuple[np.ndarray, np.ndarray]:
    """(unit vectors on the Moon, sizes in km), in the order of ``places``."""
    p = places()
    lat, lon = np.radians([x.lat for x in p]), np.radians([x.lon for x in p])
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1), np.array([x.size for x in p])


def fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.replace("’", "'")) if not unicodedata.combining(c)).casefold().strip()


@lru_cache(maxsize=1)
def _folded() -> tuple[str, ...]:
    return tuple(fold(p.name) for p in places())


def search(text: str, most: int = 12) -> list[Place]:
    """Names that are, begin with, or hold the text; the main ones before the small craters beside them, large before small."""
    want = fold(text)
    if not want:
        return []
    found = []
    for i, (p, n) in enumerate(zip(places(), _folded(), strict=True)):
        if want in n:
            rank = 0 if n == want else 1 if n.startswith(want) else 2 if f" {want}" in n else 3
            found.append((rank, p.kind == SATELLITE, i, p))
    return [f[3] for f in sorted(found, key=lambda f: f[:3])[:most]]


def named(name: str) -> Place:
    want = fold(name)
    return next(p for p, n in zip(places(), _folded(), strict=True) if n == want)


def at(lat: float, lon: float, least_km: float, reach_km: float) -> Place | None:
    """What somebody means who points here: the smallest named thing around the point, or else the nearest within reach.

    ``least_km`` leaves out what is too small to be seen at this zoom.
    """
    v, size = table()
    a, b = math.radians(lat), math.radians(lon)
    away = np.arccos(np.clip(v @ np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)]), -1, 1)) * 1737.4
    p: Sequence[Place] = places()
    landed = [i for i in np.flatnonzero(away < reach_km) if p[i].kind == APOLLO]
    if landed:
        return p[min(landed, key=lambda i: away[i])]
    big = size >= least_km
    inside = np.flatnonzero(big & (away < size / 2))
    # long things are only near their middle where the circle says
    round_ones = [i for i in inside if p[i].kind in (CRATER, SATELLITE)]
    if round_ones:
        return p[min(round_ones, key=lambda i: size[i])]
    near = np.flatnonzero(big & (away < np.maximum(reach_km, 0)))
    if len(near):
        return p[near[int(away[near].argmin())]]
    return p[min(inside, key=lambda i: size[i])] if len(inside) else None
