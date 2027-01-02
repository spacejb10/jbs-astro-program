"""Where a place is: from the name of a town, or from coordinates as people and map applications write them. Works without the internet."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path

_PART = re.compile(r"""([+\-−]?\d+(?:\.\d+)?)\s*(?:°|º|deg\b)?\s*(?:(\d+(?:\.\d+)?)\s*['′’])?\s*(?:(\d+(?:\.\d+)?)\s*(?:"|″|”|''))?\s*([NSEW])?""", re.I)


@dataclass(frozen=True, slots=True)
class Town:
    name: str
    country: str
    lat: float
    lon: float

    @property
    def title(self) -> str:
        return f"{self.name}, {self.country}"


@cache
def towns() -> tuple[Town, ...]:
    """The largest first, as far as the list knows it."""
    return tuple(Town(*r) for r in json.loads((Path(__file__).with_name("data") / "towns.json").read_text("utf8")))


def plain(text: str) -> str:
    """Without accents, capitals, and signs: "São Paulo" is found as "sao paulo"."""
    bare = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", bare).split())


@cache
def _names() -> tuple[tuple[str, str], ...]:
    return tuple((plain(t.title), plain(t.name)) for t in towns())


def find(text: str) -> Town | None:
    """The town meant, or None. Of several with the same name the first in the list."""
    wanted = plain(text)
    if not wanted:
        return None
    exact = next((t for t, known in zip(towns(), _names(), strict=True) if wanted in known), None)
    if exact is not None:
        return exact
    begin = [t for t, known in zip(towns(), _names(), strict=True) if known[0].startswith(wanted)]
    return begin[0] if len(begin) == 1 else None


def coordinates(text: str) -> tuple[float, float] | None:
    """(latitude, longitude) from "51.5, -0.1", "51.5N 0.1W" or "51°30'N 0°6'W"; None when it is something else."""
    text = text.strip()
    if text.count(",") == 3:  # decimal commas: 51,5, -0,1
        a, b, c, d = text.split(",")
        text = f"{a}.{b.strip()}, {c}.{d.strip()}"
    parts, at = [], 0
    for m in _PART.finditer(text):
        if re.sub(r"[\s,;]+", "", text[at : m.start()]):
            return None
        parts.append(m)
        at = m.end()
    if len(parts) != 2 or re.sub(r"[\s,;]+", "", text[at:]):
        return None
    values: dict[str, float] = {}
    for i, m in enumerate(parts):
        number, minutes, seconds, side = m.groups()
        number, side = number.replace("−", "-"), (side or "").upper()
        size = abs(float(number)) + float(minutes or 0) / 60 + float(seconds or 0) / 3600
        axis = "lat" if side in ("N", "S") else "lon" if side else ("lat", "lon")[i]
        values[axis] = -size if number.startswith("-") or side in ("S", "W") else size
    if len(values) != 2 or abs(values["lat"]) > 90 or abs(values["lon"]) > 180:
        return None
    return values["lat"], values["lon"]
