"""Which craters, mountains and valleys are worth pointing at, by where the edge of the night runs across the Moon.

The choice weighs how low the Sun stands there, how squarely the place faces us, its size and its depth or height. The Moon
itself is known well; what looks best is a matter of taste, and the weights are ours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import dark, moon, places
from .places import CLIFF, CRATER, MOUNTAIN, VALLEY, Place

BINOCULARS, SMALL, LARGE = "Binoculars", "Small telescope", "Large telescope"
LOW, HIGH = 1.0, 20.0  # height of the Sun between which shadows show the shape of the ground
IDEAL = {CRATER: 7.0, MOUNTAIN: 5.0, VALLEY: 7.0, CLIFF: 5.0}
WANTED = 10
# places that reward a look more than their size and depth can tell, for rays, terraces, peaks or a lonely place on a flat plain
SHOWPIECES = frozenset((
    "Copernicus", "Tycho", "Plato", "Clavius", "Ptolemaeus", "Alphonsus", "Arzachel", "Theophilus", "Cyrillus", "Catharina", "Archimedes", "Aristillus",
    "Autolycus", "Eratosthenes", "Gassendi", "Aristarchus", "Herodotus", "Posidonius", "Petavius", "Langrenus", "Cleomedes", "Atlas", "Hercules", "Aristoteles",
    "Eudoxus", "Cassini", "Kepler", "Schickard", "Grimaldi", "Maginus", "Moretus", "Albategnius", "Hipparchus", "Triesnecker", "Bullialdus", "Pitatus",
    "Fracastorius", "Janssen", "Maurolycus", "Endymion", "Messier", "Macrobius", "Proclus", "Vallis Alpes", "Vallis Rheita", "Vallis Schröteri", "Rupes Recta",
    "Rupes Altai", "Montes Apenninus", "Montes Alpes", "Montes Caucasus", "Montes Jura", "Montes Carpatus", "Mons Piton", "Mons Pico", "Mons Hadley",
    "Mons Rümker", "Montes Teneriffe",
))  # fmt: skip


@dataclass(slots=True)
class Pick:
    place: Place
    sun: float  # degrees above the ground there
    rising: bool
    facing: float  # 1 in the middle of the disc
    apparent: float  # arcseconds: how wide it looks, its long side
    score: float
    why: str
    needs: str
    needs_why: str


def needs(p: Place, apparent: float) -> tuple[str, str]:
    """What shows its shape. A crater needs to look some 45 arcseconds wide for steady binoculars that enlarge ten times."""
    if p.kind == CRATER:
        if apparent >= 45:
            return BINOCULARS, "Wide enough to show as a ring in binoculars that enlarge 10 times, held steady. A telescope shows far more."
        return (SMALL, "Shows well in a telescope of 60 to 100 mm.") if apparent >= 9 else (LARGE, "Small: a telescope of 150 mm or more and steady air.")
    if p.kind == MOUNTAIN and p.is_range:
        return (BINOCULARS, "A long range, seen in steady binoculars as a jagged edge.") if apparent >= 80 else (SMALL, "Shows well in a telescope of 60 to 100 mm.")
    if p.kind == MOUNTAIN:
        return SMALL, "The peak is small, but its shadow shows in a telescope of 60 to 100 mm."
    return SMALL, "Long but narrow. The official list gives its length, not its width, so this is an estimate."


def why(p: Place, sun: float, rising: bool) -> str:
    light = f"The Sun is only {sun:.0f}° up there and {'rising' if rising else 'going down'}" if sun < 12 else f"The Sun is {sun:.0f}° up there"
    if p.kind == CRATER:
        # how far the shadow of the wall reaches over the floor
        part = p.tall / 1000 / math.tan(math.radians(sun)) / p.size if p.tall else None
        if part is None:
            tail = "so long shadows bring out its walls"
        elif part > 0.85:
            tail = "so its floor lies in shadow and the rim shines"
        else:
            share = "most of the way" if part > 0.6 else "about half way" if part > 0.4 else "about a third of the way" if part > 0.27 else "a little way"
            tail = f"so the shadow of its wall reaches {share} across the floor"
    elif p.kind == MOUNTAIN and p.tall and sun >= 1.5:
        far = p.tall / 1000 / math.tan(math.radians(sun))
        tail = f"so it throws a shadow about {far:.0f} km long" if far >= 10 else "so its shadow still shows its shape"
    elif p.kind == MOUNTAIN:
        tail = "so the peaks catch the light above dark ground" if sun < 6 else "so every peak throws a shadow"
    elif p.kind == CLIFF:
        tail = "so it draws a dark line of shadow" if rising == (p.name == "Rupes Recta") else "so it stands out as a line"
    else:
        tail = "so one side is dark and the other bright"
    return f"{light}, {tail}."


def picks(jd: float, site: moon.Site | None = None, most: int = WANTED) -> list[Pick]:
    """The best first."""
    s = moon.stand(jd, site)
    lon, lat, sun_lon = float(s.lon[0]), float(s.lat[0]), float(s.sun_lon[0])
    arcsec = float(s.size[0]) * 60 / (2 * moon.KM)  # one km in the middle of the disc
    found = []
    for p in places.places():
        if p.kind not in IDEAL or p.size < (15 if p.kind != MOUNTAIN else 8) or abs(p.lon) > 95:
            continue
        near = places.facing(p.lat, p.lon, lon, lat)
        if near < 0.2:
            continue
        sun = float(s.sun_on(p.lat, p.lon)[0])
        if not LOW < sun < HIGH:
            continue
        light = math.exp(-(((sun - IDEAL[p.kind]) / (5.5 if sun > IDEAL[p.kind] else 4.0)) ** 2))
        turned = min(1.0, near / 0.65)
        big = min(1.0, (min(p.size, 130) / 100) ** 0.5)
        if p.kind == MOUNTAIN and not p.is_range:
            big = min(1.0, (p.tall or 0) / 3500) * 0.9
        relief = 0.45 + 0.55 * min(1.0, (p.tall or 0) / 3500) if p.kind == CRATER else 0.9
        score = light * turned * big * relief * (1.0 if p.name in SHOWPIECES else 0.45)
        # east of the terminator's Sun means: is the day beginning or ending there
        rising = (p.lon - sun_lon + 180) % 360 - 180 < 0
        found.append((score, p, sun, rising, near))
    found.sort(key=lambda f: -f[0])
    out: list[Pick] = []
    for score, p, sun, rising, near in found:
        if len(out) == most or score < 0.08:
            break
        if sum(q.place.kind == p.kind for q in out) >= {CRATER: 7}.get(p.kind, 2):
            continue
        long = arcsec * p.size  # along the edge of the Moon it keeps its length; only its width shrinks
        out.append(Pick(p, sun, rising, near, long, score, why(p, sun, rising), *needs(p, long * (0.5 + 0.5 * near) if p.kind == CRATER else long)))
    return out


def next_lit(p: Place, g: dark.Grid, s: moon.Stand) -> tuple[float, float] | None:
    """(moment, height of the Moon) when it is next in good light, in a dark sky and at least 10 degrees up. ``s`` belongs to the grid."""
    sun = s.sun_on(p.lat, p.lon)
    good = (sun > 2) & (sun < 14) & (s.facing(p.lat, p.lon) > 0.04) & (g.moon > 10) & (g.sun < -6)
    i = np.flatnonzero(good)
    if len(i) == 0:
        return None
    # the best moment of that first night
    same = i[i < i[0] + g.a_day // 2]
    k = same[int(g.moon[same].argmax())]
    return float(g.jd[k]), float(g.moon[k])
