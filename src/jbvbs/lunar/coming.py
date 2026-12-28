"""What the Moon does next: phases, the Lunar X, eclipses, closest and furthest full Moons, planets and stars it passes, and its edges."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..planetary import theory as th
from ..planetary import upcoming
from . import dark, eclipses, hidden, moon

PHASE, LETTERS, ECLIPSE, EXTREME, PAIR, COVER, EDGE = "phase", "letters", "eclipse", "extreme", "pair", "cover", "edge"
KINDS = {LETTERS: "Lunar X and V", ECLIPSE: "Eclipses", COVER: "Hidden by the Moon", PAIR: "Near a planet", EDGE: "Edges", EXTREME: "Closest and furthest", PHASE: "Phases"}
X_AT, X_GIVE = 358.0, 1.2  # the Sun's colongitude at which the X is complete, and how much observers differ (D. Chapman, RASC)
X_PLACE, V_PLACE = (-25.1, 0.9), (7.7, 1.4)
A_DAY = 360 / moon.MONTH  # degrees of colongitude
PHASES = {moon.NEW: "New Moon", moon.FIRST: "First quarter", moon.FULL: "Full Moon", moon.LAST: "Last quarter"}
EDGES = {
    "east": ("East edge", "the side of Mare Crisium. Look for Mare Smythii and Mare Marginis"),
    "west": ("West edge", "the side of Grimaldi. Look for the mountains around Mare Orientale"),
    "north": ("North edge", "beyond Mare Frigoris. Look past Meton and Goldschmidt towards the pole"),
    "south": ("South edge", "beyond Clavius. Look past Moretus towards the high mountains at the pole"),
}
LEAN = 4.5  # degrees: from here on an edge is worth a look


@dataclass(slots=True)
class Event:
    kind: str
    jd: float
    what: str
    about: str
    begin: float | None = None  # where it lasts for a while
    end: float | None = None
    best: tuple[float, float] | None = None  # (when to look, height of the Moon) at the site; None: not to be seen, or no site
    note: str = ""  # what is uncertain about it
    where: tuple[float, float] | None = None  # on the Moon: what to look at
    show: float | None = None  # moment for the drawing
    parts: tuple[tuple[str, float, float], ...] = ()  # (stage, begin, end)


def name_of(name: str) -> str:
    return name.capitalize() if name in th.PLANETS else name


def _phases(start: float, days: float, site: moon.Site | None) -> list[Event]:
    out = []
    for q, at in moon.phases(start, days):
        best = dark.best_between(site, max(at - 0.5, start), at + 0.5) if site and q != moon.NEW else None
        about = {moon.NEW: "Darkest nights around now", moon.FIRST: "Half lit, up in the evening", moon.FULL: "Up all night. Few shadows, but bright rays",
                 moon.LAST: "Half lit, up after midnight"}[q]  # fmt: skip
        out.append(Event(PHASE, at, PHASES[q], about, best=best))
    return out


def letters(start: float, days: float, site: moon.Site | None) -> list[Event]:
    """The Lunar X near the crater Werner, and the V near Ukert, which light up at about the same time."""
    away = lambda x: (moon.stand(x).colongitude - X_AT + 180) % 360 - 180  # noqa: E731
    t = np.arange(start - 0.5, start + days + 1, 0.5)
    v = away(t)
    out = []
    for i in np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0) & (np.abs(v[:-1]) < 20)):
        at = float(moon.when(away, t[i : i + 1], t[i + 1 : i + 2])[0])
        begin, end = at - X_GIVE / A_DAY, at + X_GIVE / A_DAY
        if end < start or begin > start + days:
            continue
        best = dark.best_between(site, begin, end, -3.0) if site else None
        out.append(Event(LETTERS, at, "Lunar X and Lunar V", "Crater rims catch the first sunlight and form the two letters", begin, end, best,
                         "Observers differ by up to about two hours on when the X is complete. The V comes at about the same time.", X_PLACE, at))  # fmt: skip
    return out


def lunar_eclipses(start: float, days: float, site: moon.Site | None) -> list[Event]:
    out = []
    for e in eclipses.eclipses(start, days):
        if e.begin > start + days:
            continue
        how = {eclipses.TOTAL: "Total lunar eclipse", eclipses.PARTIAL: "Partial lunar eclipse", eclipses.PENUMBRAL: "Faint (penumbral) lunar eclipse"}[e.kind]
        about = {eclipses.TOTAL: f"The whole Moon in the dark shadow for {((e.total or (0, 0))[1] - (e.total or (0, 0))[0]) * 1440:.0f} min",
                 eclipses.PARTIAL: f"{e.depth * 100:.0f} % of its width in the dark shadow", eclipses.PENUMBRAL: "Only a slight greying, easy to miss"}[e.kind]  # fmt: skip
        best = None
        if site and (s := eclipses.sight(e, site)):
            best = (s.best, s.height)
            if s.rises:
                about += ". Already going on when the Moon rises here"
            if s.sets:
                about += ". The Moon sets here before it is over"
        out.append(Event(ECLIPSE, e.greatest, how, about, *e.shown, best, "The edge of the shadow is soft: times to about a minute.", show=best[0] if best else e.greatest,
                         parts=tuple((name, *span) for name, span in (("In the half shadow", (e.begin, e.end)), ("In the dark shadow", e.partial), ("Total", e.total)) if span)))
    return out


def _extremes(start: float, days: float, site: moon.Site | None) -> list[Event]:
    """Among the full Moons of the coming year."""
    full = [at for q, at in moon.phases(start, 366) if q == moon.FULL]
    far = moon.stand(np.array(full)).distance
    size = moon.stand(np.array(full)).size
    out = []
    for i, word, other in ((int(far.argmin()), "Closest", int(far.argmax())), (int(far.argmax()), "Furthest", int(far.argmin()))):
        if full[i] <= start + days:
            than = abs(size[i] / size[other] - 1) * 100
            about = f"{far[i]:,.0f} km away, {size[i]:.1f}′ across. {than:.0f} % {'larger' if word == 'Closest' else 'smaller'} than the {'furthest' if word == 'Closest' else 'closest'}"
            out.append(Event(EXTREME, full[i], f"{word} full Moon in 12 months", about,
                             best=dark.best_between(site, max(full[i] - 0.5, start), full[i] + 0.5) if site else None))  # fmt: skip
    return out


def _pairs(start: float, days: float, site: moon.Site | None) -> list[Event]:
    out = []
    for c in upcoming.moon_pairs(start, days, site):
        apart = c.degrees or 0
        about = f"{apart:.1f}° apart" if apart >= 1 else f"{apart * 60:.0f}′ apart"
        out.append(Event(PAIR, c.jd, f"The Moon near {name_of(c.names[1])}", about, best=upcoming.good_time(c, site) if site else None))
    return out


def _covers(start: float, days: float, site: moon.Site, wanted: Callable[[], bool]) -> list[Event]:
    out = []
    for h in hidden.hidden(start, days, site, wanted):
        ends = [k for k in (0, 1) if h.worth(k)]
        mag = "" if h.mag is None else f"Star of magnitude {h.mag:.1f}. "
        edge = ["dark" if d else "sunlit" for d in h.in_dark]
        about = f"{mag}Vanishes at the {edge[0]} edge, comes back at the {edge[1]} one"
        if len(ends) == 1:
            about += f". Only the {'start' if ends[0] == 0 else 'end'} can be seen here"
        note = "It only just touches the edge here: it may be missed altogether, or blink among the mountains." if h.close else "Times to about half a minute."
        best = None
        if ends:
            k = max(ends, key=lambda k: (h.in_dark[k], h.height[k]))
            best = ((h.begin, h.end)[k], h.height[k])
        out.append(Event(COVER, h.begin, f"The Moon hides {name_of(h.name)}", about, h.begin, h.end, best, note))
    return out


def edges(start: float, days: float, site: moon.Site | None) -> list[Event]:
    """The nights on which each edge is turned towards us most, sunlit, and at the site up in the dark."""
    if site:
        g = dark.grid(start, int(np.ceil(days)) + 1, site, 20)
        on = (g.moon > 10) & (g.sun < -6) & (g.jd >= start) & (g.jd <= start + days)
        t = g.jd[on]
        height = g.moon[on]
    else:
        t = np.arange(start, start + days, 0.25)
        height = np.zeros(len(t))
    if len(t) == 0:
        return []
    s = moon.stand(t, site)

    def sun_at(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        a, b = np.radians(lat), np.radians(s.sun_lat)
        return np.degrees(np.arcsin(np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * np.cos(np.radians(lon - s.sun_lon))))

    zero = np.zeros(len(t))
    turned = {"east": (s.lon, sun_at(zero, s.lon + 88)), "west": (-s.lon, sun_at(zero, s.lon - 88)), "north": (s.lat, sun_at(zero + 82, s.lon)), "south": (-s.lat, sun_at(zero - 82, s.lon))}
    out = []
    for key, (lean, sun) in turned.items():
        good = np.flatnonzero((lean > LEAN) & (sun > 1.5))
        if len(good) == 0:
            continue
        for run in np.split(good, np.flatnonzero(np.diff(t[good]) > 8) + 1):  # one for each month
            i = run[int((lean[run] + (0.02 * np.minimum(height[run], 40) if site else 0)).argmax())]
            title, look = EDGES[key]
            out.append(Event(EDGE, float(t[i]), f"{title} turned towards us", f"By {lean[i]:.1f}°: {look}", best=(float(t[i]), float(height[i])) if site else None, show=float(t[i])))
    return out


def coming(start: float, days: float, site: moon.Site | None, wanted: Callable[[], bool] = lambda: True) -> list[Event]:
    """In order of time. What the Moon hides depends on the place, so without one that is left out."""
    parts: list[Callable[[], list[Event]]] = [
        lambda: _phases(start, days, site), lambda: letters(start, days, site), lambda: lunar_eclipses(start, days, site), lambda: _extremes(start, days, site),
        lambda: _pairs(start, days, site), lambda: edges(start, days, site), lambda: _covers(start, days, site, wanted) if site else [],
    ]  # fmt: skip
    out: list[Event] = []
    for part in parts:
        if not wanted():
            break
        out += part()
    return sorted(out, key=lambda e: e.jd)


__all__ = ["KINDS", "Event", "coming", "edges", "letters", "lunar_eclipses"]
