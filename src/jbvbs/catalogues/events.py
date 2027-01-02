"""When known variable stars and transiting planets are predicted to do something, for any place on the Earth.

Public lists are fetched whole and searched on this computer: AAVSO VSX (variable stars brighter than magnitude 12
that have a period and a reference time) and the NASA Exoplanet Archive (transiting planets). A third, the General
Catalogue of Variable Stars, says for some of the stars how long an eclipse or the rise to the maximum lasts. Nobody is
told what the user looks for, or from where.

A prediction is ``reference time + whole number of cycles``. The published times are those at the centre of the Sun or
of the solar system, so each one is turned into the time at which the light reaches the Earth, up to 8.3 minutes
earlier or later. Only stars whose light repeats regularly are listed. Semi-regular, irregular and spotted stars are
left out: a period alone does not say when they will be bright.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

from ..core import paths
from ..core.store import now
from .client import Client
from .ephemeris import PS_SOURCE, TDB_MINUS_UTC_S, Solution, choose, reference, time_system
from .services import EXOPLANETS, GCVS, VSX, parse_vizier_tsv

TRANSIT, ECLIPSE, CEPHEID, RR_LYRAE, SHORT, MIRA = "transit", "eclipse", "cepheid", "rr_lyrae", "short", "mira"
KINDS = {
    TRANSIT: "Exoplanet transits", ECLIPSE: "Eclipsing binaries", CEPHEID: "Cepheids", RR_LYRAE: "RR Lyrae stars",
    SHORT: "Fast pulsators", MIRA: "Mira stars",
}  # fmt: skip
HAPPENS = {
    TRANSIT: "Middle of a transit", ECLIPSE: "Middle of an eclipse", CEPHEID: "Cepheid brightest", RR_LYRAE: "RR Lyrae brightest",
    SHORT: "Pulsation brightest", MIRA: "Mira star brightest",
}  # fmt: skip
_CODES = {
    "E": ECLIPSE, "EA": ECLIPSE, "EB": ECLIPSE, "EW": ECLIPSE, "EC": ECLIPSE, "ED": ECLIPSE, "ESD": ECLIPSE,
    "CEP": CEPHEID, "DCEP": CEPHEID, "DCEPS": CEPHEID, "CW": CEPHEID, "CWA": CEPHEID, "CWB": CEPHEID, "ACEP": CEPHEID,
    "RR": RR_LYRAE, "RRAB": RR_LYRAE, "RRC": RR_LYRAE, "HADS": SHORT, "SXPHE": SHORT, "M": MIRA,
}  # fmt: skip
NO_PAUSE = {"EB", "EW", "EC"}  # by definition their light never stops changing: one eclipse follows the other
MAX_MAG = 12.0
MIN_GAP = 5 / 1440  # days: smaller disagreements between publications are not worth a warning
MAX_LOST = 0.2  # share of a period: with a larger error the prediction says nothing
LIGHT_TIME_D = 499.004784 / 86400  # Sun to Earth
FORMAT = 1
_VSX_COLUMNS = "OID,Name,V,Type,max,n_max,f_min,min,n_min,Epoch,u_Epoch,l_Period,Period,u_Period,RAJ2000,DEJ2000"


# ---- one entry -------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Known:
    """A star or planet as published. Times in days, positions J2000 in degrees."""

    kind: str
    name: str
    ident: str  # VSX number, or the name of the host star
    type: str
    ra: float
    dec: float
    t0: float  # light at the Sun: HJD (UTC) for stars, BJD (TDB) for planets
    period: float
    t0_err: float | None = None
    period_err: float | None = None
    mag: float | None = None  # at its brightest
    band: str = ""
    change: float | None = None  # magnitudes for stars, share of the light for planets
    duration: float | None = None  # of the transit, or of the deeper eclipse, from its beginning to its end
    constellation: str = ""
    reference: str = ""
    url: str = ""
    notes: str = ""
    ratio: float | None = None  # planet radius over star radius
    impact: float | None = None  # how far from the middle of the star the planet crosses it, in star radii
    rise: float | None = None  # pulsating stars: from the faintest to the brightest moment

    @property
    def rounded_only(self) -> bool:
        """The catalogue states no errors, so only the rounding of the published numbers is known."""
        return self.kind != TRANSIT

    def error(self, cycles: float) -> float | None:
        if self.t0_err is None or self.period_err is None:
            return None
        return math.hypot(self.t0_err, cycles * self.period_err)


def star_kind(text: str) -> str:
    """Our kind for a VSX type, or "" when its events cannot be predicted or the type is not settled."""
    main = text.split("+")[0]  # the first component is the one the period belongs to
    found = set()
    for option in main.split("|"):
        kinds = {_CODES[c] for part in option.split("/") if (c := re.split(r"[-(:]", part.strip())[0]) in _CODES}
        if len(kinds) != 1:
            return ""
        found |= kinds
    return found.pop() if len(found) == 1 else ""


PUBLISHED, ROUNDED, HALF_ORBIT, CYCLE = "published", "rounded", "half orbit", "cycle"


def lasts(e: Known) -> tuple[float | None, str]:
    """(days, where that comes from). Nothing is guessed: None when no catalogue says it.

    ROUNDED: published in whole percent of the period. HALF_ORBIT: a star that is always in one of its two eclipses.
    CYCLE: a pulsating star has no beginning or end, so this is one full cycle.
    """
    if e.kind == TRANSIT:
        return e.duration, PUBLISHED if e.duration else ""
    if e.kind != ECLIPSE:
        return e.period, CYCLE
    if e.duration:
        return e.duration, ROUNDED
    codes = {re.split(r"[-(:]", part.strip())[0] for part in re.split(r"[|/]", e.type.split("+")[0])}
    codes = {c for c in codes if _CODES.get(c) == ECLIPSE}
    return (e.period / 2, HALF_ORBIT) if codes and codes <= NO_PAUSE else (None, "")


def _half_step(text: str) -> float:
    """Half a unit of the last digit given. VizieR fills up with zeros, which are no digits of the measurement."""
    digits = text.strip().rstrip("0").partition(".")[2]
    return 0.5 * 10.0 ** -len(digits)


def _num(text: Any) -> float | None:
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def read_stars(text: str) -> list[dict[str, Any]]:
    out = []
    for r in parse_vizier_tsv(text):
        kind = star_kind(r.get("Type") or "")
        ra, dec, t0, period = (_num(r.get(c)) for c in ("RAJ2000", "DEJ2000", "Epoch", "Period"))
        if not kind or r.get("V") != "0" or r.get("l_Period") or None in (ra, dec, t0, period):
            continue
        assert ra is not None and dec is not None and t0 is not None and period is not None
        if period <= 0 or t0 <= 0:
            continue
        bright, faint = _num(r.get("max")), _num(r.get("min"))
        same_band = (r.get("n_max") or "") == (r.get("n_min") or "")
        change = faint if r.get("f_min") == "Y" else faint - bright if None not in (faint, bright) and same_band else None  # type: ignore[operator]
        notes = []
        if ":" in (r.get("Type") or ""):
            notes.append("The type of this star is marked as uncertain.")
        if r.get("u_Period") or r.get("u_Epoch"):
            notes.append("The catalogue marks its period or reference time as uncertain.")
        out.append(asdict(Known(
            kind, r.get("Name") or "", r.get("OID") or "", r.get("Type") or "", ra, dec, t0, period,
            _half_step(r.get("Epoch") or ""), _half_step(r.get("Period") or ""), bright, r.get("n_max") or "",
            change if change is not None and change > 0 else None, reference="AAVSO VSX", notes=" ".join(notes),
        )))  # fmt: skip
    if not out:
        raise ValueError("no variable star could be read")
    return out


# ---- how long stars take --------------------------------------------------------------------------------
_GCVS_COLUMNS = "GCVS,_RAJ2000,_DEJ2000,VarType,Period,M-m/D,u_M-m/D,n_M-m/D"
SAME_PLACE = 10 / 3600  # degrees
SAME_PERIOD = 0.01  # a share of another period would be a wrong time


def read_lengths(text: str) -> list[dict[str, Any]]:
    """Duration of the eclipse, or of the rise to the maximum, as a share of the period."""
    out = []
    for r in parse_vizier_tsv(text):
        share = r.get("M-m/D") or ""
        ra, dec, period, percent = (_num(v) for v in (r.get("_RAJ2000"), r.get("_DEJ2000"), r.get("Period"), share.rstrip(":")))
        if ra is None or dec is None or not period or percent is None or not 0 < percent < 100:
            continue
        vague = share.endswith(":") or ":" in ((r.get("u_M-m/D") or "") + (r.get("n_M-m/D") or ""))
        out.append({"ra": ra, "dec": dec, "period": period, "share": percent / 100, "vague": vague, "eclipse": (r.get("VarType") or "").startswith("E")})
    if not out:
        raise ValueError("no duration could be read")
    return out


def add_lengths(entries: Sequence[Known], found: Sequence[dict[str, Any]]) -> None:
    """Give the stars their durations: same place, same period, same sort of star."""
    found = sorted(found, key=lambda r: r["dec"])
    ra, dec = (np.array([r[n] for r in found], float) for n in ("ra", "dec"))
    for e in entries:
        if e.kind == TRANSIT:
            continue
        a, b = np.searchsorted(dec, (e.dec - SAME_PLACE, e.dec + SAME_PLACE))
        away = np.hypot(((ra[a:b] - e.ra + 180) % 360 - 180) * math.cos(math.radians(e.dec)), dec[a:b] - e.dec)
        for j in np.argsort(away):
            r = found[a + int(j)]
            if away[j] > SAME_PLACE:
                break
            if abs(r["period"] / e.period - 1) > SAME_PERIOD or r["eclipse"] != (e.kind == ECLIPSE):
                continue
            if e.kind == ECLIPSE:
                e.duration = r["share"] * e.period
            else:
                e.rise = r["share"] * e.period
            if r["vague"]:
                what = "how long its eclipse lasts" if e.kind == ECLIPSE else "how long it takes to brighten"
                e.notes = f"{e.notes} The catalogue marks {what} as imprecise.".strip()
            break


# ---- planets ---------------------------------------------------------------------------------------------
_PLANET_COLUMNS = ("pl_name", "hostname", "ra", "dec", "sy_vmag", "pl_trandur", "pl_trandep", "pl_ratror", "pl_imppar", "ttv_flag", "pl_controv_flag")
_TIME_COLUMNS = (
    "pl_name", "pl_orbper", "pl_orbpererr1", "pl_orbpererr2", "pl_tranmid", "pl_tranmiderr1", "pl_tranmiderr2", "pl_tsystemref",
    "pl_refname",
)  # fmt: skip


def _table(columns: Sequence[str], least: int) -> Callable[[str], list[dict[str, str]]]:
    def read(text: str) -> list[dict[str, str]]:
        rows = list(csv.reader(io.StringIO(text)))
        if not rows or rows[0] != list(columns):
            raise ValueError("not the expected table")
        if len(rows) < least or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("the table is incomplete")
        return [dict(zip(rows[0], r, strict=True)) for r in rows[1:]]

    return read


def _worst(row: dict[str, str], name: str) -> float | None:
    """The larger of the two published errors; zero stands for a missing one."""
    found = [abs(v) for v in (_num(row.get(f"{name}err1")), _num(row.get(f"{name}err2"))) if v]
    return max(found) if found else None


def solutions(rows: Sequence[dict[str, str]]) -> dict[str, list[Solution]]:
    out: dict[str, list[Solution]] = {}
    for r in rows:
        t0, period = _num(r["pl_tranmid"]), _num(r["pl_orbper"])
        if t0 is None or period is None or period <= 0 or t0 < 2_400_000:
            continue
        extra, note = time_system(r["pl_tsystemref"])
        out.setdefault(r["pl_name"], []).append(Solution(
            r["pl_refname"], "", t0, _worst(r, "pl_tranmid"), period, _worst(r, "pl_orbper"), None, None, None, None, extra, note,
        ))  # fmt: skip
    return out


def disagreement(found: Sequence[Solution], best: Solution, at: float) -> float | None:
    """Days by which another useful publication differs from the chosen one, when that is more than both errors allow."""
    mine = best.predict(at)
    if mine is None or best.period is None:
        return None
    worst = 0.0
    for s in found:
        other = s.predict(at) if s is not best else None
        if other is None or other[2] is None or other[2] > 0.05 * best.period:
            continue
        gap = abs(other[1] - mine[1])
        gap = min(gap, abs(best.period - gap))
        if gap > 3 * math.hypot(other[2], mine[2] or 0.0):
            worst = max(worst, gap)
    return worst if worst > MIN_GAP else None


def join_planets(planets: Sequence[dict[str, str]], times: Sequence[dict[str, str]], at: float) -> list[Known]:
    """Every planet with the publication that predicts its transits best at the time ``at``."""
    known, out = solutions(times), []
    for p in planets:
        found = known.get(p["pl_name"], [])
        best = choose(found, at)
        ra, dec = _num(p["ra"]), _num(p["dec"])
        if best is None or best.t0 is None or best.period is None or ra is None or dec is None:
            continue
        text, url = reference(best.reference)
        hours, depth, notes = _num(p["pl_trandur"]), _num(p["pl_trandep"]), []
        if p["ttv_flag"] == "1":
            notes.append("The archive marks its transits as uneven, so they can come earlier or later than an even count says.")
        if p["pl_controv_flag"] == "1":
            notes.append("It is disputed whether this planet exists.")
        if best.system_note:
            notes.append(best.system_note)
        if gap := disagreement(found, best, at):
            notes.append(f"Another publication predicts a time that differs by {gap * 1440:,.0f} min, more than the errors allow.")
        duration = hours / 24 if hours and 0 < hours / 24 < best.period else None
        t0_err = math.hypot(best.t0_err, best.system_err) if best.t0_err is not None else None
        out.append(Known(
            TRANSIT, p["pl_name"], p["hostname"], "Transiting planet", ra, dec, best.t0, best.period, t0_err, best.period_err,
            _num(p["sy_vmag"]), "V", depth / 100 if depth and depth > 0 else None, duration, reference=text, url=url, notes=" ".join(notes),
            ratio=_num(p["pl_ratror"]), impact=_num(p["pl_imppar"]),
        ))  # fmt: skip
    return out


# ---- the stored lists ------------------------------------------------------------------------------------
class Lists:
    """All entries, with the numbers needed for predictions as arrays."""

    def __init__(self, entries: list[Known], fetched: str, lengths: bool = True):
        self.entries, self.fetched = entries, fetched
        self.lengths = lengths  # False: fetched by a version that did not ask how long the stars take
        nan = float("nan")
        self.ra, self.dec, self.t0, self.period = (np.array([getattr(e, n) for e in entries], float) for n in ("ra", "dec", "t0", "period"))
        self.t0_err, self.period_err, self.duration = (
            np.array([nan if (v := getattr(e, n)) is None else v for e in entries], float) for n in ("t0_err", "period_err", "duration")
        )
        self.tdb = np.array([e.kind == TRANSIT for e in entries], bool)

    def __len__(self) -> int:
        return len(self.entries)


def file() -> Path:
    return paths.home() / "catalogues" / "predictions.json"


def save(lists: Lists, target: Path | None = None) -> None:
    target = target or file()
    target.parent.mkdir(parents=True, exist_ok=True)
    # The rises stand beside the rows, not in them, so that version 1.3.0 can still read the file.
    names = [n for n in Known.__slots__ if n != "rise"]  # type: ignore[attr-defined]
    doc = {"format": FORMAT, "fetched": lists.fetched, "columns": names, "rows": [[getattr(e, n) for n in names] for e in lists.entries]}
    if lists.lengths:
        doc["rise"] = [e.rise for e in lists.entries]
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(target)


def load(source: Path | None = None) -> Lists | None:
    """The lists fetched last, or None when there are none that this version can read."""
    try:
        doc = json.loads((source or file()).read_text(encoding="utf-8"))
        if doc["format"] != FORMAT:
            return None
        names = doc["columns"]
        rises = doc.get("rise")
        entries = [Known(**dict(zip(names, r, strict=True))) for r in doc["rows"]]
        for e, rise in zip(entries, rises or [None] * len(entries), strict=True):
            e.rise = rise
        return Lists(entries, doc["fetched"], rises is not None)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def constellations(ra: np.ndarray, dec: np.ndarray) -> list[str]:
    import astropy.units as u
    from astropy.coordinates import SkyCoord, get_constellation

    return [str(c) for c in np.atleast_1d(get_constellation(SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")))]


def download(client: Client, at: float, step: Callable[[str], None] = lambda _text: None) -> Lists:
    """Ask both services. Raises CatalogueError when one of them gives no usable answer."""
    step("Planets, 1 of 5")
    planets = client.download(
        EXOPLANETS, {"query": f"select {','.join(_PLANET_COLUMNS)} from pscomppars where tran_flag=1", "format": "csv"},
        _table(_PLANET_COLUMNS, 3000))  # fmt: skip
    step("Transit times, 2 of 5")
    where = "tran_flag=1 and pl_tranmid is not null and pl_orbper is not null"
    times = client.download(
        EXOPLANETS, {"query": f"select {','.join(_TIME_COLUMNS)} from ps where {where}", "format": "csv"}, _table(_TIME_COLUMNS, 10000))
    entries = join_planets(planets, times, at)
    seen: set[str] = set()
    for text, limits in (("Bright variable stars, 3 of 5", "<10"), ("Fainter variable stars, 4 of 5", f"10..{MAX_MAG:g}")):
        step(text)
        params = {"-source": "B/vsx/vsx", "-out": _VSX_COLUMNS, "-out.max": "200000", "max": limits, "Period": ">0", "Epoch": ">0", "V": "=0"}
        for r in client.download(VSX, params, read_stars):
            if r["ident"] not in seen:
                seen.add(r["ident"])
                entries.append(Known(**r))
    step("How long eclipses last, 5 of 5")
    add_lengths(entries, client.download(
        GCVS, {"-source": "B/gcvs/gcvs_cat", "-out": _GCVS_COLUMNS, "-out.max": "200000", "Period": ">0"}, read_lengths))  # fmt: skip
    step("Sorting them by constellation")
    lists = Lists(entries, now())
    for e, c in zip(entries, constellations(lists.ra, lists.dec), strict=True):
        e.constellation = c
    return lists


# ---- sky geometry ----------------------------------------------------------------------------------------
# Short formulas instead of astropy: good to about 0.02 deg for the Sun and 0.4 deg for a star (precession since J2000 is
# left out), which is ample to say whether something is up, and some hundred times faster for the whole list.
def sun(jd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(ecliptic longitude, distance in au, right ascension, declination), angles in radians. Astronomical Almanac."""
    d = np.asarray(jd, float) - 2451545.0
    g = np.radians((357.529 + 0.98560028 * d) % 360)
    lon = np.radians((280.459 + 0.98564736 * d) % 360) + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    dist = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)
    tilt = np.radians(23.439 - 0.00000036 * d)
    return lon, dist, np.arctan2(np.cos(tilt) * np.sin(lon), np.cos(lon)), np.arcsin(np.sin(tilt) * np.sin(lon))


def light_time(jd: np.ndarray, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Days by which light reaches the Sun later than the Earth: time at the Sun minus time here."""
    lon, dist, _, _ = sun(jd)
    lon = lon - np.radians(0.01397 * (np.asarray(jd, float) - 2451545.0) / 365.25)  # equinox of date back to J2000
    a, d, tilt = np.radians(ra), np.radians(dec), np.radians(23.4393)
    x, y, z = np.cos(lon), np.sin(lon) * np.cos(tilt), np.sin(lon) * np.sin(tilt)  # towards the Sun
    return -LIGHT_TIME_D * dist * (np.cos(d) * np.cos(a) * x + np.cos(d) * np.sin(a) * y + np.sin(d) * z)


def altitude(jd: np.ndarray, ra_rad: np.ndarray, dec_rad: np.ndarray, lat: float, lon: float) -> np.ndarray:
    """Degrees above the horizon, without refraction."""
    turn = np.radians((280.46061837 + 360.98564736629 * (np.asarray(jd, float) - 2451545.0) + lon) % 360) - ra_rad
    here = math.radians(lat)
    return np.degrees(np.arcsin(np.clip(np.sin(here) * np.sin(dec_rad) + math.cos(here) * np.cos(dec_rad) * np.cos(turn), -1, 1)))


def sun_altitude(jd: np.ndarray, lat: float, lon: float) -> np.ndarray:
    _, _, ra, dec = sun(jd)
    return altitude(jd, ra, dec, lat, lon)


def only_a_date(kind: str, error: float | None) -> bool:
    """Whether a time of day would promise too much."""
    return kind == MIRA or (error is not None and error >= 0.5)


def in_the_sky(jd: np.ndarray, ra: np.ndarray, dec: np.ndarray, site: tuple[float, float], all_day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(height of the star, height of the Sun) in degrees at the moment. Positions in radians.

    Where only the date is known (``all_day``): how high it gets in the dark within 12 h, and -90 when it does not.
    """
    up, light = altitude(jd, ra, dec, *site), sun_altitude(jd, *site)
    if all_day.any():
        t = jd[all_day] + np.arange(-12, 12)[:, None] / 24
        dark = sun_altitude(t, *site)
        high = np.where(dark <= MAX_SUN, altitude(t, ra[all_day], dec[all_day], *site), -90.0)
        best = high.argmax(axis=0)
        up[all_day], light[all_day] = (np.take_along_axis(a, best[None], 0)[0] for a in (high, dark))
    return up, light


# ---- predictions -----------------------------------------------------------------------------------------
MIN_ALTITUDE = 20.0  # degrees: lower, the air spoils most measurements
MAX_SUN = -12.0  # degrees: the sky is dark enough for all but the faintest stars


def to_utc(at_sun: np.ndarray, ra: np.ndarray, dec: np.ndarray, tdb: np.ndarray) -> np.ndarray:
    """JD (UTC) at which the light of an event dated at the Sun reaches the Earth."""
    clock = np.where(tdb, TDB_MINUS_UTC_S / 86400, 0.0)
    first = at_sun - clock
    return first - light_time(first - light_time(first, ra, dec), ra, dec)


@dataclass(slots=True)
class Predicted:
    """The next event of every entry; NaN where there is none inside the time asked for."""

    jd: np.ndarray
    cycle: np.ndarray
    error: np.ndarray  # days, NaN when unknown
    altitude: np.ndarray  # degrees, NaN without a site
    sun: np.ndarray


def _share_lost(lists: Lists, cycle: np.ndarray) -> np.ndarray:
    return np.hypot(np.nan_to_num(lists.t0_err), cycle * np.nan_to_num(lists.period_err)) / lists.period


def predict(
    lists: Lists, start: float, days: float, site: tuple[float, float] | None = None, only_visible: bool = False,
    wanted: Callable[[], bool] = lambda: True, accept: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> Predicted:  # fmt: skip
    """The first event of every entry that is still going on at ``start`` (JD, UTC) or begins within ``days``.

    With ``only_visible`` the first one that is up in a dark sky at ``site`` (latitude, longitude east, degrees).
    ``accept`` gets the predicted moments and the numbers of their entries and says which of them will do: for the others
    the search goes on to their next event.
    """
    n = len(lists)
    out = Predicted(*(np.full(n, np.nan) for _ in range(5)))
    if not n:
        return out
    half = np.nan_to_num(lists.duration) / 2
    ra, dec = np.radians(lists.ra), np.radians(lists.dec)
    mira = np.array([e.kind == MIRA for e in lists.entries], bool)
    cycle = np.floor((start - half - 0.01 - lists.t0) / lists.period)
    left = np.arange(n)
    if only_visible and site:
        left = left[90 - np.abs(site[0] - lists.dec) >= MIN_ALTITUDE]  # never high enough from there
    while left.size and wanted():
        at_sun = lists.t0[left] + cycle[left] * lists.period[left]
        jd = to_utc(at_sun, lists.ra[left], lists.dec[left], lists.tdb[left])
        late = jd + half[left] >= start
        inside = jd - half[left] <= start + days
        good = late & inside
        if accept is not None:
            good &= accept(jd, left)
        if site:
            all_day = mira[left] | (_share_lost(lists, cycle)[left] * lists.period[left] >= 0.5)
            up, light = in_the_sky(jd, ra[left], dec[left], site, all_day)
            if only_visible:
                good &= (up >= MIN_ALTITUDE) & (light <= MAX_SUN)
            hit = left[good]
            out.altitude[hit], out.sun[hit] = up[good], light[good]
        hit = left[good]
        out.jd[hit], out.cycle[hit] = jd[good], cycle[hit]
        cycle[left] += 1
        left = left[inside & ~good]
    lost = _share_lost(lists, out.cycle)
    out.jd[lost > MAX_LOST] = np.nan
    known = np.isfinite(lists.t0_err) & np.isfinite(lists.period_err)
    out.error = np.where(known & np.isfinite(out.jd), lost * lists.period, np.nan)
    return out


def at_site(e: Known, jd: float, site: tuple[float, float], all_day: bool = False) -> tuple[float, float]:
    """``in_the_sky`` for one entry."""
    up, light = in_the_sky(np.array([jd]), np.radians([e.ra]), np.radians([e.dec]), site, np.array([all_day]))
    return float(up[0]), float(light[0])


def unpredictable(lists: Lists, at: float) -> int:
    """How many entries have too uncertain a period to say anything about ``at``."""
    return int(np.count_nonzero(_share_lost(lists, (at - lists.t0) / lists.period) > MAX_LOST))


def page_of(e: Known) -> str:
    """The catalogue's own web page about it, for the user to open."""
    if e.kind == TRANSIT:
        return f"https://exoplanetarchive.ipac.caltech.edu/overview/{quote(e.ident)}"
    return f"https://www.aavso.org/vsx/index.php?view=detail.top&oid={quote(e.ident)}"


@dataclass(slots=True)
class Later:
    cycle: int
    jd: float  # UTC
    error: float | None
    altitude: float | None = None
    sun: float | None = None


def year_of(jd: float) -> int:
    return int(2000 + (jd - 2451544.5) / 365.25)


def coming(lists: Lists, i: int, start: float, number: int, site: tuple[float, float] | None = None) -> list[Later]:
    """The next events of one entry."""
    e = lists.entries[i]
    first = math.floor((start - (e.duration or 0) / 2 - 0.01 - e.t0) / e.period)
    cycles = np.arange(first, first + number + 2)
    here = np.full(cycles.size, True)
    jd = to_utc(e.t0 + cycles * e.period, here * e.ra, here * e.dec, here & (e.kind == TRANSIT))
    out = [Later(int(c), float(t), e.error(c)) for c, t in zip(cycles, jd, strict=True) if t + (e.duration or 0) / 2 >= start][:number]
    if site and out:
        for x in out:
            x.altitude, x.sun = at_site(e, x.jd, site, only_a_date(e.kind, x.error))
    return out


def counts(entries: Sequence[Known]) -> Counter[str]:
    return Counter(e.kind for e in entries)


SOURCES = f"AAVSO International Variable Star Index (VSX), from VizieR B/vsx; General Catalogue of Variable Stars (GCVS 5.1), from VizieR B/gcvs; {PS_SOURCE}"
