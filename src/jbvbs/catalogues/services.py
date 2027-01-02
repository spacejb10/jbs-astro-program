"""The public catalogues that can be asked, the exact questions, and how their answers are read.

Formats were taken from real answers of every service listed here (26 Dec 2026), except where a comment says
otherwise. The readers are strict, so an unexpected format is reported as an error and never as "nothing found".
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .client import Answer, Busy, CatalogueError, Client, OfflineMiss, Service
from .matching import separation_arcsec, sexagesimal_degrees

# CDS publishes official mirrors at Harvard and IDIA (South Africa), asked only when Strasbourg does not answer.
# The consent text in ui/settings_page.py names them: keep the two in step when a host is added or removed.
ALLOW_MIRRORS = True
_MIRROR_HOSTS = ("cfa.harvard.edu", "idia.ac.za")


def _cds(name: str, path: str) -> tuple[str, ...]:
    hosts = [f"{name}.cds.unistra.fr", *(f"{name}.{m}" for m in _MIRROR_HOSTS if ALLOW_MIRRORS)]
    return tuple(f"https://{h}{path}" for h in hosts)


SIMBAD = Service("simbad", "SIMBAD", _cds("simbad", "/simbad/sim-tap/sync"))
GAIA = Service("gaia_dr3", "Gaia DR3 (ESA archive)", ("https://gea.esac.esa.int/tap-server/tap/sync",))
GAIA_VIZIER = Service("gaia_dr3_vizier", "Gaia DR3 (VizieR I/355)", _cds("vizier", "/viz-bin/asu-tsv"))
VSX = Service("vsx", "AAVSO VSX (VizieR B/vsx)", _cds("vizier", "/viz-bin/asu-tsv"))
GCVS = Service("gcvs", "General Catalogue of Variable Stars (VizieR B/gcvs)", _cds("vizier", "/viz-bin/asu-tsv"))
EXOPLANETS = Service(
    "exoplanets", "NASA Exoplanet Archive", ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync",)
)
SKYBOT = Service(
    "skybot", "SkyBoT (IMCCE)", ("https://ssp.imcce.fr/webservices/skybot/api/conesearch.php",), attempts=4
)
SBDB = Service("sbdb", "NASA/JPL Small-Body Database", ("https://ssd-api.jpl.nasa.gov/sbdb.api",))

# Positions are rounded to 0.0001 deg (0.4 arcsec) before they are sent; separations are computed here from the
# unrounded position. The cones are larger than the matching radius to measure how crowded the area is.
GAIA_RADIUS = 60.0
GAIA_LIMIT = 2000  # the richest fields of the Milky Way hold somewhat fewer in this circle
VSX_RADIUS = 600.0
VSX_LIMIT = 200
SIMBAD_RADIUS = 60.0
SIMBAD_LIMIT = 1000
SKYBOT_RADIUS = 360.0  # arcsec
SKYBOT_ROUNDING = 256.0  # arcsec: half of 0.1 degrees in both directions, by Pythagoras


@dataclass(slots=True)
class Source:
    """One catalogue entry near the position."""

    name: str
    identifier: str
    ra: float
    dec: float
    separation: float  # arcsec from the position that was asked for, unrounded
    values: dict[str, Any]


@dataclass(slots=True)
class Cone:
    sources: list[Source]  # nearest first
    radius: float  # arcsec actually covered
    answer: Answer
    truncated: bool = False
    provider: str = ""  # which provider of the catalogue answered


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _rounded(ra: float) -> str:
    return f"{round(ra % 360, 4) % 360:.4f}"  # never "360.0000"


def _build(rows: list[dict[str, Any]], ra: float, dec: float, name: str, ident: str, ra_key: str, dec_key: str) -> list[Source]:
    out = []
    for r in rows:
        a, d = _num(r.get(ra_key)), _num(r.get(dec_key))
        if a is None or d is None:
            continue
        out.append(Source(str(r.get(name) or ""), str(r.get(ident) or ""), a, d, separation_arcsec(ra, dec, a, d), r))
    return sorted(out, key=lambda s: s.separation)


# ---- VizieR -----------------------------------------------------------------------------------------------
def parse_vizier_tsv(text: str) -> list[dict[str, str | None]]:
    """Rows of the single table in an asu-tsv answer: '#' comments, names, units, dashes, data."""
    lines = text.splitlines()
    if not any(x.startswith("#Table") for x in lines):
        raise ValueError("not a VizieR table")
    if any(x.startswith("#INFO\tQUERY_STATUS=ERROR") for x in lines):
        raise ValueError("VizieR reported an error")
    body = [x for x in lines if x.strip() and not x.startswith("#")]
    if not body:
        return []
    if len(body) < 3 or not body[2].startswith("-"):
        raise ValueError("unexpected VizieR layout")
    names = [n.strip() for n in body[0].split("\t")]
    rows = []
    for line in body[3:]:
        cells = [c.strip() or None for c in line.split("\t")]
        cells += [None] * (len(names) - len(cells))
        rows.append(dict(zip(names, cells, strict=False)))
    return rows


def _vizier(client: Client, service: Service, table: str, columns: str, ra: float, dec: float, radius: float, limit: int):
    params = {
        "-source": table,
        "-c": f"{_rounded(ra)} {dec:+.4f}",
        "-c.rs": f"{radius:g}",
        "-out.add": "_r",
        "-sort": "_r",
        "-out": columns,
        "-out.max": str(limit),
    }
    return client.fetch(service, params, parse_vizier_tsv)


def _covered(sources: list[Source], n_rows: int, radius: float, limit: int) -> tuple[float, bool]:
    """If the answer was cut at the row limit, only the area out to the last (farthest) row was covered."""
    if n_rows < limit or not sources:
        return radius, False
    return max(1.0, sources[-1].separation), True


def _any(*ways: Callable[[], Cone]) -> Cone:
    """The first provider of the same catalogue that answers."""
    problems: list[str] = []
    for way in ways:
        try:
            return way()
        except OfflineMiss:
            continue
        except CatalogueError as exc:
            problems.append(str(exc))
    if problems:
        raise CatalogueError(" ".join(problems))
    raise OfflineMiss("no stored answer for this position.")


def gaia(client: Client, ra: float, dec: float) -> Cone:
    """Positions are ICRS at epoch 2016.0; pmRA includes cos(dec)."""
    return _any(lambda: _gaia_esa(client, ra, dec), lambda: _gaia_vizier(client, ra, dec))


# ESA's column names -> the ones VizieR uses, which the rest of the application reads
_GAIA_COLUMNS = {
    "source_id": "Source", "ra": "RA_ICRS", "dec": "DE_ICRS", "pmra": "pmRA", "pmdec": "pmDE", "phot_g_mean_mag": "Gmag",
    "bp_rp": "BP-RP", "ruwe": "RUWE", "phot_variable_flag": "VarFlag",
}  # fmt: skip


def parse_gaia_esa(text: str) -> list[dict[str, Any]]:
    rows = parse_tap_json(text)
    out = [{new: r[old] for old, new in _GAIA_COLUMNS.items()} for r in rows]
    for r in out:
        r["Source"] = str(r["Source"])  # 19 digits: kept as text so that no reader can round it
    return out


def _gaia_esa(client: Client, ra: float, dec: float) -> Cone:
    query = (
        f"SELECT TOP {GAIA_LIMIT} {','.join(_GAIA_COLUMNS)} FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),"
        f"CIRCLE('ICRS',{_rounded(ra)},{dec:.4f},{GAIA_RADIUS / 3600:.5f}))"
    )
    a = client.fetch(GAIA, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query}, parse_gaia_esa)
    s = _build(a.payload, ra, dec, "Source", "Source", "RA_ICRS", "DE_ICRS")
    # No order was asked for, so a cut answer says nothing about the area covered.
    return Cone(s, GAIA_RADIUS, a, len(a.payload) >= GAIA_LIMIT, GAIA.name)


def _gaia_vizier(client: Client, ra: float, dec: float) -> Cone:
    columns = "Source,RA_ICRS,DE_ICRS,pmRA,pmDE,Gmag,BP-RP,RUWE,VarFlag"
    a = _vizier(client, GAIA_VIZIER, "I/355/gaiadr3", columns, ra, dec, GAIA_RADIUS, GAIA_LIMIT)
    s = _build(a.payload, ra, dec, "Source", "Source", "RA_ICRS", "DE_ICRS")
    return Cone(s, *_with(_covered(s, len(a.payload), GAIA_RADIUS, GAIA_LIMIT), a), GAIA_VIZIER.name)


def vsx(client: Client, ra: float, dec: float) -> Cone:
    """Positions are J2000 without proper motion. Epoch is HJD, Period in days."""
    columns = "OID,Name,V,RAJ2000,DEJ2000,Type,max,n_max,f_min,min,n_min,Epoch,Period,u_Period"
    a = _vizier(client, VSX, "B/vsx/vsx", columns, ra, dec, VSX_RADIUS, VSX_LIMIT)
    s = _build(a.payload, ra, dec, "Name", "OID", "RAJ2000", "DEJ2000")
    return Cone(s, *_with(_covered(s, len(a.payload), VSX_RADIUS, VSX_LIMIT), a))


def _with(covered: tuple[float, bool], a: Answer) -> tuple[float, Answer, bool]:
    return covered[0], a, covered[1]


# ---- SIMBAD -----------------------------------------------------------------------------------------------
def parse_tap_json(text: str) -> list[dict[str, Any]]:
    """The JSON of a TAPLIB service: {"metadata": [{"name": ...}], "data": [[...], ...]}."""
    if text.lstrip().startswith("<"):  # problems are reported as XML or a web page, even with HTTP status 200
        if "too busy" in text.lower():
            raise Busy("the service is too busy at the moment")
        raise ValueError("a page came back instead of data")
    doc = json.loads(text)
    names = [str(m["name"]) for m in doc["metadata"]]
    return [dict(zip(names, row, strict=True)) for row in doc["data"]]


def parse_skyserver(text: str) -> list[dict[str, Any]]:
    """The JSON of the SDSS SkyServer: a list of tables, the first of which is the answer."""
    if text.lstrip().startswith("<"):
        raise ValueError("a page came back instead of data")
    doc = json.loads(text)
    if not isinstance(doc, list) or not doc or not isinstance(doc[0].get("Rows"), list):
        raise ValueError("no table in the answer")
    return doc[0]["Rows"]


def simbad(client: Client, ra: float, dec: float) -> Cone:
    """Positions are ICRS at epoch J2000."""
    where = f"CIRCLE('ICRS', {_rounded(ra)}, {dec:.4f}, {SIMBAD_RADIUS / 3600:.5f})"
    query = (
        f"SELECT TOP {SIMBAD_LIMIT} b.main_id, b.otype_txt, b.ra, b.dec, b.pmra, b.pmdec, b.sp_type, i.ids, t.otypes "
        "FROM basic AS b LEFT OUTER JOIN ids AS i ON b.oid=i.oidref LEFT OUTER JOIN alltypes AS t ON b.oid=t.oidref "
        f"WHERE CONTAINS(POINT('ICRS', b.ra, b.dec), {where}) = 1"
    )
    a = client.fetch(SIMBAD, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query}, parse_tap_json)
    s = _build(a.payload, ra, dec, "main_id", "main_id", "ra", "dec")
    # No order was asked for, so a cut answer says nothing about the area covered; the count is then a lower limit.
    return Cone(s, SIMBAD_RADIUS, a, len(a.payload) >= SIMBAD_LIMIT)


# ---- NASA Exoplanet Archive ---------------------------------------------------------------------------------
# The complete lists are fetched and searched on this computer. That is one request a month instead of one per
# star, it works offline afterwards, and the archive is never told where the user looked. (Its firewall also
# refuses questions about a circle on the sky.) Only the name of a matched host star is sent, for its details.
_HOST_COLUMNS = (
    "pl_name", "hostname", "hd_name", "hip_name", "tic_id", "gaia_dr3_id", "ra", "dec", "sy_pmra", "sy_pmdec", "sy_gaiamag",
    "tran_flag", "pl_controv_flag", "discoverymethod", "disc_year", "pl_orbper", "pl_rade", "pl_radeerr1", "pl_radeerr2",
    "pl_trandur", "pl_trandep",
)  # fmt: skip
_TOI_COLUMNS = (
    "toi", "tid", "tfopwg_disp", "ra", "dec", "st_pmra", "st_pmdec", "st_tmag", "pl_orbper", "pl_orbpererr1", "pl_orbpererr2",
    "pl_tranmid", "pl_tranmiderr1", "pl_tranmiderr2", "pl_trandurh", "pl_trandurherr1", "pl_trandurherr2", "pl_trandep",
    "pl_trandeperr1", "pl_trandeperr2", "pl_rade",
)  # fmt: skip
_SOLUTION_COLUMNS = (
    "pl_name", "hostname", "default_flag", "pl_controv_flag", "tran_flag", "soltype", "pl_orbper", "pl_orbpererr1",
    "pl_orbpererr2", "pl_tranmid", "pl_tranmiderr1", "pl_tranmiderr2", "pl_tsystemref", "pl_trandur", "pl_trandurerr1",
    "pl_trandurerr2", "pl_trandep", "pl_trandeperr1", "pl_trandeperr2", "pl_rade", "pl_radeerr1", "pl_radeerr2",
    "pl_refname", "pl_pubdate",
)  # fmt: skip
MIN_LIST = 1000  # both lists are far longer; a shorter one is a broken answer, not a smaller sky


@dataclass(slots=True)
class Listing:
    """A complete catalogue held on this computer."""

    columns: list[str]
    rows: list[list[str]]
    answer: Answer

    def near(self, ra: float, dec: float, radius: float) -> list[dict[str, str]]:
        """Entries within `radius` arcsec, whatever the epoch of their positions."""
        i, j, reach = self.columns.index("ra"), self.columns.index("dec"), radius / 3600
        out = []
        for r in self.rows:
            d = _num(r[j])
            if d is None or abs(d - dec) > reach:  # cheap test first: thousands of rows
                continue
            a = _num(r[i])
            if a is not None and separation_arcsec(ra, dec, a, d) <= radius:
                out.append(dict(zip(self.columns, r, strict=True)))
        return out


def parse_listing(text: str) -> dict[str, Any]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or "ra" not in rows[0] or "dec" not in rows[0]:
        raise ValueError("not the expected table")
    if len(rows) < MIN_LIST or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("the table is incomplete")
    return {"columns": rows[0], "rows": rows[1:]}


def _listing(client: Client, table: str, columns: tuple[str, ...]) -> Listing:
    a = client.fetch(EXOPLANETS, {"query": f"select {','.join(columns)} from {table}", "format": "csv"}, parse_listing)
    return Listing(a.payload["columns"], a.payload["rows"], a)


def planet_list(client: Client) -> Listing:
    """Every confirmed planet, one row each. Positions carry proper motions; their epoch is not stated."""
    return _listing(client, "pscomppars", _HOST_COLUMNS)


def candidate_list(client: Client) -> Listing:
    """Every TESS object of interest: candidates, known planets and those shown to be false alarms."""
    return _listing(client, "toi", _TOI_COLUMNS)


def parse_solutions(text: str) -> list[dict[str, Any]]:
    doc = json.loads(text)
    if not isinstance(doc, list) or any("pl_name" not in r or "pl_tranmid" not in r for r in doc):
        raise ValueError("not a list of planet parameters")
    return doc


def planet_solutions(client: Client, host: str) -> Answer:
    """Every published parameter set of the planets of one star. Times in days, durations in hours, depths in %."""
    name = host.replace("'", "''")
    query = f"select {','.join(_SOLUTION_COLUMNS)} from ps where hostname='{name}'"
    return client.fetch(EXOPLANETS, {"query": query, "format": "json"}, parse_solutions)


# ---- SkyBoT -----------------------------------------------------------------------------------------------
def parse_skybot(text: str) -> list[dict[str, Any]]:
    """An empty body (HTTP 204) means that no known object was in the cone."""
    if not text.strip():
        return []
    doc = json.loads(text)
    if not isinstance(doc, list):  # seen now and then; the same question was answered properly a moment later
        raise Busy("the service gave no list of objects")
    rows = []
    for r in doc:
        ra, dec = sexagesimal_degrees(r["RA (hms)"], True), sexagesimal_degrees(r["DEC (dms)"], False)
        if ra is None or dec is None:
            raise ValueError("unreadable position")
        rows.append(
            {
                "name": str(r["Name"]),
                "number": r.get("Num"),
                "class": r.get("Class"),
                "ra": ra,
                "dec": dec,
                "vmag": _num(r.get("VMag (mag)")),
                "error_arcsec": _num(r.get("Err (arcsec)")),
                "rate_ra": _num(r.get("dRA (arcsec/h)")),
                "rate_dec": _num(r.get("dDEC (arcsec/h)")),
                "distance_au": _num(r.get("dg (ua)")),
                "sun_au": _num(r.get("dh (ua)")),
            }
        )
    return rows


def parse_sbdb(text: str) -> dict[str, Any]:
    """What is known of: measured diameter in km with its error, absolute magnitude H, hours of a day, days of a year, type, discovery
    and the two official labels. What the database does not know is left out."""
    doc = json.loads(text)
    if not isinstance(doc, dict):
        raise ValueError("not a description of an object")
    out: dict[str, Any] = {}
    for p in doc.get("phys_par") or []:
        if p.get("name") in ("H", "diameter", "rot_per") and (value := _num(p.get("value"))) is not None:
            out[p["name"]] = value
            if p["name"] == "diameter" and (error := _num(p.get("sigma"))) is not None:
                out["diameter_error"] = error
    for p in (doc.get("orbit") or {}).get("elements") or []:
        if p.get("name") == "per" and (value := _num(p.get("value"))) is not None and value > 0:
            out["year_d"] = value
    thing = doc.get("object") or {}
    if kind := (thing.get("orbit_class") or {}).get("name"):
        out["type"] = str(kind)
    out |= {k: thing[k] for k in ("neo", "pha") if isinstance(thing.get(k), bool)}
    found = doc.get("discovery") or {}
    out |= {f"found_{k}": str(found[k]) for k in ("date", "who", "location") if found.get(k)}
    return out


def small_body(client: Client, name: str) -> Answer:
    """What NASA knows about an asteroid or comet. Only its number or name is sent."""
    return client.fetch(SBDB, {"sstr": name, "phys-par": "1", "discovery": "1"}, parse_sbdb)


def size_from_brightness(h: float) -> tuple[float, float]:
    """Smallest and largest likely diameter in km of an asteroid of absolute magnitude H: its surface reflects 25 % to 5 % of the light."""
    return 1329 / math.sqrt(0.25) * 10 ** (-h / 5), 1329 / math.sqrt(0.05) * 10 ** (-h / 5)


def skybot(client: Client, ra: float, dec: float, jd_utc: float) -> Cone:
    """Known solar-system objects seen from the centre of the Earth (IAU code 500) at this time.

    The observing site is not sent. The parallax this ignores is added to the matching tolerance instead.
    The time is rounded to 0.0001 d (9 s). An exact position and time of something near the Earth would tell where it was seen
    from, so the position is rounded to 0.1 degrees, the circle is wider by as much, and distances are worked out here.
    """
    about_ra, about_dec = round(ra, 1) % 360, round(dec, 1)
    radius = SKYBOT_RADIUS + SKYBOT_ROUNDING
    params = {
        "-ra": f"{about_ra:.1f}",
        "-dec": f"{about_dec:.1f}",
        "-rd": f"{radius / 3600:.4f}",
        "-ep": f"{jd_utc:.4f}",
        "-loc": "500",
        "-filter": "120",  # leave out objects whose predicted place is uncertain by more than 120 arcsec
        "-objFilter": "111",  # planets, asteroids and comets
        "-refsys": "EQJ2000",
        "-output": "all",
        "-mime": "json",
        "-from": "fits-investigation-client",
    }
    a = client.fetch(SKYBOT, params, parse_skybot)
    near = [s for s in _build(a.payload, ra, dec, "name", "number", "ra", "dec") if s.separation <= SKYBOT_RADIUS]
    return Cone(near, SKYBOT_RADIUS, a)
