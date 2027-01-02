"""What lies in a field of the sky: galaxies, quasars, nebulae, clusters and stars, from several catalogues put together.

Galaxies come from HyperLEDA and GLADE+ together, measured distances from Cosmicflows-4 and infrared sizes from 2MASS.
SIMBAD only adds to that and is asked last, because it is often out of order. Every answer is kept by ``Client``, so a
field that was looked up once works without internet. Only the rounded centre and radius of the field are sent, and
later the place of an object that is clicked. Column names and flags were checked against real answers on 27 Dec 2026.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import distance as dist
from .client import Answer, CatalogueError, Client, OfflineMiss, Service
from .distance import Distance
from .matching import separation_arcsec
from .services import SIMBAD, _cds, _num, parse_skyserver, parse_tap_json, parse_vizier_tsv

GALAXY, QUASAR, NEBULA, CLUSTER, STAR, OTHER = "galaxy", "quasar", "nebula", "cluster", "star", "other"
DARK_NEBULA = "Dark nebula"
KINDS = (GALAXY, QUASAR, NEBULA, CLUSTER, STAR, OTHER)

VIZIER = _cds("vizier", "/viz-bin/asu-tsv")
MAX_RADIUS = 8.0  # degrees
LIMIT = 6000
STAR_LIMIT = 8000
ASK_FOR_DISTANCE = "Click it with online lookups on to ask for its distance."
GIVES_NO_DISTANCE = "The catalogues that answered give no usable distance."


@dataclass(slots=True, frozen=True)
class Source:
    key: str
    name: str  # as the user reads it
    table: str
    columns: str
    limit: int = LIMIT
    sort: str = ""
    extra: tuple[tuple[str, str], ...] = ()

    @property
    def service(self) -> Service:
        return Service(f"deepsky.{self.key}", self.name, VIZIER)


PLACE = "_RAJ2000,_DEJ2000"
LEDA = Source("leda", "HyperLEDA", "VII/237/pgc", f"PGC,{PLACE},OType,MType,logD25,logR25,PA,ANames")
GLADE = Source("glade", "GLADE+", "VII/291/gladep",
               f"GLADE+,PGC,GWGC,HyperLEDA,2MASS,WISExSCOS,Type,{PLACE},Bmag,zhelio,zcmb,e_zhelio,dL,e_dL,f_dL")  # fmt: skip
FLOWS = Source("flows", "Cosmicflows-4", "J/ApJ/944/94/table2",
               f"PGC,{PLACE},Vcmb,DM,e_DM,DMsnIa,DMtf,DMfp,DMsbf,DMsnII,DMtrgb,DMceph,DMmas")  # fmt: skip
TWOMASS = Source("2mass", "2MASS", "VII/233/xsc", f"2MASX,{PLACE},r3sig,Sb/a,Spa")
NGC = Source("ngc", "NGC 2000.0", "VII/118/ngc2000", f"Name,Type,{PLACE},size,mag,n_mag,Desc")
REMNANTS = Source("snr", "Green's supernova remnants", "VII/297/snrs", f"SNR,{PLACE},MajDiam,MinDiam,Names")
REMNANT_DISTANCES = Source("snrdist", "Distances of supernova remnants", "J/ApJ/940/63/table1",
                           "SNR,l_Distl1,Distl1,Distl2,e_Distl1,E_Distl1,Method,l_Dist,Dist,e_Dist")  # fmt: skip
PLANETARIES = Source("pne", "Planetary nebulae in Gaia", "J/A+A/656/A110/tablea1", f"PNG,Name,{PLACE},Rel,pnRad,rcomb,b_rcomb,B_rcomb")
GLOBULARS = Source("globulars", "Globular clusters", "VII/202/catalog", f"ID,{PLACE},Rsun,Vt")
OPEN_CLUSTERS = Source("open", "Open clusters in Gaia", "J/A+A/673/A114/clusters", f"Name,Type,{PLACE},r50,dist16,dist50,dist84")
SHARPLESS = Source("sharpless", "Sharpless", "VII/20/catalog", f"Sh2,{PLACE},Diam")
BARNARD = Source("barnard", "Barnard's dark nebulae", "VII/220A/barnard", f"Barn,{PLACE},Diam")
DARK = Source("ldn", "Lynds' dark nebulae", "VII/7A/ldn", f"LDN,{PLACE},Area")
BRIGHT = Source("lbn", "Lynds' bright nebulae", "VII/9/catalog", f"Seq,{PLACE},Diam1,Diam2,Name")
REFLECTION = Source("vdb", "Van den Bergh's reflection nebulae", "VII/21/catalog", f"VdB,{PLACE},BRadMax,RRadMax")
BRIGHT_STARS = Source("hipparcos", "Hipparcos", "I/239/hip_main", f"HIP,HD,{PLACE},Vmag,Plx,e_Plx,SpType")
GAIA_COLUMNS = "Source,RA_ICRS,DE_ICRS,Gmag,Plx,e_Plx,pmRA,pmDE,e_pmRA,e_pmDE,PQSO,PGal"
STARS = Source("gaia", "Gaia DR3", "I/355/gaiadr3", GAIA_COLUMNS, STAR_LIMIT, "Gmag", (("Gmag", "<21"),))
FIRST = (LEDA, GLADE, FLOWS, TWOMASS, NGC)  # enough for the galaxies
SECOND = (REMNANTS, PLANETARIES, GLOBULARS, OPEN_CLUSTERS, SHARPLESS, REFLECTION, BARNARD, DARK, BRIGHT, BRIGHT_STARS, STARS)
GALAXY_SOURCES = (LEDA, GLADE)
SIMBAD_FIELD = Service("deepsky.simbad", SIMBAD.name, SIMBAD.urls)
SKYSERVER = ("https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SqlSearch",)  # VizieR's copy needs minutes for one field
SDSS = Service("deepsky.sdss", "SDSS DR16", SKYSERVER)
SDSS_COLOURS = Service("deepsky.sdsscolours", "SDSS DR16 (colours)", SKYSERVER)
SDSS_REACH = 6.0  # arcsec between the places in two catalogues
COLOURS_FROM = 0.1  # redshift: nearer ones that SDSS estimates from colours are often wrong by more than half, see docs/METHODS.md
TOO_NEAR = "It is so near that its own motion hides the effect of distance on its light."


@dataclass(slots=True)
class Thing:
    """One object. Values that no catalogue gives stay None."""

    kind: str
    name: str
    ra: float
    dec: float
    what: str = ""
    names: list[str] = field(default_factory=list)
    mag: float | None = None
    band: str = ""  # in words
    size: float | None = None  # arcminutes, the longer side
    ratio: float | None = None  # shorter over longer side
    angle: float | None = None  # degrees from north to east
    size_from: str = ""
    distance: Distance | None = None
    no_distance: str = GIVES_NO_DISTANCE
    sources: list[str] = field(default_factory=list)
    z: float | None = None
    width_ly: float | None = None  # a real size that does not come from angle and distance, such as that of a star
    pgc: str = ""
    twomass: str = ""
    gaia: str = ""
    star_like: bool = False  # it moves or has a parallax, so it is a star of our own galaxy
    x: float = math.nan  # in the picture
    y: float = math.nan
    seen: str = ""  # see imaging.visible

    @property
    def real_size(self) -> float | None:
        return self.width_ly if self.width_ly is not None else dist.real_size(self.distance, self.size)

    @property
    def hides(self) -> bool:
        """A glowing cloud whose bright knots can be taken for a galaxy. Lynds' clouds are mostly far too faint and wide for that."""
        return self.kind == NEBULA and self.what != DARK_NEBULA and self.sources != [BRIGHT.name] and (self.size or 0) > 1

    def also(self, *names: str) -> None:
        for n in names:
            if n and n != self.name and n not in self.names:
                self.names.append(n)

    def credit(self, source: str) -> None:
        if source not in self.sources:
            self.sources.append(source)


@dataclass(slots=True)
class Found:
    things: list[Thing] = field(default_factory=list)
    answered: list[str] = field(default_factory=list)
    problems: dict[str, str] = field(default_factory=dict)  # name of the catalogue -> what went wrong
    cut: list[str] = field(default_factory=list)  # catalogues that hold more than was fetched
    oldest: str = ""  # time of the oldest answer used
    stale: bool = False
    finished: bool = False

    @property
    def finished_well(self) -> bool:
        return self.finished and not self.problems

    @property
    def galaxies_known(self) -> bool:
        return any(s.name in self.answered for s in GALAXY_SOURCES)


Rows = list[dict[str, Any]]


# ---- asking ------------------------------------------------------------------------------------
def rounded_field(ra: float, dec: float, radius: float) -> tuple[float, float, float]:
    """Coarser than the picture, so that pictures of one target share their answers, and never smaller than it."""
    r = math.ceil((radius + 0.008) * 20) / 20
    return round(ra % 360, 2) % 360, round(dec, 2), min(r, MAX_RADIUS)


def _params(s: Source, ra: float, dec: float, radius: float) -> dict[str, str]:
    p = {"-source": s.table, "-c": f"{ra:.2f} {dec:+.2f}", "-c.rd": f"{radius:.2f}", "-out": s.columns, "-out.max": str(s.limit)}
    if s.sort:
        p["-sort"] = s.sort
    return p | dict(s.extra)


def star_question(ra: float, dec: float, radius: float) -> dict[str, str]:
    """What Gaia is asked about a field. The same words find the saved answer again."""
    return _params(STARS, *rounded_field(ra, dec, radius))


def sdss_questions(ra: float, dec: float, radius: float) -> tuple[str, str]:
    """For the measured redshifts, nearest galaxies first, and for those estimated from colours, brightest first."""
    low, high = max(-90.0, dec - radius), min(90.0, dec + radius)
    wide = 180.0 if max(abs(low), abs(high)) > 89 else radius / math.cos(math.radians(max(abs(low), abs(high))))
    a, b = (ra - wide) % 360, (ra + wide) % 360

    def box(t: str) -> str:
        across = "" if wide >= 180 else f"{t}.ra BETWEEN {a:.3f} AND {b:.3f} AND " if a < b else f"({t}.ra >= {a:.3f} OR {t}.ra <= {b:.3f}) AND "
        return f"{across}{t}.dec BETWEEN {low:.3f} AND {high:.3f}"

    faintest = 19.0 if radius <= 1 else 17.5
    return (
        f"SELECT TOP {LIMIT} s.ra, s.dec, s.z, s.zErr FROM SpecObj AS s WHERE {box('s')} AND s.class = 'GALAXY' AND s.zWarning = 0 ORDER BY s.z",
        f"SELECT TOP {LIMIT} p.ra, p.dec, z.z, z.zErr FROM PhotoPrimary AS p JOIN Photoz AS z ON z.objID = p.objID WHERE {box('p')} "
        f"AND p.type = 3 AND p.r < {faintest:g} AND z.photoErrorClass = 1 ORDER BY p.r",
    )


class Survey:
    """Asks the catalogues about one field, one after another, and puts the answers together."""

    def __init__(self, client: Client, ra: float, dec: float, radius: float):
        self.client = client
        self.field = rounded_field(ra, dec, radius)
        self.rows: dict[str, Rows] = {}
        self.found = Found()

    def ask(self, step: Callable[[str, int, int], None], part: Callable[[Found], None]) -> Found:
        """``part`` is told about the galaxies as soon as they are known, then about everything."""
        total = len(FIRST) + len(SECOND) + 2
        for i, s in enumerate((*FIRST, *SECOND)):
            step(s.name, i, total)
            self._one(s)
            if s is FIRST[-1] and self.found.galaxies_known:
                part(self.merged())
        if self.rows.get(REMNANTS.key):  # their distances are listed by name, not by place
            self._note(REMNANT_DISTANCES, lambda: self.client.fetch(
                REMNANT_DISTANCES.service, {"-source": REMNANT_DISTANCES.table, "-out": REMNANT_DISTANCES.columns, "-out.max": "1000"}, parse_vizier_tsv))  # fmt: skip
        step(SDSS.name, total - 2, total)
        for service, query in zip((SDSS, SDSS_COLOURS), sdss_questions(*self.field), strict=True):
            self._sdss(service, query)
        part(self.merged())
        step(SIMBAD.name, total - 1, total)
        self._simbad()
        self.found.finished = True
        return self.merged()

    def _one(self, s: Source) -> None:
        self._note(s, lambda: self.client.fetch(s.service, _params(s, *self.field), parse_vizier_tsv))

    def _note(self, s: Source, ask: Callable[[], Answer]) -> None:
        try:
            a = ask()
        except OfflineMiss:
            self.found.problems[s.name] = "not looked up yet, and online lookups are off"
            return
        except CatalogueError as exc:
            self.found.problems[s.name] = str(exc)
            return
        self._keep(s.key, s.name, a, s.limit)

    def _keep(self, key: str, name: str, a: Answer, limit: int) -> None:
        self.rows[key] = a.payload
        self.found.answered.append(name)
        self.found.oldest = min(filter(None, (self.found.oldest, a.fetched)))
        self.found.stale |= a.stale
        if len(a.payload) >= limit:
            self.found.cut.append(name)

    def _sdss(self, service: Service, query: str) -> None:
        try:
            self._keep(service.key, service.name, self.client.fetch(service, {"cmd": query, "format": "json"}, parse_skyserver), LIMIT)
        except OfflineMiss:
            self.found.problems[service.name] = "not looked up yet, and online lookups are off"
        except CatalogueError as exc:
            self.found.problems[service.name] = str(exc)

    def _simbad(self) -> None:
        ra, dec, radius = self.field
        kinds = " OR ".join(f"b.otype = '{t}'" for t in ("G..", "SNR..", "HII..", "PN..", "RNe..", "DNe..", "OpC..", "GlC.."))
        query = (
            f"SELECT TOP {LIMIT} b.main_id, b.otype, b.ra, b.dec, b.rvz_redshift, b.rvz_type, b.galdim_majaxis, b.galdim_minaxis, "
            "b.galdim_angle, f.V, f.B, d.dist, d.unit, d.method, d.minus_err, d.plus_err FROM basic AS b "
            "LEFT OUTER JOIN allfluxes AS f ON b.oid = f.oidref LEFT OUTER JOIN mesDistance AS d ON b.oid = d.oidref "
            f"WHERE CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', {ra:.2f}, {dec:.2f}, {radius:.2f})) = 1 AND ({kinds})"
        )
        params = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query}
        try:
            self._keep("simbad", SIMBAD.name, self.client.fetch(SIMBAD_FIELD, params, parse_tap_json), LIMIT)
        except OfflineMiss:
            self.found.problems[SIMBAD.name] = "not looked up yet, and online lookups are off"
        except CatalogueError as exc:
            self.found.problems[SIMBAD.name] = str(exc)

    def merged(self) -> Found:
        f = self.found
        return Found(merge(self.rows), list(f.answered), dict(f.problems), list(f.cut), f.oldest, f.stale, f.finished)


# ---- putting it together -----------------------------------------------------------------------
class Index:
    """Finds things near a place quickly: they are kept in strips of declination."""

    STRIP = 0.1  # degrees

    def __init__(self, things: Sequence[Thing] = ()):
        self._strips: dict[int, list[Thing]] = {}
        for t in things:
            self.add(t)

    def add(self, t: Thing) -> None:
        self._strips.setdefault(math.floor(t.dec / self.STRIP), []).append(t)

    def near(self, ra: float, dec: float, arcsec: float) -> list[tuple[float, Thing]]:
        reach = arcsec / 3600
        out = []
        for strip in range(math.floor((dec - reach) / self.STRIP), math.floor((dec + reach) / self.STRIP) + 1):
            for t in self._strips.get(strip, ()):
                if abs(t.dec - dec) <= reach and (s := separation_arcsec(ra, dec, t.ra, t.dec)) <= arcsec:
                    out.append((s, t))
        return sorted(out, key=lambda p: p[0])

    def nearest(self, ra: float, dec: float, arcsec: float) -> Thing | None:
        found = self.near(ra, dec, arcsec)
        return found[0][1] if found else None


def _place(r: dict[str, Any], a: str = "_RAJ2000", d: str = "_DEJ2000") -> tuple[float, float] | None:
    ra, dec = _num(r.get(a)), _num(r.get(d))
    return None if ra is None or dec is None else (ra, dec)


def _text(value: Any) -> str:
    t = " ".join(str(value or "").split())
    return "" if t == "-" else t


_CATALOGUE_NAME = re.compile(r"^(NGC|IC|UGCA|UGC|MCG|CGCG|ESO|ARP|VV|KUG|IRAS|DDO|VCC|MRK|HCG|FGC|KPG)0*(\d.*|[+-]\d.*)$", re.IGNORECASE)


def nice_name(name: str) -> str:
    """"NGC0224" becomes "NGC 224"."""
    n = _text(name).strip("()")
    m = _CATALOGUE_NAME.match(n)
    if not m:
        return re.sub(r"^(SDSS|SPS|2MFGC|2DFGRS)(J?\d)", r"\1 \2", n)
    word = {"ARP": "Arp", "MRK": "Mrk"}.get(m[1].upper(), m[1].upper())
    return f"{word} {m[2]}"


_RANK = ("M ", "NGC ", "IC ", "UGC ", "Arp ", "Mrk ", "ESO ", "UGCA ", "MCG ", "DDO ", "CGCG ", "VCC ")


def _rank(name: str) -> int:
    return next((i for i, p in enumerate(_RANK) if name.startswith(p)), {"PGC": 45, "2MASX": 50, "SDSS": 55, "WISE": 70}.get(name.split(" ")[0], 40))


def _rename(t: Thing) -> None:
    """The best known name first. Groups such as "(Arp 85)" were already left out."""
    names = sorted(dict.fromkeys([t.name, *t.names]), key=_rank)
    t.name, t.names = names[0], names[1:]


_MORPHOLOGY = (("E", "Elliptical galaxy"), ("S0", "Lens-shaped galaxy"), ("SO", "Lens-shaped galaxy"), ("I", "Irregular galaxy"), ("S", "Spiral galaxy"))


def morphology(code: str) -> str:
    c = code.strip().upper()
    return next((words for start, words in _MORPHOLOGY if c.startswith(start)), "Galaxy")


def _photometric_error(e: float | None, f: str) -> bool:
    return f == "1" or (e is not None and e >= 0.01)


_METHODS = {
    "DMsnIa": "exploding stars (type Ia supernovae)", "DMtf": "its brightness and rotation (Tully-Fisher)",
    "DMfp": "its brightness and the motion of its stars (fundamental plane)", "DMsbf": "how grainy it looks (surface brightness fluctuations)",
    "DMsnII": "exploding stars (type II supernovae)", "DMtrgb": "its brightest red giants", "DMceph": "its Cepheid stars",
    "DMmas": "gas orbiting its centre (masers)",
}  # fmt: skip


def _galaxies(rows: dict[str, Rows]) -> list[Thing]:
    out: list[Thing] = []
    index = Index()
    by_pgc: dict[str, Thing] = {}
    for r in rows.get(LEDA.key, ()):
        if (at := _place(r)) is None or not (pgc := _text(r.get("PGC"))):
            continue
        names = [nice_name(n) for n in _text(r.get("ANames")).split() if not n.startswith("(")]
        t = Thing(GALAXY, f"PGC {pgc}", *at, what=morphology(_text(r.get("MType"))), pgc=pgc)
        t.also(*names)
        log_size, log_ratio = _num(r.get("logD25")), _num(r.get("logR25"))
        if log_size is not None:
            t.size, t.size_from = 10**log_size / 10, "its outline in blue light (HyperLEDA)"
            t.ratio, t.angle = None if log_ratio is None else 10**-log_ratio, _num(r.get("PA"))
        t.credit(LEDA.name)
        out.append(t)
        index.add(t)
        by_pgc[pgc] = t
    for r in rows.get(GLADE.key, ()):
        if (at := _place(r)) is None:
            continue
        quasar = _text(r.get("Type")) == "Q"
        leda = _text(r.get("HyperLEDA"))
        pgc = _text(r.get("PGC")) or (leda if leda.isdigit() else "")
        near = None if quasar else by_pgc.get(pgc) or next(
            (t for s, t in index.near(*at, 60) if t.kind == GALAXY and s <= max(6.0, min(60.0, (t.size or 0) * 60 * 0.2))), None)  # fmt: skip
        twomass = _text(r.get("2MASS"))
        named = [nice_name(n) for n in (_text(r.get("GWGC")), "" if leda.isdigit() else leda) if n]
        plain = [f"2MASX J{twomass}"] if twomass else [f"WISE {_text(r.get('WISExSCOS'))}"] if _text(r.get("WISExSCOS")) else []
        t = near
        if t is None:
            name = [*([f"PGC {pgc}"] if pgc and not quasar else []), *named, *plain, f"GLADE+ {_text(r.get('GLADE+'))}"][0]
            t = Thing(QUASAR if quasar else GALAXY, name, *at, what="Quasar, the bright centre of a far galaxy" if quasar else "Galaxy", pgc=pgc)
            out.append(t)
            index.add(t)
            if pgc and not quasar:
                by_pgc[pgc] = t
        t.also(*named, *plain)
        t.twomass = t.twomass or twomass
        if t.mag is None and (mag := _num(r.get("Bmag"))) is not None:
            t.mag, t.band = mag, "blue light"
        flag, e = _text(r.get("f_dL")), _num(r.get("e_zhelio"))
        if flag in ("1", "3"):
            z = _num(r.get("zcmb")) or _num(r.get("zhelio"))
            guess = _photometric_error(e, flag)
            d = dist.from_redshift(z, e, guess, GLADE.name)
            t.z = t.z if t.z is not None else z
            if d is None and z is not None:
                t.no_distance = (
                    "Its redshift was only estimated from its colours, which is too uncertain at this distance." if guess
                    else TOO_NEAR
                )  # fmt: skip
            t.distance = dist.better(t.distance, d)
        t.credit(GLADE.name)
    for r in rows.get(FLOWS.key, ()):
        at, dm = _place(r), _num(r.get("DM"))
        if at is None or dm is None:
            continue
        t = by_pgc.get(_text(r.get("PGC"))) or index.nearest(*at, 10)
        if t is None or t.kind != GALAXY:
            continue
        v = _num(r.get("Vcmb"))
        t.z = v / dist.C if v is not None else t.z
        methods = [words for key, words in _METHODS.items() if _num(r.get(key)) is not None]
        how = f"{', and '.join(methods) or 'several methods'}. {FLOWS.name}"
        t.distance = dist.better(dist.from_modulus(dm, _num(r.get("e_DM")), how, t.z), t.distance)
        t.credit(FLOWS.name)
    sizes = {_text(r.get("2MASX")): r for r in rows.get(TWOMASS.key, ())}
    for t in out:
        r = sizes.get(t.twomass) if t.twomass else None
        if r is not None and t.size is None and (radius := _num(r.get("r3sig"))):
            t.size, t.ratio, t.angle = radius / 30, _num(r.get("Sb/a")), _num(r.get("Spa"))
            t.size_from = "its outline in infrared light (2MASS), which is usually smaller than in a photo"
            t.credit(TWOMASS.name)
    return out


# NGC 2000.0 type -> (kind, words)
_NGC_TYPES = {
    "Gx": (GALAXY, "Galaxy"), "OC": (CLUSTER, "Open star cluster"), "Gb": (CLUSTER, "Globular star cluster"), "Nb": (NEBULA, "Nebula"),
    "Pl": (NEBULA, "Planetary nebula"), "C+N": (NEBULA, "Star cluster with nebula"), "Kt": (NEBULA, "Bright region in another galaxy"),
}  # fmt: skip
_MESSIER = re.compile(r"(?:=\s*|\bneb )M\s?(\d{1,3})\b")  # not "in M33" or "nf M51", which are only near it


def _remnant_key(name: str) -> str:
    """"G184.6-05.8" and "G184.6-5.8" are the same."""
    m = re.match(r"G0*(\d+\.\d)([+-])0*(\d+\.\d)", _text(name))
    return f"{m[1]}{m[2]}{m[3]}" if m else _text(name)


def _remnant_distance(r: dict[str, Any]) -> Distance | None:
    said = f"Published for this supernova remnant ({_text(r.get('Method')).lower() or 'method not stated'}), collected by Ranasinghe and Leahy, 2022."
    revised, e = _num(r.get("Dist")), _num(r.get("e_Dist"))
    if revised is not None and not _text(r.get("l_Dist")) and e is not None:
        return dist.from_parsecs(revised * 1000, (revised - e) * 1000, (revised + e) * 1000, said)
    d, low, high = _num(r.get("Distl1")), _num(r.get("e_Distl1")), _num(r.get("E_Distl1"))
    if d is None or _text(r.get("l_Distl1")) or _num(r.get("Distl2")) is not None or low is None or high is None:
        return None
    return dist.from_parsecs(d * 1000, (d - low) * 1000, (d + high) * 1000, said)


def _nebulae(rows: dict[str, Rows]) -> list[Thing]:
    out: list[Thing] = []
    listed = {_remnant_key(str(r.get("SNR"))): r for r in rows.get(REMNANT_DISTANCES.key, ())}
    for r in rows.get(REMNANTS.key, ()):
        if (at := _place(r)) is None:
            continue
        a, b = _num(r.get("MajDiam")), _num(r.get("MinDiam"))
        others = [n.strip() for n in _text(r.get("Names")).split(",") if n.strip()]
        code = f"SNR {_text(r.get('SNR'))}"
        t = Thing(NEBULA, others[0] if others else code, *at, what="Supernova remnant", size=a, ratio=b / a if a and b else None,
                  size_from="Green's catalogue, from radio observations")  # fmt: skip
        t.also(*others, code)
        near = listed.get(_remnant_key(str(r.get("SNR"))))
        if near is not None:
            t.distance = _remnant_distance(near)
            if t.distance is None:
                t.no_distance = "The published distance that could be looked up is too uncertain to show."
        t.credit(REMNANTS.name)
        out.append(t)
    for r in rows.get(PLANETARIES.key, ()):
        if (at := _place(r)) is None:
            continue
        radius = _num(r.get("pnRad"))
        t = Thing(NEBULA, _text(r.get("Name")) or f"PN G{_text(r.get('PNG'))}", *at, what="Planetary nebula",
                  size=radius / 30 if radius else None, size_from="the HASH catalogue of planetary nebulae")  # fmt: skip
        if (_num(r.get("Rel")) or 0) >= 0.8:  # sure enough that the right central star was measured
            t.distance = dist.from_parsecs(_num(r.get("rcomb")), _num(r.get("b_rcomb")), _num(r.get("B_rcomb")),
                                           "From its central star and its size and brightness (Chornay and Walton, 2021, with Gaia).")  # fmt: skip
        t.credit(PLANETARIES.name)
        out.append(t)
    for r in rows.get(SHARPLESS.key, ()):
        if (at := _place(r)) is not None:
            t = Thing(NEBULA, f"Sh2-{_text(r.get('Sh2'))}", *at, what="Glowing gas cloud", size=_num(r.get("Diam")) or None, size_from="Sharpless, 1959")
            t.credit(SHARPLESS.name)
            _join(out, t)
    for r in rows.get(REFLECTION.key, ()):
        if (at := _place(r)) is not None:
            radius = max(_num(r.get("BRadMax")) or 0, _num(r.get("RRadMax")) or 0)
            t = Thing(NEBULA, f"vdB {_text(r.get('VdB'))}", *at, what="Reflection nebula", size=2 * radius or None, size_from="van den Bergh, 1966")
            t.credit(REFLECTION.name)  # its magnitude is that of the star inside, so it is left out
            _join(out, t)
    for r in rows.get(BARNARD.key, ()):
        if (at := _place(r)) is not None:
            t = Thing(NEBULA, f"Barnard {_text(r.get('Barn'))}", *at, what=DARK_NEBULA, size=_num(r.get("Diam")) or None, size_from="Barnard, 1927")
            t.credit(BARNARD.name)
            _join(out, t)
    for r in rows.get(DARK.key, ()):
        if (at := _place(r)) is not None and (number := _text(r.get("LDN"))):
            area = _num(r.get("Area"))
            t = Thing(NEBULA, f"LDN {number}", *at, what=DARK_NEBULA, size=2 * math.sqrt(area / math.pi) * 60 if area else None,
                      size_from="the area given by Lynds, 1962")  # fmt: skip
            t.credit(DARK.name)
            _join(out, t)
    for r in rows.get(BRIGHT.key, ()):
        if (at := _place(r)) is not None:
            a, b = _num(r.get("Diam1")), _num(r.get("Diam2"))
            t = Thing(NEBULA, f"LBN {_text(r.get('Seq'))}", *at, what="Bright nebula", size=a or None, ratio=b / a if a and b else None, size_from="Lynds, 1965")
            t.also(nice_name(_text(r.get("Name")).replace(" ", "")))
            t.credit(BRIGHT.name)
            _join(out, t)
    return out


def _clusters(rows: dict[str, Rows]) -> list[Thing]:
    out: list[Thing] = []
    for r in rows.get(GLOBULARS.key, ()):
        if (at := _place(r)) is None:
            continue
        kpc = _num(r.get("Rsun"))
        t = Thing(CLUSTER, nice_name(_text(r.get("ID")).replace(" ", "")), *at, what="Globular star cluster", mag=_num(r.get("Vt")), band="visual light")
        t.distance = dist.from_parsecs(kpc * 1000 if kpc else None, None, None, "From the brightness of its stars (Harris, 1997).")
        t.credit(GLOBULARS.name)
        out.append(t)
    for r in rows.get(OPEN_CLUSTERS.key, ()):
        if (at := _place(r)) is None or _text(r.get("Type")) == "m":  # moving groups are spread over the whole sky
            continue
        radius = _num(r.get("r50"))
        name = _text(r.get("Name")).replace("_", " ")
        t = Thing(CLUSTER, name, *at, what="Globular star cluster" if _text(r.get("Type")) == "g" else "Open star cluster",
                  size=radius * 120 if radius else None, size_from="the circle that holds half of its stars (Gaia)")  # fmt: skip
        t.distance = dist.from_parsecs(_num(r.get("dist50")), _num(r.get("dist16")), _num(r.get("dist84")),
                                       "From the parallaxes of its stars (Hunt and Reffert, 2023, with Gaia).", dist.PARALLAX)  # fmt: skip
        t.credit(OPEN_CLUSTERS.name)
        _join(out, t)
    return out


def _same(a: Thing, b: Thing) -> bool:
    if {_plain(n) for n in (a.name, *a.names)} & {_plain(n) for n in (b.name, *b.names)}:
        return True
    if set(a.sources) & set(b.sources):  # a catalogue lists a thing once, so these are two neighbours
        return False
    big, small = max(a.size or 1.0, b.size or 1.0), min(a.size or b.size or 1.0, b.size or a.size or 1.0)
    # Old catalogues give places to about an arcminute, and one nebula can lie on another that is far larger.
    return small > big / 3 and separation_arcsec(a.ra, a.dec, b.ra, b.dec) < max(90.0, 60 * big * 0.75)


def _plain(name: str) -> str:
    return re.sub(r"\W", "", name).casefold()


def _join(things: list[Thing], new: Thing, reach: float = 1.0) -> Thing:
    """Add a nebula or cluster, or let it complete the entry that is already there."""
    near = [t for t in things if t.kind == new.kind and (t.what == DARK_NEBULA) == (new.what == DARK_NEBULA) and separation_arcsec(t.ra, t.dec, new.ra, new.dec) < 3600 * reach and _same(t, new)]
    if not near:
        things.append(new)
        return new
    t = min(near, key=lambda t: separation_arcsec(t.ra, t.dec, new.ra, new.dec))
    t.also(new.name, *new.names)
    if t.mag is None:
        t.mag, t.band = new.mag, new.band
    if t.size is None:
        t.size, t.ratio, t.angle, t.size_from = new.size, new.ratio, new.angle, new.size_from
    if t.distance is None:
        t.distance = new.distance
    for s in new.sources:
        t.credit(s)
    return t


def _ngc(rows: Rows, galaxies: list[Thing], others: list[Thing]) -> None:
    index = Index(galaxies)
    for r in rows:
        at, code = _place(r), _text(r.get("Name"))
        if at is None or not code or _text(r.get("Type")) not in _NGC_TYPES:
            continue  # stars, plates with flaws and entries that nobody found again
        kind, words = _NGC_TYPES[_text(r.get("Type"))]
        name = f"IC {code[1:].strip()}" if code.startswith("I") else f"NGC {code}"
        messier = _MESSIER.search(_text(r.get("Desc")))
        mag, band = _num(r.get("mag")), "blue light" if _text(r.get("n_mag")) == "p" else "visual light"
        if kind == GALAXY:
            t = next((g for g in galaxies if name in (g.name, *g.names)), None)
            if t is None:
                near = [g for _, g in index.near(*at, 60) if not any(n.startswith(("NGC ", "IC ")) for n in (g.name, *g.names))]
                t = near[0] if len(near) == 1 else None
            if t is None:
                t = Thing(GALAXY, name, *at, what=words, size=_num(r.get("size")), size_from=NGC.name, mag=mag, band=band if mag else "")
                galaxies.append(t)
            t.also(name)
            if mag is not None and (t.mag is None or band.startswith("visual")):
                t.mag, t.band = mag, band
        else:
            t = Thing(kind, name, *at, what=words, size=_num(r.get("size")), size_from=NGC.name, mag=mag, band=band if mag else "")
            t.credit(NGC.name)
            t = _join(others, t)
        t.credit(NGC.name)
        if messier:
            t.also(f"M {messier[1]}")


# SIMBAD type -> (kind, words)
_SIMBAD_TYPES = {
    "SNR": (NEBULA, "Supernova remnant"), "HII": (NEBULA, "Glowing gas cloud"), "PN": (NEBULA, "Planetary nebula"),
    "RNe": (NEBULA, "Reflection nebula"), "DNe": (NEBULA, DARK_NEBULA), "OpC": (CLUSTER, "Open star cluster"),
    "GlC": (CLUSTER, "Globular star cluster"), "QSO": (QUASAR, "Quasar, the bright centre of a far galaxy"),
}  # fmt: skip
_UNITS = {"pc": 1.0, "kpc": 1e3, "mpc": 1e6}


def _simbad(rows: Rows, galaxies: list[Thing], others: list[Thing]) -> None:
    """Fill gaps. Where another catalogue already says something, that stays."""
    entries: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        entries.setdefault(str(r.get("main_id")), []).append(r)
    index = Index(galaxies)
    for name, same in entries.items():
        r = same[0]
        if (at := _place(r, "ra", "dec")) is None:
            continue
        kind, words = _SIMBAD_TYPES.get(_text(r.get("otype")), (GALAXY, "Galaxy"))
        t = Thing(kind, _simbad_name(name), *at, what=words, size=_num(r.get("galdim_majaxis")), size_from=SIMBAD.name, angle=_num(r.get("galdim_angle")))
        minor = _num(r.get("galdim_minaxis"))
        t.ratio = minor / t.size if minor and t.size else None
        for band, light in (("V", "visual light"), ("B", "blue light")):
            if t.mag is None and (mag := _num(r.get(band))) is not None:
                t.mag, t.band = mag, light
        t.credit(SIMBAD.name)
        t.distance = _simbad_distance(same, extragalactic=kind in (GALAXY, QUASAR))
        if kind not in (GALAXY, QUASAR):
            _join(others, t)
            continue
        t.z = _num(r.get("rvz_redshift"))
        if t.z is not None:
            t.distance = dist.better(t.distance, dist.from_redshift(t.z, None, False, SIMBAD.name))
        g = next((g for s, g in index.near(*at, 60) if g.kind == kind and s <= max(5.0, min(60.0, (g.size or 0) * 60 * 0.2))), None)
        if g is None:
            galaxies.append(t)
            index.add(t)
            continue
        g.also(t.name)
        if g.mag is None:
            g.mag, g.band = t.mag, t.band
        if g.size is None:
            g.size, g.ratio, g.angle, g.size_from = t.size, t.ratio, t.angle, t.size_from
        if g.distance is None or (g.distance.kind == dist.COLOURS and t.distance is not None):
            g.distance = t.distance
        g.credit(SIMBAD.name)


def _sdss(rows: dict[str, Rows], galaxies: list[Thing]) -> None:
    """A measured redshift for galaxies without one, and an estimate from colours for those without any distance. No galaxy is added."""
    index = Index([t for t in galaxies if t.kind == GALAXY])
    for service, colours in ((SDSS, False), (SDSS_COLOURS, True)):
        nearest: dict[int, tuple[float, Thing, dict[str, Any]]] = {}
        for r in rows.get(service.key, ()):
            at = _place(r, "ra", "dec")
            for gap, t in index.near(*at, SDSS_REACH)[:1] if at else ():
                if id(t) not in nearest or gap < nearest[id(t)][0]:
                    nearest[id(t)] = (gap, t, r)
        for _, t, r in nearest.values():
            z, e = _num(r.get("z")), _num(r.get("zErr"))
            if z is None or e is None or e < 0 or (t.distance is not None and (colours or t.distance.kind != dist.COLOURS)):
                continue
            if colours:
                if z < COLOURS_FROM or t.no_distance == TOO_NEAR or (t.z is not None and abs(z - t.z) > 2 * e):
                    continue  # too rough there, or another catalogue says something else
            else:
                z = dist.seen_from_rest(z, t.ra, t.dec)
            t.distance = dist.from_redshift(z, e, colours, SDSS.name)
            if t.distance is None:
                if colours:
                    continue
                t.no_distance = TOO_NEAR
            t.z = z
            t.credit(SDSS.name)


def _simbad_name(name: str) -> str:
    n = _text(name).removeprefix("NAME ")
    return re.sub(r"^M\s+(\d)", r"M \1", n)


def _simbad_distance(rows: Rows, extragalactic: bool) -> Distance | None:
    values = []
    for r in rows:
        d, unit = _num(r.get("dist")), _UNITS.get(_text(r.get("unit")).lower())
        if d and unit and d > 0:
            values.append(d * unit)
    if not values:
        return None
    values.sort()
    middle = values[len(values) // 2] if len(values) % 2 else (values[len(values) // 2 - 1] + values[len(values) // 2]) / 2
    low = high = None
    if len(values) >= 3:
        low, high = values[len(values) // 6], values[-1 - len(values) // 6]
    said = "One published value" if len(values) == 1 else f"The middle one of {len(values)} published values"
    return dist.from_parsecs(middle, low, high, f"{said}, collected by SIMBAD.", dist.MEASURED if extragalactic else dist.PUBLISHED)


def star_from_gaia(r: dict[str, Any]) -> Thing | None:
    if (at := _place(r, "RA_ICRS", "DE_ICRS")) is None:
        return None
    ident = _text(r.get("Source"))
    t = Thing(STAR, f"Gaia DR3 {ident}", *at, what="Star", mag=_num(r.get("Gmag")), band="wide band", gaia=ident)

    def sure(value: str, error: str) -> bool:
        v, e = _num(r.get(value)), _num(r.get(error))
        return v is not None and e is not None and e > 0 and abs(v) > 5 * e

    t.star_like = sure("Plx", "e_Plx") or sure("pmRA", "e_pmRA") or sure("pmDE", "e_pmDE")
    if not t.star_like and max(_num(r.get("PGal")) or 0, _num(r.get("PQSO")) or 0) > 0.5:
        t.kind, t.what = OTHER, "Point of light, probably the centre of a far galaxy"
    t.no_distance = ASK_FOR_DISTANCE
    t.credit(STARS.name)
    return t


def _stars(rows: dict[str, Rows]) -> list[Thing]:
    out = [t for r in rows.get(STARS.key, ()) if (t := star_from_gaia(r))]
    index = Index(out)
    for r in rows.get(BRIGHT_STARS.key, ()):
        if (at := _place(r)) is None:
            continue
        v = _num(r.get("Vmag"))
        t = next((s for _, s in index.near(*at, 8) if s.mag is not None and v is not None and abs(s.mag - v) < 1.5), None)
        if t is None:
            t = Thing(STAR, "", *at, what="Star")
            out.append(t)
        hd, hip = _text(r.get("HD")), f"HIP {_text(r.get('HIP'))}"
        t.names = [n for n in (t.name, *t.names) if n]
        t.name = f"HD {hd}" if hd else hip
        t.star_like = True
        t.also(hip)
        if v is not None:
            t.mag, t.band = v, "visual light"
        if kind := _text(r.get("SpType")):
            t.what = f"Star of type {kind}"
        plx, e = _num(r.get("Plx")), _num(r.get("e_Plx"))
        if plx and e and plx > 5 * e:
            t.distance = dist.from_parsecs(1000 / plx, 1000 / (plx + e), 1000 / (plx - e), "From its parallax (Hipparcos).", dist.PARALLAX)
        t.credit(BRIGHT_STARS.name)
    return out


_KUHN = "From the parallaxes of the young stars in it (Kuhn and others, 2019, with Gaia)."
_KOUNKEL = "From the radio parallaxes of young stars in it (Kounkel and others, 2017)."
_LIN = "From the radio parallax of the pulsar in it (Lin and others, 2023)."
# Well known nebulae for which the catalogues asked have no distance, or only a poor one: parsecs, low and high end, source
_KNOWN: dict[str, tuple[float, float, float, str]] = {
    "M 1": (1900, 1720, 2120, _LIN), "M 8": (1336, 1268, 1412, _KUHN), "M 16": (1740, 1620, 1870, _KUHN), "M 17": (1680, 1570, 1810, _KUHN),
    "M 20": (1264, 1196, 1340, _KUHN), "M 42": (403, 397, 410, _KUHN), "M 43": (403, 397, 410, _KUHN), "M 78": (388, 378, 398, _KOUNKEL),
    "NGC 1333": (296, 291, 301, _KUHN), "NGC 2237": (1560, 1470, 1670, _KUHN), "NGC 2238": (1560, 1470, 1670, _KUHN), "NGC 2246": (1560, 1470, 1670, _KUHN),
    "NGC 2264": (738, 717, 761, _KUHN), "NGC 6357": (1770, 1650, 1910, _KUHN), "IC 5146": (783, 758, 809, _KUHN),
}  # fmt: skip
_KNOWN |= {ngc: _KNOWN[m] for m, ngc in (("M 1", "NGC 1952"), ("M 8", "NGC 6523"), ("M 16", "NGC 6611"), ("M 17", "NGC 6618"), ("M 20", "NGC 6514"),
                                         ("M 42", "NGC 1976"), ("M 43", "NGC 1982"), ("M 78", "NGC 2068"))}  # fmt: skip


def _known_distance(t: Thing) -> Distance | None:
    d = next((_KNOWN[n] for n in (t.name, *t.names) if n in _KNOWN), None)
    return dist.from_parsecs(*d, dist.PARALLAX) if d else None


def merge(rows: dict[str, Rows]) -> list[Thing]:
    galaxies = _galaxies(rows)
    others = [*_nebulae(rows), *_clusters(rows)]
    _ngc(rows.get(NGC.key, []), galaxies, others)
    _simbad(rows.get("simbad", []), galaxies, others)
    _sdss(rows, galaxies)
    once: list[Thing] = []
    for t in others:  # a name that was added late can show that two entries are one
        _join(once, t)
    others = once
    for t in others:
        if t.distance is None and t.kind == NEBULA:
            t.distance = _known_distance(t)
    for t in (*galaxies, *others):
        plain = t.name.startswith(("Sh2-", "LBN ", "vdB "))  # numbers of long lists: a name people know goes first
        if t.kind == GALAXY or any(n.startswith(("M ", "NGC ", "IC ") if plain else "M ") for n in t.names):
            _rename(t)
    return [*others, *galaxies, *_stars(rows)]


# ---- one object that was clicked -----------------------------------------------------------------
SUN_WIDTH_LY = 2 * 695_700 / 9.4607e12
STAR_DISTANCES = Service("deepsky.stardist", "Distances of Gaia stars (Bailer-Jones)", VIZIER)
STAR_SIZES = Service("deepsky.starsize", "Gaia DR3 star details", VIZIER)
NEAR_CLICK = Service("deepsky.click", "Gaia DR3", VIZIER)


def _at(ra: float, dec: float, arcsec: float) -> dict[str, str]:
    return {"-c": f"{ra % 360:.4f} {dec:+.4f}", "-c.rs": f"{arcsec:g}"}


def details_of_star(client: Client, t: Thing) -> Thing:
    """Distance and diameter of a Gaia star. Raises CatalogueError when neither could be asked."""
    if not t.gaia:
        return t
    around = _at(t.ra, t.dec, 5)
    problem: CatalogueError | None = None
    try:
        a = client.fetch(STAR_DISTANCES, {"-source": "I/352/gedr3dis", **around, "-out": "Source,rgeo,b_rgeo,B_rgeo"}, parse_vizier_tsv)
        r = next((r for r in a.payload if _text(r.get("Source")) == t.gaia), None)
        t.no_distance = "Its parallax is too small to measure its distance well."
        if r is not None:
            d = dist.from_parsecs(_num(r.get("rgeo")), _num(r.get("b_rgeo")), _num(r.get("B_rgeo")),
                                  "From its parallax, the tiny shift seen as the Earth goes round the Sun (Gaia; Bailer-Jones, 2021).", dist.PARALLAX)  # fmt: skip
            t.distance = dist.better(t.distance, d)
    except CatalogueError as exc:
        problem = exc
        t.no_distance = "Not looked up yet." if isinstance(exc, OfflineMiss) else "The catalogue of star distances did not answer."
    try:
        a = client.fetch(STAR_SIZES, {"-source": "I/355/paramp", **around, "-out": "Source,Rad"}, parse_vizier_tsv)
        r = next((r for r in a.payload if _text(r.get("Source")) == t.gaia), None)
        if r is not None and (radius := _num(r.get("Rad"))):
            t.width_ly = radius * SUN_WIDTH_LY
            t.size_from = "Gaia's estimate from its colours and brightness"
    except CatalogueError as exc:
        problem = problem or exc
    if problem is not None and t.distance is None and t.width_ly is None:
        raise problem
    return t


def star_at(client: Client, ra: float, dec: float, arcsec: float) -> Thing | None:
    """The nearest entry of the whole Gaia catalogue around a clicked place, or None."""
    params = {"-source": STARS.table, **_at(ra, dec, max(2.0, round(arcsec, 1))), "-out": GAIA_COLUMNS, "-out.max": "50"}
    rows = client.fetch(NEAR_CLICK, params, parse_vizier_tsv).payload
    things = [t for r in rows if (t := star_from_gaia(r))]
    return min(things, key=lambda t: separation_arcsec(ra, dec, t.ra, t.dec), default=None)


def furthest_seen(things: Sequence[Thing], seen: str) -> Thing | None:
    """The furthest galaxy with a known distance that was really found in the picture."""
    known = [t for t in things if t.kind == GALAXY and t.seen == seen and t.distance is not None]
    return max(known, key=lambda t: t.distance.years, default=None)  # type: ignore[union-attr]
