"""Which known object is this? Rules only: no network, no storage.

A catalogue entry is never accepted just because it is the nearest one. Every reason for doubt is written down, and one
doubt is enough to make a match unreliable. Nothing here says whether the user's own measurement is real.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.models import Category
from .links import entry_url
from .matching import (
    MIN_RADIUS_ARCSEC,
    chance_probability,
    julian_year,
    match_radius_arcsec,
    move,
    separation_arcsec,
)

LABELS: dict[str, str] = {
    "known_variable": "KNOWN VARIABLE STAR",
    "potential_variable": "POTENTIAL VARIABLE STAR",
    "possible_match": "POSSIBLE CATALOGUE MATCH",
    "unidentified": "UNIDENTIFIED",
    "incomplete": "CATALOGUE CHECK INCOMPLETE",
    "known_transit": "KNOWN EXOPLANET TRANSIT CONSISTENT",
    "known_host": "KNOWN EXOPLANET HOST — UNCONFIRMED EVENT",
    "potential_transit": "POTENTIAL EXOPLANET TRANSIT",
}
CLASSES = tuple(LABELS)

GAIA, VSX, SIMBAD, HOSTS, TESS = "gaia_dr3", "vsx", "simbad", "exoplanets", "toi"
# The catalogues that can say "this is a known one". Without all of them "not listed" cannot be claimed. Gaia is not among
# them: it helps to tell stars apart, and its variability flag alone never makes a known variable.
NEEDED: dict[str, tuple[str, ...]] = {
    Category.VARIABLE_STAR: (VSX, SIMBAD),
    Category.TRANSIT: (HOSTS, TESS, VSX, SIMBAD),
}

# A match beyond two thirds of the search radius (two of three pixels) is possible but not reliable.
RELIABLE_SHARE = 2 / 3
MAX_CHANCE = 0.01  # accepted chance that an unrelated entry lies this close
# Catalogues use different colour filters. For ordinary stars these differ by up to about 2 mag, for the reddest by a
# little more; beyond 3 mag (a factor of 16 in light) it is hardly the same star.
GROSS_MAG = 3.0
SAME_PLACE_ARCSEC = 1.5  # an entry and a Gaia star this close at the same date are taken as one star
CLEARLY_BETTER_ARCSEC = 0.5  # older catalogue positions are often no better than this
GAIA_BRIGHT_LIMIT = 4.0  # Gaia misses some of the very brightest stars

SEEN_BEFORE = "A missing catalogue entry does not prove that the star was never studied."
NOT_PROOF = "A catalogue match does not prove that the variation measured here is real."

# ---- types in plain words
VARIABLE_TYPES = {
    "V*": "variable star", "Ir*": "irregular variable", "Er*": "eruptive variable", "Ro*": "rotating variable",
    "Pu*": "pulsating variable", "LP*": "long-period variable", "Mi*": "Mira variable", "RR*": "RR Lyrae variable",
    "Ce*": "Cepheid variable", "cC*": "classical Cepheid", "WV*": "type II Cepheid", "bC*": "beta Cephei variable",
    "dS*": "delta Scuti variable", "SX*": "SX Phoenicis variable", "gD*": "gamma Doradus variable", "RV*": "RV Tauri variable",
    "EB*": "eclipsing binary", "Al*": "eclipsing binary of Algol type", "bL*": "eclipsing binary of beta Lyrae type",
    "WU*": "eclipsing binary of W UMa type", "El*": "ellipsoidal variable", "CV*": "cataclysmic variable", "No*": "nova",
    "BY*": "spotted rotating star of BY Draconis type", "RS*": "active binary of RS CVn type", "a2*": "alpha2 CVn variable",
    "Or*": "Orion variable", "RC*": "R CrB variable",
}  # fmt: skip
OTHER_TYPES = {
    "*": "star", "**": "double or multiple star", "PM*": "star with a high proper motion", "SB*": "spectroscopic binary",
    "WD*": "white dwarf", "UV": "ultraviolet source", "IR": "infrared source", "X": "X-ray source", "Em*": "emission-line star",
    "Be*": "Be star", "TT*": "T Tauri star", "Y*O": "young stellar object", "RG*": "red giant", "AB*": "AGB star",
    "C*": "carbon star", "QSO": "quasar", "G": "galaxy",
}  # fmt: skip
SIMBAD_ECLIPSING = {"EB*", "Al*", "bL*", "WU*"}
# Objects made of many stars, and planets, which SIMBAD lists at the place of their star.
NOT_A_STAR = {
    "Pl",
    "Pl?",
    "Cl*",
    "OpC",
    "GlC",
    "As*",
    "MGr",
    "St*",
    "HII",
    "Cld",
    "MoC",
    "DNe",
    "RNe",
    "GNe",
    "SNR",
    "SFR",
    "ISM",
}
VSX_TYPES = {
    "E": "eclipsing binary", "EA": "eclipsing binary of Algol type", "EB": "eclipsing binary of beta Lyrae type",
    "EW": "eclipsing binary of W UMa type", "EC": "contact binary", "ED": "detached eclipsing binary",
    "ESD": "semi-detached eclipsing binary", "EP": "star with a transiting planet", "ELL": "ellipsoidal variable",
    "RR": "RR Lyrae variable", "RRAB": "RR Lyrae variable, type ab", "RRC": "RR Lyrae variable, type c",
    "RRD": "RR Lyrae variable, type d", "BL": "with the Blazhko effect", "CEP": "Cepheid variable", "DCEP": "classical Cepheid",
    "CWA": "type II Cepheid", "CWB": "type II Cepheid", "DSCT": "delta Scuti variable", "HADS": "delta Scuti variable, large amplitude",
    "SXPHE": "SX Phoenicis variable", "GDOR": "gamma Doradus variable", "BCEP": "beta Cephei variable",
    "SPB": "slowly pulsating B star", "ACV": "alpha2 CVn variable", "ROT": "rotating variable",
    "BY": "spotted rotating star of BY Draconis type", "RS": "active binary of RS CVn type", "M": "Mira variable",
    "SR": "semi-regular variable", "SRA": "semi-regular variable", "SRB": "semi-regular variable", "SRS": "semi-regular variable, short period",
    "L": "slow irregular variable", "LB": "slow irregular variable", "UV": "flare star", "UG": "dwarf nova", "CV": "cataclysmic variable",
    "N": "nova", "INS": "young irregular variable", "YSO": "young stellar object", "VAR": "variable of unspecified type",
    "S": "rapidly varying star, not studied further", "SD": "semi-detached",
}  # fmt: skip
VSX_ECLIPSING = {"E", "EA", "EB", "EW", "EC", "ED", "ESD"}
VSX_FLAGS = {
    "0": ("variable", "a known variable star"),
    "1": ("suspected", "only suspected of varying"),
    "2": ("constant", "listed as constant or not existing, after an earlier suspicion"),
    "3": ("duplicate", "marked as a possible duplicate of another entry"),
}
DISPOSITIONS = {
    "CP": ("planets", "known planet, established with the help of TESS"),
    "KP": ("planets", "known planet, found before TESS"),
    "PC": ("candidate", "planet candidate, not proven"),
    "APC": ("candidate", "ambiguous planet candidate, not proven"),
    "FP": ("false_alarm", "false positive: the dips have another cause than a planet"),
    "FA": ("false_alarm", "false alarm: the TESS signal itself was not real"),
    "": ("candidate", "status not stated, so not proven"),
}
_NAMES = ("V* ", "HD ", "HIP ", "NSV ", "TOI-", "TIC ", "TYC ", "BD", "2MASS ", "Gaia DR3 ")


def number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ---- what is compared ----------------------------------------------------------------------------------------
@dataclass(slots=True)
class Position:
    """The measured place of the star."""

    ra: float
    dec: float
    jd: float | None = None  # when it was there
    scale: float | None = None  # arcsec per raw pixel
    error: float | None = None  # arcsec, 1 sigma; None = could not be checked
    n_solutions: int = 0  # plate solutions the error was estimated from
    note: str = ""

    @property
    def possible(self) -> float:
        """Search radius: three pixels, at least 3 arcsec, or twice the error of the position."""
        return min(20.0, max(match_radius_arcsec(self.scale), 2 * (self.error or 0.0)))

    @property
    def reliable(self) -> float:
        return MIN_RADIUS_ARCSEC if self.scale is None else RELIABLE_SHARE * match_radius_arcsec(self.scale)

    @property
    def trusted(self) -> bool:
        return self.error is None or self.error <= self.reliable


@dataclass(slots=True)
class Entry:
    """One catalogue entry, in the same form for every catalogue."""

    key: str  # GAIA, VSX, ...
    service: str  # name for the reader
    name: str
    identifier: str
    kind: str
    ra: float
    dec: float
    epochs: tuple[float, ...]  # years for which the position may hold
    fetched: str
    pm: tuple[float, float] | None = None  # mas/yr, RA part multiplied by cos(dec)
    mags: tuple[float, float] | None = None  # brightest and faintest
    gaia: str = ""  # Gaia DR3 number given by the catalogue itself
    status: str = ""  # variable, suspected, constant, duplicate | planets, candidate, false_alarm
    says: str = ""  # that status in words
    eclipsing: str = ""  # "", "yes" or "perhaps"
    type: str = ""
    type_text: str = ""
    period: float | None = None
    url: str = ""
    names: list[str] = field(default_factory=list)
    facts: list[list[str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    # filled in by compare()
    separation: float = math.inf
    epoch: float | None = None  # the date at which it fitted best
    chance: float | None = None
    doubts: list[str] = field(default_factory=list)

    @property
    def reliable(self) -> bool:
        return not self.doubts


@dataclass(slots=True)
class Area:
    """What one catalogue lists around the position."""

    entries: list[Entry]
    radius: float  # arcsec covered, for the density of unrelated entries


@dataclass(slots=True)
class Comparison:
    position: Position
    star: Entry | None  # the Gaia star that gives most of the light
    neighbours: list[Entry]  # other Gaia stars inside the search radius
    near: dict[str, list[Entry]]  # catalogue -> entries inside the search radius, best first
    answered: tuple[str, ...]

    def best(self, key: str) -> Entry | None:
        return next(iter(self.near.get(key, [])), None)

    def all(self) -> list[Entry]:
        return [e for key in (VSX, SIMBAD, HOSTS, TESS, GAIA) for e in self.near.get(key, [])]


# ---- readers: one catalogue's rows -> entries ------------------------------------------------------------------
def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _pm(row: dict[str, Any], ra: str, dec: str) -> tuple[float, float] | None:
    a, d = number(row.get(ra)), number(row.get(dec))
    return None if a is None or d is None else (a, d)


def _gaia_id(text: Any) -> str:
    """ "...|Gaia DR3 123|..." -> "123". Numbers of earlier releases can differ and are not used."""
    for part in _text(text).split("|"):
        if part.strip().startswith("Gaia DR3 "):
            return part.strip()[9:].strip()
    return ""


def gaia_entries(rows: Iterable[dict[str, Any]], service: str, fetched: str) -> list[Entry]:
    out = []
    for r in rows:
        ra, dec, ident, g = (
            number(r.get("RA_ICRS")),
            number(r.get("DE_ICRS")),
            _text(r.get("Source")),
            number(r.get("Gmag")),
        )
        if ra is None or dec is None:
            continue
        e = Entry(GAIA, service, f"Gaia DR3 {ident}", ident, "star", ra, dec, (2016.0,), fetched, _pm(r, "pmRA", "pmDE"),
                  None if g is None else (g, g), ident, url=entry_url(GAIA, ident), rows=[r])  # fmt: skip
        for label, key, unit in (
            ("G magnitude", "Gmag", ""),
            ("Colour BP-RP", "BP-RP", " mag"),
            ("RUWE", "RUWE", ""),
        ):
            if (v := number(r.get(key))) is not None:
                e.facts.append([label, f"{v:.2f}{unit}"])
        if _text(r.get("VarFlag")).upper() == "VARIABLE":
            e.status, e.says = "suspected", "marked as variable by Gaia's automatic processing"
            e.facts.append(["Gaia variability flag", "VARIABLE"])
        out.append(e)
    return out


def vsx_type(text: str) -> tuple[str, str]:
    """(plain words, eclipsing: "yes", "perhaps" or ""). "|" separates types that could not be told apart, ":" is doubt."""
    words, eclipsing, rest = [], False, False
    for part in text.replace("|", "+").split("+"):
        codes = [c.strip(" :") for c in part.split("/")]
        known = [VSX_TYPES[c] for c in codes if c in VSX_TYPES]
        if known:
            words.append(", ".join(known))
        eclipsing, rest = eclipsing or codes[0] in VSX_ECLIPSING, rest or codes[0] not in VSX_ECLIPSING
    joined = (" or " if "|" in text else " and ").join(dict.fromkeys(words))
    unsure = ":" in text or ("|" in text and rest)
    return joined + (", type uncertain" if joined and ":" in text else ""), (
        "perhaps" if unsure else "yes"
    ) if eclipsing else ""


def vsx_entries(rows: Iterable[dict[str, Any]], service: str, fetched: str) -> list[Entry]:
    out = []
    for r in rows:
        ra, dec = number(r.get("RAJ2000")), number(r.get("DEJ2000"))
        if ra is None or dec is None:
            continue
        kind, name, ident = _text(r.get("Type")), _text(r.get("Name")), _text(r.get("OID"))
        status, says = VSX_FLAGS.get(_text(r.get("V")), ("suspected", "listed without a readable status"))
        words, eclipsing = vsx_type(kind)
        bright, faint, spread = (
            number(r.get("max")),
            number(r.get("min")),
            _text(r.get("f_min")).upper() == "Y",
        )
        mags = None
        if bright is not None:
            low = bright if faint is None else bright + faint if spread else faint
            mags = (min(bright, low), max(bright, low))
        # Stated for J2000 without proper motion, but entries taken from recent surveys keep the survey's own position.
        e = Entry(VSX, service, name, ident, "variable star" if status == "variable" else "variable-star entry", ra, dec,
                  (2000.0, 2016.0), fetched, None, mags, _gaia_id(name), status, says, eclipsing, kind, words,
                  number(r.get("Period")) or None, entry_url(VSX, ident), [name], rows=[r])  # fmt: skip
        e.facts.append(["Status in VSX", says])
        if bright is not None:
            text = f"{bright:g} {_text(r.get('n_max'))}".strip()
            if faint is not None:
                text += f", amplitude {faint:g}" if spread else f" to {faint:g}"
                text += f" {_text(r.get('n_min'))}".rstrip()
            e.facts.append(["Magnitude", text])
        if e.period and _text(r.get("u_Period")):
            e.facts.append(["Period", f"marked “{_text(r.get('u_Period'))}”: not certain"])
        if (epoch := number(r.get("Epoch"))) is not None:
            e.facts.append(["Reference time (HJD)", f"{epoch:.5f}"])
        out.append(e)
    return out


def _suspected(code: str) -> str:
    """ "RR?" and "V*?" -> "RR*" and "V*"; "" for a type that does not end in a question mark."""
    return code[:-1].rstrip("*") + "*" if code.endswith("?") else ""


def clean_name(name: str) -> str:
    """SIMBAD's "V* RR Lyr", "* alf Lyr" and "NAME Proxima" without the prefix."""
    for prefix in ("V* ", "* ", "NAME ", "EM* "):
        if name.startswith(prefix):
            return " ".join(name[len(prefix) :].split())
    return " ".join(name.split())


def simbad_entries(rows: Iterable[dict[str, Any]], service: str, fetched: str) -> list[Entry]:
    out = []
    for r in rows:
        ra, dec, main = number(r.get("ra")), number(r.get("dec")), _text(r.get("main_id"))
        code = _text(r.get("otype_txt"))
        if ra is None or dec is None or code in NOT_A_STAR:
            continue
        codes = list(dict.fromkeys([code, *_text(r.get("otypes")).split("|")]))
        sure = [c for c in codes if c in VARIABLE_TYPES]
        maybe = [c for c in codes if _suspected(c) in VARIABLE_TYPES]
        # The main type first, then the most specific: "V*" only says that it varies.
        telling = sorted(sure or maybe, key=lambda c: (c != code, c in ("V*", "V*?")))
        kind = telling[0] if telling else code
        words = VARIABLE_TYPES.get(kind) or OTHER_TYPES.get(kind) or ""
        if not sure and maybe:
            words = f"suspected {VARIABLE_TYPES[_suspected(kind)]}"
        ids = [" ".join(i.split()) for i in _text(r.get("ids")).split("|") if i.strip()]
        e = Entry(SIMBAD, service, clean_name(main), main, "object", ra, dec, (2000.0,), fetched, _pm(r, "pmra", "pmdec"),
                  None, _gaia_id(r.get("ids")), "variable" if sure else "suspected" if maybe else "",
                  "a known variable star" if sure else "only suspected of varying" if maybe else "", type=kind, type_text=words,
                  url=entry_url(SIMBAD, main), rows=[r])  # fmt: skip
        e.eclipsing = "yes" if set(sure) & SIMBAD_ECLIPSING else "perhaps" if "EB?" in codes else ""
        e.names = [clean_name(i) for p in _NAMES for i in ids if i.startswith(p)]
        if r.get("sp_type"):
            e.facts.append(["Spectral type", _text(r["sp_type"])])
        if len(codes) > 1:
            e.facts.append(["All types in SIMBAD", ", ".join(c for c in codes if c)])
        out.append(e)
    return out


def _amount(v: float | None, unit: str, digits: int = 4) -> str:
    return "" if v is None else f"{v:.{digits}g} {unit}"


def _joined(*parts: str) -> str:
    return ", ".join(p for p in parts if p) or "no numbers published"


def _grouped(rows: Iterable[dict[str, Any]], key: str) -> list[list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if number(r.get("ra")) is not None and number(r.get("dec")) is not None:
            groups.setdefault(_text(r.get(key)), []).append(r)
    return list(groups.values())


# The NASA lists do not state the date of their positions, though they behave like about 2015.5.
NASA_EPOCHS = (2000.0, 2015.5, 2016.0)


def host_entries(rows: Iterable[dict[str, Any]], service: str, fetched: str) -> list[Entry]:
    """One entry per star, from the list of established planets."""
    out = []
    for planets in _grouped(rows, "hostname"):
        r = planets[0]
        host, g = _text(r.get("hostname")), number(r.get("sy_gaiamag"))
        count = f"{len(planets)} known planet{'s' if len(planets) > 1 else ''}"
        e = Entry(HOSTS, service, host, host, "planet host", float(r["ra"]), float(r["dec"]), NASA_EPOCHS, fetched,
                  _pm(r, "sy_pmra", "sy_pmdec"), None if g is None else (g, g), _gaia_id(r.get("gaia_dr3_id")), "planets",
                  f"the host of {count}", type="planet host", type_text=count, url=entry_url(HOSTS, host), rows=planets)  # fmt: skip
        e.names = [
            n for k in ("hostname", "hd_name", "hip_name", "tic_id", "gaia_dr3_id") if (n := _text(r.get(k)))
        ]
        for p in sorted(planets, key=lambda p: _text(p.get("pl_name"))):
            name = _text(p.get("pl_name"))
            crosses = number(p.get("tran_flag")) == 1
            e.facts.append([name, _joined(
                "known to transit" if crosses else "not known to transit",
                _amount(number(p.get("pl_orbper")), "days per orbit", 8),
                _amount(number(p.get("pl_trandur")), "h transit"),
                _amount(number(p.get("pl_trandep")), "% deep"),
                f"known since {_text(p.get('disc_year'))}" if p.get("disc_year") else "",
            )])  # fmt: skip
            if number(p.get("pl_controv_flag")) == 1:
                e.warnings.append(
                    f"Warning: the NASA archive marks {name} as controversial, so its existence is disputed."
                )
        out.append(e)
    return out


def disposition(row: dict[str, Any]) -> tuple[str, str]:
    return DISPOSITIONS.get(_text(row.get("tfopwg_disp")).upper(), DISPOSITIONS[""])


def tess_entries(rows: Iterable[dict[str, Any]], service: str, fetched: str) -> list[Entry]:
    """One entry per star, from the list of TESS objects of interest."""
    out = []
    for tois in _grouped(rows, "tid"):
        tois.sort(key=lambda t: number(t.get("toi")) or 0.0)
        r, tic, t_mag = tois[0], _text(tois[0].get("tid")), number(tois[0].get("st_tmag"))
        found = {disposition(t)[0] for t in tois}
        status = next(s for s in ("planets", "candidate", "false_alarm") if s in found)
        says = {
            "planets": "listed by TESS as the host of a known planet",
            "candidate": "listed by TESS with a planet candidate that is not proven",
            "false_alarm": "listed by TESS as a false alarm, not as a planet",
        }[status]
        name = f"TOI-{_text(r.get('toi')).split('.')[0]}"
        codes = list(dict.fromkeys(_text(t.get("tfopwg_disp")) for t in tois))
        e = Entry(TESS, service, name, f"TIC {tic}", "TESS object of interest", float(r["ra"]), float(r["dec"]), NASA_EPOCHS, fetched,
                  _pm(r, "st_pmra", "st_pmdec"), None if t_mag is None else (t_mag, t_mag), status=status, says=says,
                  type=", ".join(c for c in codes if c), type_text="; ".join(dict.fromkeys(disposition(t)[1] for t in tois)),
                  url=entry_url(TESS, tic), names=[name, f"TIC {tic}"], rows=tois)  # fmt: skip
        for t in tois:
            ppm = number(t.get("pl_trandep"))
            e.facts.append([f"TOI-{_text(t.get('toi'))}", _joined(
                disposition(t)[1], _amount(number(t.get("pl_orbper")) or None, "days per orbit", 8),
                _amount(number(t.get("pl_trandurh")), "h long"), _amount(None if ppm is None else ppm / 1e4, "% deep"),
            )])  # fmt: skip
        out.append(e)
    return out


# ---- comparing the places --------------------------------------------------------------------------------------
def _plausible(e: Entry, star: Entry) -> bool:
    """Could they be the same star, going by brightness? Unknown brightness is no objection."""
    if e.mags is None or star.mags is None:
        return True
    return e.mags[0] - GROSS_MAG <= star.mags[0] <= e.mags[1] + GROSS_MAG


def _moved(e: Entry, pm: tuple[float, float] | None, start: float, year: float | None) -> tuple[float, float]:
    return (e.ra, e.dec) if pm is None or year is None else move(e.ra, e.dec, *pm, year - start)


def _apart(e: Entry, star: Entry, epoch: float) -> float:
    """Distance between an entry and a Gaia star at the date of the entry."""
    return separation_arcsec(e.ra, e.dec, *_moved(star, star.pm, 2016.0, epoch))


def _partner(e: Entry, stars: Sequence[Entry], epoch: float) -> Entry | None:
    """The Gaia star that this entry describes."""
    if e.gaia:
        return next((s for s in stars if s.identifier == e.gaia), None)
    near = [(d, s) for s in stars if (d := _apart(e, s, epoch)) <= SAME_PLACE_ARCSEC and _plausible(e, s)]
    return min(near, key=lambda p: p[0])[1] if near else None


def _place(e: Entry, pos: Position, year: float | None, stars: Sequence[Entry]) -> None:
    """Distance at the date of the observation, for the catalogue date that fits best."""
    dated = [(epoch, e.pm) for epoch in e.epochs]
    if e.pm is None and e.key != GAIA and separation_arcsec(pos.ra, pos.dec, e.ra, e.dec) <= 60:
        # An entry without a motion borrows that of its Gaia star, and the date at which it lies closest to that star.
        found = [(_apart(e, s, epoch), epoch, s.pm) for epoch in e.epochs if (s := _partner(e, stars, epoch))]
        if found:
            _, epoch, pm = min(found, key=lambda f: f[0])
            dated = [(epoch, pm)]
    for epoch, pm in dated:
        sep = separation_arcsec(pos.ra, pos.dec, *_moved(e, pm, epoch, year))
        if sep < e.separation - 1e-6:
            e.separation, e.epoch = sep, epoch


def compare(pos: Position, areas: dict[str, Area]) -> Comparison:
    """Measure every distance, pick the best entry of each catalogue and write down every doubt about it."""
    year = None if pos.jd is None else julian_year(pos.jd)
    stars = areas[GAIA].entries if GAIA in areas else []
    for s in stars:
        _place(s, pos, year, stars)
    inside = sorted((s for s in stars if s.separation <= pos.possible), key=lambda s: s.separation)
    # Several stars can share one star image of a small telescope; the light is mostly that of the brightest.
    fitting = [s for s in inside if s.separation <= pos.reliable] or inside
    star = min(fitting, key=lambda s: (_mag(s), s.separation), default=None)
    rivals = [s for s in fitting if star and s is not star and _mag(s) <= _mag(star) + GROSS_MAG]
    shared = ""
    if star is not None:
        _common_doubts(star, pos)
        if rivals:
            shared = (
                f"Gaia shows {len(rivals) + 1} stars at this place that differ by less than {GROSS_MAG:.0f} magnitudes, so it is unclear "
                "which of them was measured."
            )
            star.doubts.append(shared)
        bright = sum(1 for s in stars if _mag(s) <= _mag(star))
        _chance(star, bright, areas[GAIA].radius, "star at least as bright")
    near: dict[str, list[Entry]] = {GAIA: [star]} if star is not None else {}
    for key, area in areas.items():
        if key == GAIA:
            continue
        for e in area.entries:
            _place(e, pos, year, stars)
        found = [e for e in area.entries if e.separation <= pos.possible]
        found.sort(
            key=lambda e: (
                e.status == "duplicate",
                not _tied(e, star),
                e.separation > pos.reliable,
                e.separation,
            )
        )
        for n, e in enumerate(found):
            _common_doubts(e, pos)
            if not _tied(e, star):
                _chance(e, len(area.entries), area.radius, "entry of this catalogue")
            if shared:
                e.doubts.append(shared)
            _star_doubts(e, star, stars, GAIA in areas)
            if n:
                e.doubts.append(f"Another entry of the same catalogue, {found[0].name}, fits better.")
        if found and not _tied(found[0], star):
            limit = max(pos.reliable, 2 * found[0].separation)
            others = [
                e
                for e in found[1:]
                if e.status != "duplicate" and e.separation <= limit and _similar(found[0], e)
            ]
            if others:
                found[0].doubts.append(
                    f"Another entry of the same catalogue also fits: {', '.join(e.name for e in others[:3])}."
                )
        if found:
            near[key] = found
    return Comparison(pos, star, [s for s in inside if s is not star], near, tuple(areas))


def _mag(s: Entry) -> float:
    return s.mags[0] if s.mags else 99.0


def _tied(e: Entry, star: Entry | None) -> bool:
    """The catalogue itself names this Gaia star, so the distance does not have to decide."""
    return star is not None and bool(e.gaia) and e.gaia == star.identifier


def _similar(a: Entry, b: Entry) -> bool:
    return a.mags is None or b.mags is None or b.mags[0] <= a.mags[1] + GROSS_MAG


def _common_doubts(e: Entry, pos: Position) -> None:
    if not pos.trusted:
        e.doubts.append(f"The measured position is itself uncertain by about {pos.error:.1f} arcsec.")
    if e.separation > pos.reliable:
        e.doubts.append(
            f"It lies {e.separation:.1f} arcsec away; only matches within {pos.reliable:.1f} arcsec count as reliable."
        )


def _chance(e: Entry, n: int, radius: float, what: str) -> None:
    e.chance = chance_probability(n, radius, e.separation)
    if e.chance > MAX_CHANCE:
        e.doubts.append(
            f"The area is crowded: the chance of an unrelated {what} this close is about {100 * e.chance:.0f} %."
        )


def _star_doubts(e: Entry, star: Entry | None, stars: Sequence[Entry], asked: bool) -> None:
    if not asked or _tied(e, star):
        return
    if star is None:
        if e.mags is None or e.mags[0] > GAIA_BRIGHT_LIMIT:
            e.doubts.append(
                "Gaia, which lists nearly every star of ordinary brightness, shows none at the measured place."
            )
        return
    if e.gaia:
        e.doubts.append(
            f"The catalogue ties this entry to another star, Gaia DR3 {e.gaia}, not to the one at the measured place."
        )
        return
    epoch = e.epoch or 2000.0
    other = _partner(e, stars, epoch)
    if (
        other is not None
        and other is not star
        and _apart(e, other, epoch) < _apart(e, star, epoch) - CLEARLY_BETTER_ARCSEC
    ):
        e.doubts.append(
            f"It fits another star better: Gaia DR3 {other.identifier}, {other.separation:.1f} arcsec from the measured place."
        )
    if not _plausible(e, star):
        low, high = e.mags or (0.0, 0.0)
        size = f"{low:.1f}" if high - low < 0.05 else f"{low:.1f} to {high:.1f}"
        e.doubts.append(
            f"The brightness does not fit: magnitude {size} in the catalogue, {_mag(star):.1f} for the star at this place."
        )


# ---- the answer --------------------------------------------------------------------------------------------------
def describe(e: Entry) -> str:
    """One entry in one sentence, with its doubts."""
    text = f"{e.service}: {e.name}, {e.separation:.2f} arcsec away"
    if e.says:
        text += f", {e.says}"
    if e.key in (VSX, SIMBAD) and (e.type or e.type_text):
        text += f"; type {e.type}" + (f" ({e.type_text})" if e.type_text else "")
    if e.period:
        text += f"; period {e.period:.8g} days"
    text += "."
    if e.key in (HOSTS, TESS) and e.epoch is not None:
        text += f" The list does not date its positions; the one for {e.epoch:g} fits best."
    return text + (" Doubtful: " + " ".join(e.doubts) if e.doubts else "")


def _listed(e: Entry) -> dict[str, Any]:
    return {
        "service": e.service, "name": e.name, "identifier": e.identifier, "kind": e.kind, "separation": round(e.separation, 3),
        "reliable": e.reliable, "doubts": list(e.doubts), "type": e.type, "type_text": e.type_text, "period_d": e.period, "url": e.url,
        "fetched": e.fetched, "facts": [list(f) for f in e.facts],
    }  # fmt: skip


def _base(kind: str, headline: str, reasons: Iterable[str], checked: str) -> dict[str, Any]:
    return {
        "class": kind, "headline": headline, "reasons": list(dict.fromkeys(r for r in reasons if r)), "checked": checked,
        "star": None, "names": [], "gaia": None, "position": {"ra": None, "dec": None, "error_arcsec": None, "n_solutions": 0, "note": ""},
        "answered": [], "missing": [], "matches": [], "transits": [],
    }  # fmt: skip


def without_position(why: str, checked: str) -> dict[str, Any]:
    out = _base(
        "unidentified",
        "The star cannot be looked up, because its place on the sky is not known.",
        [why, SEEN_BEFORE],
        checked,
    )
    out["position"]["note"] = why
    return out


def _and(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def classify(
    category: str,
    c: Comparison,
    missing: Sequence[dict[str, str]],
    checked: str,
    known: Sequence[dict[str, Any]] = (),
    candidates: Sequence[dict[str, Any]] = (),
    false_alarms: Sequence[dict[str, Any]] = (),
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """The identity record described in docs/CONTRACTS.md.

    `missing`: {"key", "service", "why"} of every catalogue without a usable answer. The three lists are the comparisons
    with published transit times, best first: of known planets, of unproven TESS candidates and of TESS false alarms.
    `notes`: anything else the reader should know about the answers, such as their age.
    """
    lacking = [m for m in missing if m["key"] in NEEDED.get(category, ())]
    if category == Category.TRANSIT:
        kind, headline, reasons = _transit(c, lacking, known, candidates, false_alarms)
    else:
        kind, headline, reasons = _variable(c, lacking)
    entries = c.all()
    reasons += [w for e in entries for w in e.warnings]
    if c.neighbours:
        reasons.append(
            f"Gaia shows {len(c.neighbours)} more star(s) within {c.position.possible:.1f} arcsec. Their light can be mixed into "
            "the measurement, and the change could belong to one of them."
        )
    if c.position.jd is None:
        reasons.append(
            "The exposures have no time, so the motion of the stars since the catalogue date was not applied."
        )
    reasons += notes
    if missing:
        reasons.append(
            "No answer from " + _and([m["service"] for m in missing]) + ". That does not mean “not listed”."
        )
    if any(e.key != GAIA for e in entries):
        reasons.append(NOT_PROOF)
    if not kind.startswith("known"):
        reasons.append(SEEN_BEFORE)
    out = _base(kind, headline, reasons, checked)
    sure = [e for e in entries if e.reliable and e.status != "duplicate"]
    # SIMBAD's main name is the usual one; Gaia's number is a name of last resort.
    ranked = sorted(sure, key=lambda e: (HOSTS, SIMBAD, VSX, TESS, GAIA).index(e.key))
    if ranked:
        out["star"] = ranked[0].name
        out["names"] = [
            n for n in dict.fromkeys(n for e in ranked for n in [e.name, *e.names]) if n != ranked[0].name
        ]
    out["gaia"] = c.star.identifier if c.star else None
    p = c.position
    out["position"] = {
        "ra": p.ra, "dec": p.dec, "error_arcsec": None if p.error is None else round(p.error, 2), "n_solutions": p.n_solutions,
        "note": p.note,
    }  # fmt: skip
    out["answered"] = [
        k for k in (GAIA, VSX, SIMBAD, HOSTS) if k in c.answered and (k != HOSTS or TESS in c.answered)
    ]
    out["missing"] = [{"service": m["service"], "why": m["why"]} for m in missing]
    out["matches"] = [_listed(e) for e in entries]
    out["transits"] = [*known, *candidates, *false_alarms]
    return out


Verdict = tuple[str, str, list[str]]


def _known_variable(c: Comparison) -> Entry | None:
    """A reliable entry that calls the star variable without reservation, unless VSX has looked and says otherwise."""
    vsx, simbad = c.best(VSX), c.best(SIMBAD)
    if vsx and vsx.reliable and vsx.status == "variable":
        return vsx
    if (
        simbad
        and simbad.reliable
        and simbad.status == "variable"
        and not (vsx and vsx.reliable and vsx.status == "constant")
    ):
        return simbad
    return None


def _hints(c: Comparison) -> list[Entry]:
    """Entries that say something about variability, the most telling first."""
    order = {"variable": 0, "suspected": 1, "constant": 2, "duplicate": 3}
    found = [e for e in c.all() if e.key in (VSX, SIMBAD, GAIA) and e.status]
    return sorted(found, key=lambda e: (not e.reliable, order[e.status], e.key == GAIA, e.separation))


def _variable(c: Comparison, lacking: Sequence[dict[str, str]]) -> Verdict:
    hints = _hints(c)
    reasons = [describe(e) for e in hints]
    if (plain := c.best(SIMBAD)) is not None and not plain.status:
        reasons.append(describe(plain))
    known = _known_variable(c)
    if known is not None:
        what = known.type_text or "variable star"
        return (
            "known_variable",
            f"The star at this place is {known.name}, a known variable star"
            + (f" ({what})." if what != "variable star" else "."),
            reasons,
        )
    # A catalogue that is still silent could settle what a mere hint leaves open; an entry in VSX itself stands.
    if hints and (not lacking or (VSX in c.near and VSX in c.answered)):
        return "possible_match", _hint_headline(hints[0]), reasons
    return _open_end(
        c, lacking, reasons, "potential_variable", "VSX and SIMBAD list no variable star at this place."
    )


def _hint_headline(e: Entry) -> str:
    if not e.reliable:
        return f"This may be {e.name}, but the match is doubtful."
    if e.key == GAIA:
        return "Gaia's automatic processing marks this star as variable, but neither VSX nor SIMBAD was found to say so."
    if e.status == "constant":
        return f"This is most likely {e.name}, which VSX lists as constant or not existing."
    if e.status == "duplicate":
        return f"This is most likely {e.name}, which VSX marks as a possible duplicate of another entry."
    if e.status == "variable":  # SIMBAD against VSX
        return f"This is most likely {e.name}. SIMBAD calls it variable, but VSX lists it as constant or not existing."
    return f"This is most likely {e.name}, a star that is only suspected of varying."


def _open_end(
    c: Comparison, lacking: Sequence[dict[str, str]], reasons: list[str], kind: str, nothing: str
) -> Verdict:
    """No entry says anything useful. Whether that means "not listed" depends on the position and on who answered."""
    if not c.position.trusted:
        text = f"The position is uncertain by about {c.position.error:.1f} arcsec, too much to tell which star was measured."
        return (
            "unidentified",
            "The star cannot be identified, because its measured position is not reliable.",
            [text, *reasons],
        )
    if lacking:
        text = (
            "The check is not finished, because a catalogue it needs gave no answer: "
            + _and([m["service"] for m in lacking])
            + "."
        )
        return (
            "incomplete",
            text,
            [
                *reasons,
                "Try again later. Until then nothing can be said about whether this is a known object.",
            ],
        )
    if GAIA in c.answered and c.star is None and not any(c.near.values()):
        text = (
            f"Gaia, which lists nearly every star of ordinary brightness, shows none within {c.position.possible:.1f} arcsec. "
            "The position is probably wrong, or this is not a star."
        )
        return "unidentified", "No catalogue shows a star at the measured place.", [text, *reasons]
    return kind, nothing, reasons


def _binary(c: Comparison) -> tuple[Entry | None, str]:
    """An eclipsing binary explains a dip without any planet, so it is said first."""
    found = [e for e in c.all() if e.eclipsing and e.reliable and e.status in ("variable", "suspected")]
    if not found:
        return None, ""
    e = min(found, key=lambda e: (e.status != "variable", e.eclipsing != "yes"))
    sure = e.eclipsing == "yes" and e.status == "variable"
    text = "This star is a known eclipsing binary" if sure else "This star may be an eclipsing binary"
    source = "VSX" if e.key == VSX else "SIMBAD"
    return (
        e,
        f"{text} ({e.name}, type {e.type} in {source}). Two stars passing in front of each other can cause such a dip without any planet.",
    )


def _transit(
    c: Comparison, lacking: Sequence[dict[str, str]], known: Sequence[dict[str, Any]], candidates: Sequence[dict[str, Any]],
    false_alarms: Sequence[dict[str, Any]],
) -> Verdict:  # fmt: skip
    binary, warning = _binary(c)
    nasa, tess = c.best(HOSTS), c.best(TESS)
    reasons = [warning] if warning else []
    reasons += [describe(e) for e in c.all() if e.key != GAIA and (e.status or e is c.best(SIMBAD))]
    for t in [*known, *candidates, *false_alarms]:
        reasons.append(f"{t.get('planet')}: {t.get('summary')}" if t.get("summary") else "")
    also = " " + warning if warning else ""

    host = next((e for e in (nasa, tess) if e and e.reliable and e.status == "planets"), None)
    if host is not None:
        best = known[0] if known else None
        if best and best.get("verdict") == "consistent":
            text = f"The dip is consistent with a predicted transit of the known planet {best.get('planet')}."
            return "known_transit", text + also, reasons
        text = f"{host.name} has known planets, but this dip was not shown to be a transit of one of them."
        if best is None:
            reasons.append("The dip could not be compared with published transit times.")
        return "known_host", text + also, reasons
    if binary is not None and binary.status == "variable" and binary.eclipsing == "yes":
        return "known_variable", warning, reasons
    if any(m["key"] == HOSTS for m in lacking):  # the one list that can say "known planet" is silent
        return _open_end(c, lacking, reasons, "potential_transit", "")
    if tess and tess.reliable and tess.status == "false_alarm":
        text = f"TESS saw dips in this star too ({tess.name}), but they were judged to be a false alarm, not a planet."
        return "possible_match", text + also, reasons
    if tess and tess.reliable and tess.status == "candidate":
        fits = any(t.get("verdict") == "consistent" for t in candidates)
        text = f"This is most likely {tess.name}, a TESS planet candidate that is not proven."
        if fits:
            text += " The dip is consistent with its predicted time."
        return "possible_match", text + also, reasons
    doubtful = next((e for e in (nasa, tess) if e), None)
    if doubtful is not None:
        return (
            "possible_match",
            f"This may be {doubtful.name}, {doubtful.says}, but the match is doubtful.{also}",
            reasons,
        )
    variable = _known_variable(c)
    if variable is not None:
        text = f"The star at this place is {variable.name}, a known variable star. Its own changes can look like a dip."
        return "known_variable", text + also, reasons
    hints = [e for e in _hints(c) if e.status in ("variable", "suspected")]
    if hints and not lacking:
        return "possible_match", warning or _hint_headline(hints[0]), reasons
    nothing = (
        "Neither the lists of planets and TESS candidates nor VSX and SIMBAD explain a dip of this star."
    )
    return _open_end(c, lacking, reasons, "potential_transit", nothing)
