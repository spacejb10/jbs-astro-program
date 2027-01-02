"""Compare stored candidates with public catalogues: CATALOGUE evidence for all, an identity for stars and transits.

A catalogue answer never changes a candidate's quality: that describes the user's own measurement.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..core.errors import JbvbsError
from ..core.models import Candidate, Category, Evidence, Exposure, Measurement, Provenance, Sighting
from ..core.settings import Settings
from ..core.store import Store
from . import identity, passing, services
from .client import Answer, CatalogueError, Client, OfflineMiss
from .identity import Area, Comparison, Position
from .matching import (
    SOLAR_PARALLAX_ARCSEC,
    chance_probability,
    match_radius_arcsec,
    predict_events,
    separation_arcsec,
)
from .services import Cone, Listing

Progress = Callable[[float, str], None]

SKYBOT = services.SKYBOT.key
# identity.TESS is the second list of the NASA archive; both come from the service services.EXOPLANETS.
SERVICES_FOR: dict[str, tuple[str, ...]] = {
    Category.VARIABLE_STAR: (identity.GAIA, identity.VSX, identity.SIMBAD),
    Category.TRANSIT: (identity.GAIA, identity.HOSTS, identity.TESS, identity.VSX, identity.SIMBAD),
    Category.TRANSIENT: (identity.GAIA, SKYBOT, identity.VSX, identity.SIMBAD),
    Category.ANOMALY: (identity.GAIA, SKYBOT, identity.SIMBAD),
    Category.MOVING_OBJECT: (SKYBOT,),
}
IDENTIFIED = (Category.VARIABLE_STAR, Category.TRANSIT)
NAMES = {
    identity.GAIA: services.GAIA.name,
    identity.VSX: services.VSX.name,
    identity.SIMBAD: services.SIMBAD.name,
    identity.HOSTS: f"{services.EXOPLANETS.name}, list of known planets",
    identity.TESS: f"{services.EXOPLANETS.name}, TESS list",
    SKYBOT: services.SKYBOT.name,
}
HOW_TO_GET_COORDINATES = (
    "no sky coordinates, because its exposures hold no usable plate solution. Plate-solve the exposures and run the "
    "analysis again."
)
NO_SITE = (
    "naming a satellite needs the place of the telescope, and neither the file nor Settings gives it. Enter it in Settings under "
    "Analysis. It stays on this computer."
)
NO_TRAIL = "this trail cannot be compared with satellites, because its exposure is a stack or lacks its time, length or plate solution."
MAX_SIGHTINGS = 3  # of one trail; each must fit
SURE_CHANCE = 0.05  # with more unrelated satellites than this expected to fit, one that fits means little
SWITCHED_OFF = "online lookups are switched off, and no earlier answer is stored"
MAX_TRACK_ALLOWANCE = 120.0  # arcsec
MAX_SOLUTIONS = 25  # exposures whose plate solutions are compared: ample for a spread, and quick
MIN_MIDDLE = 3  # with fewer solutions there is no telling which one is off
REUSE_ARCSEC = 2.0  # a position this close to the one asked about before gets the same, stored answers
DENSITY_RADIUS = 3600.0  # arcsec around the star in which the NASA lists are counted
UTC_TDB_D = 69.2 / 86400  # the error if a published time is UTC and not TDB, or the reverse


@dataclass(slots=True)
class Target:
    """What is known about one candidate's place on the sky."""

    ra: float
    dec: float
    jds: list[float]  # mid-exposure JD (UTC), sorted
    jd: float | None  # time to which the position refers
    radius: float  # arcsec, for stars
    scale: float | None  # arcsec per raw pixel
    track_allowance: float = 0.0  # arcsec, when the position of a mover at `jd` is not known exactly
    error: float | None = None  # arcsec, from comparing plate solutions
    n_solutions: int = 0
    note: str = ""


@dataclass(slots=True)
class Finding:
    """What one service contributed."""

    evidence: list[Evidence] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    matched: bool = False

    def say(self, text: str) -> None:
        self.evidence.append(Evidence(text, Provenance.CATALOGUE))

    def number(self, name: str, value: float | str | None, unit: str, note: str, err: float | None = None) -> None:
        if value is not None:
            self.measurements.append(Measurement(name, value, unit, err, Provenance.CATALOGUE, note))


def _when(a: Answer) -> str:
    text = f"retrieved {a.fetched[:10]}"
    if a.stale:
        text += f", {a.age_days():.0f} days old because {a.problem.rstrip('.')}"
    return text


def _f(value: Any, fmt: str, unit: str = "") -> str:
    v = services._num(value)
    return "unknown" if v is None else f"{v:{fmt}}{unit}"


# ---- position and time --------------------------------------------------------------------------------------
def _dated(cand: Candidate) -> list[Sighting]:
    return sorted((s for s in cand.sightings if s.jd_utc_mid is not None), key=lambda s: s.jd_utc_mid or 0.0)


def _solutions(store: Store, cand: Candidate) -> tuple[float | None, list[tuple[float, float]], float | None]:
    """(arcsec per RAW pixel, the star's place according to each exposure's own plate solution, the solver's own error).

    At most MAX_SOLUTIONS exposures, spread evenly. The last value is known only for solutions made by this application.
    """
    from astropy.wcs.utils import proj_plane_pixel_scales

    from ..imaging.products import celestial_wcs

    seen = {s.exposure_id: s for s in cand.sightings}
    usable = list(seen.values())
    step = max(1, math.ceil(len(usable) / MAX_SOLUTIONS))
    scale, places, stated = None, [], None
    for s in usable[::step]:
        exposure = store.exposure(s.exposure_id)
        wcs = celestial_wcs(exposure) if exposure is not None else None
        if exposure is None or wcs is None:
            continue
        if scale is None:
            value = float(proj_plane_pixel_scales(wcs).mean()) * 3600
            scale = value if math.isfinite(value) and value > 0 else None
        if stated is None and exposure.solution:
            stated = services._num(exposure.solution.get("error_arcsec"))
        if s.x is not None and s.y is not None:
            ra, dec = wcs.all_pix2world([s.x], [s.y], 0)  # 0-based pixels
            if (place := _pair(ra[0], dec[0])) is not None:
                places.append(place)
    return scale, places, stated


def _middle(values: list[float]) -> float:
    v = sorted(values)
    n = len(v)
    return (v[(n - 1) // 2] + v[n // 2]) / 2


def _spread(places: list[tuple[float, float]]) -> tuple[float, float, float]:
    """(middle RA, middle Dec, distance in arcsec that holds 68 % of the places).

    A median and a percentile, so that a single wrong solution among many does no harm. The error of one solution is
    not divided by the square root of their number: errors of a lens or a star catalogue are the same in all of them.
    """
    ra0 = places[0][0]
    ra = ra0 + _middle([(a - ra0 + 180) % 360 - 180 for a, _ in places])  # also right across RA 0
    dec = _middle([d for _, d in places])
    apart = sorted(separation_arcsec(ra, dec, a, d) for a, d in places)
    n = len(apart)
    return ra % 360, dec, apart[min(n - 1, math.ceil(0.68 * n) - 1)] * math.sqrt(n / max(1, n - 1))


def _refine(t: Target, places: list[tuple[float, float]], stated: float | None) -> None:
    """Position and uncertainty of a star from all the plate solutions that show it."""
    t.n_solutions = len(places)
    if not places:
        t.note = "The plate solutions could not be read again, so the error of the position is not known."
        return
    ra, dec, spread = _spread(places)
    if len(places) == 1:
        t.error = stated
        t.note = "Only one exposure has a plate solution, so " + (
            "its error is the one stated by the solving program." if stated is not None else "its error could not be checked."
        )
        return
    off = separation_arcsec(ra, dec, t.ra, t.dec)
    t.note = f"The plate solutions of {len(places)} exposures agree to about {spread:.1f} arcsec."
    if len(places) >= MIN_MIDDLE:
        t.ra, t.dec, t.error = ra, dec, spread
        if off > max(1.0, 2 * spread):
            t.note += f" The middle of them is used; the position stored with the candidate is {off:.1f} arcsec off."
    else:
        t.error = max(spread, off)
    if t.error > Position(t.ra, t.dec, scale=t.scale).reliable:
        t.note += " That is too much for a reliable identification."


def locate(store: Store, cand: Candidate) -> Target | None:
    """None without coordinates."""
    dated = _dated(cand)
    middle = dated[len(dated) // 2] if dated else None
    ra, dec, jd = cand.ra_deg, cand.dec_deg, middle.jd_utc_mid if middle else None
    allowance = 0.0
    scale, places, stated = _solutions(store, cand)
    moving = cand.category == Category.MOVING_OBJECT
    own = [s for s in dated if _pair(s.values.get("ra_deg"), s.values.get("dec_deg")) is not None]
    if moving and own:
        s = own[len(own) // 2]
        ra, dec = _pair(s.values.get("ra_deg"), s.values.get("dec_deg")) or (None, None)
        jd = s.jd_utc_mid
    elif moving and len(dated) > 1:
        # Which moment the single stored position belongs to is unknown: allow for half the observed track.
        a, b = dated[0], dated[-1]
        allowance = MAX_TRACK_ALLOWANCE
        if scale is not None and None not in (a.x, a.y, b.x, b.y):
            allowance = min(allowance, 0.5 * scale * math.hypot(b.x - a.x, b.y - a.y))  # type: ignore[operator]
    if _pair(ra, dec) is None:
        return None
    jds = [float(s.jd_utc_mid) for s in dated if s.jd_utc_mid is not None]
    t = Target(float(ra), float(dec), jds, jd, match_radius_arcsec(scale), scale, allowance)  # type: ignore[arg-type]
    if cand.category in IDENTIFIED:
        _refine(t, places, stated)
    return t


def _pair(ra: Any, dec: Any) -> tuple[float, float] | None:
    a, d = services._num(ra), services._num(dec)
    return (a, d) if a is not None and d is not None and abs(d) <= 90 else None


# ---- asking -----------------------------------------------------------------------------------------------------
class Book:
    """The catalogues as one job uses them. The two long NASA lists are read once, and a failure is remembered."""

    def __init__(self, client: Client) -> None:
        self.client = client
        self._lists: dict[str, Listing | CatalogueError] = {}

    def listing(self, key: str) -> Listing:
        if key not in self._lists:
            try:
                self._lists[key] = (services.planet_list if key == identity.HOSTS else services.candidate_list)(self.client)
            except CatalogueError as exc:
                self._lists[key] = exc
        found = self._lists[key]
        if isinstance(found, CatalogueError):
            raise found
        return found

    def area(self, key: str, ra: float, dec: float, needed: float) -> tuple[Area, Answer]:
        """All entries of one catalogue around a place. `needed`: arcsec that must be covered completely."""
        if key in (identity.HOSTS, identity.TESS):
            found = self.listing(key)
            read = identity.host_entries if key == identity.HOSTS else identity.tess_entries
            rows = found.near(ra, dec, DENSITY_RADIUS)
            return Area(read(rows, NAMES[key], found.answer.fetched), DENSITY_RADIUS), found.answer
        ask, reader = {
            identity.GAIA: (services.gaia, identity.gaia_entries),
            identity.VSX: (services.vsx, identity.vsx_entries),
            identity.SIMBAD: (services.simbad, identity.simbad_entries),
        }[key]
        cone = ask(self.client, ra, dec)
        # An answer cut at the row limit is only good for the area it still covers; without an order that is none.
        if cone.truncated and (key != identity.VSX or cone.radius < needed):
            raise CatalogueError(f"{NAMES[key]} lists more objects in this crowded area than can be compared.")
        rows = [s.values for s in cone.sources]
        return Area(reader(rows, cone.provider or NAMES[key], cone.answer.fetched), cone.radius), cone.answer


# ---- what each catalogue contributes as evidence ------------------------------------------------------------------
def _not_listed(name: str, radius: float, extra: str, a: Answer) -> str:
    return (
        f"{name}: not listed within {radius:.1f} arcsec of the measured position{extra} ({_when(a)}). This does not prove "
        "that the object was never studied."
    )


def star_finding(key: str, c: Comparison, area: Area, answer: Answer, t: Target, cand: Candidate) -> Finding:
    """The best entry of one star catalogue in words and numbers, or that there is none."""
    out = Finding()
    e = c.best(key)
    if e is None:
        extra = " as a planet host" if key == identity.HOSTS else ""
        nearest = min(area.entries, key=lambda x: x.separation, default=None)
        if key == identity.VSX and nearest is not None:
            extra = f"; the nearest entry is {nearest.name}, {nearest.separation:.0f} arcsec away"
        out.say(_not_listed(NAMES[key], c.position.possible, extra, answer))
        return out
    out.matched = True
    facts = "; ".join(f"{label}: {text}" for label, text in e.facts)
    chance = f" Chance of an unrelated entry this close: {e.chance:.2g}." if e.chance is not None else ""
    out.say(f"{identity.describe(e)}{' ' + facts + '.' if facts else ''}{chance} ({_when(answer)})")
    note = f"{e.service}: {e.name}, {_when(answer)}."
    label = {
        identity.GAIA: "Separation from the Gaia DR3 star", identity.VSX: "Separation from the VSX entry",
        identity.SIMBAD: "Separation from the SIMBAD object", identity.HOSTS: f"Separation from the planet host {e.name}",
        identity.TESS: f"Separation from {e.name}",
    }[key]  # fmt: skip
    out.number(label, round(e.separation, 3), "arcsec", note)
    if key == identity.GAIA:
        out.number("Gaia G magnitude", e.mags[0] if e.mags else None, "mag", note)
        out.number("Gaia BP-RP colour", services._num(e.rows[0].get("BP-RP")), "mag", note)
        if c.neighbours:
            out.say(
                f"{e.service}: {len(c.neighbours)} more star(s) within {c.position.possible:.1f} arcsec. Their light may be "
                "mixed into the measurement, and the change could belong to one of them."
            )
    if key == identity.VSX:
        out.number("Period in VSX", e.period, "d", note)
        epoch = services._num(e.rows[0].get("Epoch"))
        # For eclipsing types the epoch is a minimum; for all others it is a maximum.
        if e.eclipsing and e.period and epoch:
            out.say(f"{e.service}, {e.name}: {_prediction(t, cand, epoch, e.period)}")
    if key == identity.HOSTS:
        for p in e.rows:
            out.number(f"Published period of {p.get('pl_name')}", services._num(p.get("pl_orbper")), "d", note)
    return out


def _prediction(t: Target, cand: Candidate, t0: float, period: float) -> str:
    """Did VSX put an eclipse inside the observations, and does it agree with the dip measured here?"""
    if not t.jds:
        return "no comparison with the published eclipses is possible, because the exposures have no time."
    if t0 < 2_400_000:
        return "no comparison with the published eclipses is possible: the reference time is not a full Julian date."
    import numpy as np

    from ..photometry.timing import to_bjd_tdb

    bjd = to_bjd_tdb(np.array(t.jds), t.ra, t.dec, None)  # Earth's centre: at most 0.02 s off
    if bjd is None or not np.isfinite(bjd).any():
        return "no comparison with the published eclipses is possible."
    times = bjd[np.isfinite(bjd)]
    unknown = "VSX gives no uncertainties, so the error of this prediction is not known"
    events = predict_events(t0, UTC_TDB_D, period, 0.0, 0.0, float(times.min()), float(times.max()))
    if not events:
        return f"no published main eclipse falls inside the observations ({unknown})."
    measured = services._num((cand.extra.get("transit") or {}).get("mid_bjd_tdb"))
    pick = min(events, key=lambda e: abs(e.mid - (measured if measured is not None else float(times.mean()))))
    text = f"{len(events)} published main eclipse(s) may touch the observations; middle at BJD {pick.mid:.4f} ({unknown})"
    if measured is not None:
        text += f". The dip measured here is centred {(measured - pick.mid) * 1440:+.1f} min from it"
    return text + "."


def _chance(cone: Cone, sep: float) -> str:
    return f"chance of an unrelated entry this close {chance_probability(len(cone.sources), cone.radius, sep):.2g}"


def match_skybot(client: Client, t: Target) -> Finding:
    out = Finding()
    if t.jd is None:
        out.say("SkyBoT (IMCCE): not asked, because the exposures have no time.")
        return out
    cone = services.skybot(client, t.ra, t.dec, t.jd)
    near = []
    for s in cone.sources:
        distance = services._num(s.values.get("distance_au"))
        parallax = SOLAR_PARALLAX_ARCSEC / distance if distance else 0.0
        tolerance = t.radius + t.track_allowance + 2 * (services._num(s.values.get("error_arcsec")) or 0.0) + parallax
        if s.separation <= tolerance:
            near.append((s, tolerance))
    if not near:
        extra = " at the time of the exposure"
        if cone.sources:
            s = cone.sources[0]
            extra += f"; the nearest known object is {s.name}, {s.separation:.0f} arcsec away, V = {_f(s.values.get('vmag'), '.1f')}"
        out.say(_not_listed("SkyBoT (IMCCE)", t.radius + t.track_allowance, extra, cone.answer))
        return out
    out.matched = True
    for s, tolerance in near[:5]:
        v = s.values
        number = f"({v['number']}) " if v.get("number") else ""
        out.say(
            f"SkyBoT (IMCCE): consistent with {number}{s.name}, class {v.get('class') or 'not given'}, predicted "
            f"{s.separation:.1f} arcsec away (tolerance {tolerance:.1f} arcsec including the parallax of an unknown site), "
            f"V = {_f(v.get('vmag'), '.1f')}, motion {_f(v.get('rate_ra'), '+.1f')} arcsec/h in RA and "
            f"{_f(v.get('rate_dec'), '+.1f')} arcsec/h in Dec; {_chance(cone, s.separation)} ({_when(cone.answer)}). Check that "
            "your images reach this brightness."
        )
        note = f"SkyBoT, seen from the Earth's centre, {_when(cone.answer)}."
        out.number(f"Separation from {s.name}", round(s.separation, 2), "arcsec", note, services._num(v.get("error_arcsec")))
        out.number(f"Predicted magnitude of {s.name}", services._num(v.get("vmag")), "mag (V)", note)
        out.number(f"Distance of {s.name} from the Earth", services._num(v.get("distance_au")), "au", note)
        out.number(f"Distance of {s.name} from the Sun", services._num(v.get("sun_au")), "au", note)
        if len(near) == 1:
            _facts(client, out, s.name, str(v.get("number") or s.name))
    return out


def _facts(client: Client, out: Finding, name: str, ask: str) -> None:
    """What is known about an asteroid. Its size is measured, or else estimated from its brightness. Without an answer the match stays as it is."""
    try:
        answer = services.small_body(client, ask)
    except CatalogueError:
        return
    known, source = answer.payload, f"{services.SBDB.name}, {_when(answer)}"
    if "diameter" in known:
        out.number(f"Diameter of {name}", known["diameter"], "km", f"{source}.", known.get("diameter_error"))
    elif "H" in known:
        low, high = services.size_from_brightness(known["H"])
        note = f"Estimated from its absolute magnitude H = {known['H']:g} ({source}), for a surface that reflects 5 % to 25 % of the light."
        out.number(f"Smallest likely diameter of {name}", float(f"{low:.2g}"), "km", note)
        out.number(f"Largest likely diameter of {name}", float(f"{high:.2g}"), "km", note)
    out.number(f"Type of {name}", known.get("type"), "", f"{source}.")
    out.number(f"Time {name} takes to go round the Sun", known.get("year_d"), "d", f"{source}.")
    out.number(f"Time {name} takes to turn once", known.get("rot_per"), "h", f"{source}.")
    if found := known.get("found_date"):
        text = found + (f" by {known['found_who']}" if known.get("found_who") else "") + (f", {known['found_location']}" if known.get("found_location") else "")
        out.number(f"Discovery of {name}", text, "", f"{source}.")
    for key, title in (("neo", f"{name} is a near-Earth object"), ("pha", f"{name} is listed as potentially hazardous")):
        if key in known:
            out.number(title, "yes" if known[key] else "no", "", f"{source}.")


# ---- transits ---------------------------------------------------------------------------------------------------
def usable_times(store: Store, cand: Candidate) -> list[float]:
    """JD (UTC) of the measurements that count, from the light curve, or else of the exposures that show the star."""
    curve = store.lightcurve_for(cand)
    if curve is None:
        return [float(s.jd_utc_mid) for s in _dated(cand) if s.jd_utc_mid is not None]
    import numpy as np

    from ..photometry.differential import usable

    flux = np.array([math.nan if v is None else v for v in curve.rel_flux], dtype=float)
    good = usable(np.array(curve.flags, dtype=int), flux)
    return sorted(float(t) for t, ok in zip(curve.jd_utc_mid, good, strict=True) if ok and math.isfinite(t))


Comparisons = list[dict[str, Any]]


def _dated_source(found: Comparisons, a_name: str, fetched: str) -> Comparisons:
    for t in found:
        t["source"] = f"{t.get('source') or a_name}, looked up {fetched[:10]}"
    return found


def compare_transits(
    book: Book, c: Comparison, cand: Candidate, times: list[float], missing: list[dict[str, str]]
) -> tuple[Comparisons, Comparisons, Comparisons]:
    """The dip against published transits: of known planets, of unproven TESS candidates, and of TESS false alarms.

    Only the best entry of each list is compared, and only the name of that star is sent to the archive.
    """
    from . import ephemeris

    observed = cand.extra.get("transit") or {}
    known: Comparisons = []
    host, tess = c.best(identity.HOSTS), c.best(identity.TESS)
    if host is not None:
        name = f"{services.EXOPLANETS.name}, published transits of {host.name}"
        try:
            a = services.planet_solutions(book.client, host.identifier)
        except CatalogueError as exc:
            missing.append({"key": "solutions", "service": name, "why": _why(exc)})
        else:
            known = _dated_source(ephemeris.compare_host(a.payload, observed, times), name, a.fetched)
    by_status: dict[str, Comparisons] = {"planets": [], "candidate": [], "false_alarm": []}
    for status, found in by_status.items():
        rows = [r for r in tess.rows if identity.disposition(r)[0] == status] if tess is not None else []
        # A planet in both lists is compared once, with the publications rather than with the TESS entry.
        if rows and tess is not None and not (status == "planets" and known):
            found += _dated_source(ephemeris.compare_toi(rows, observed, times), tess.service, tess.fetched)
    return known or by_status["planets"], by_status["candidate"], by_status["false_alarm"]


def _why(exc: CatalogueError) -> str:
    return SWITCHED_OFF if isinstance(exc, OfflineMiss) else str(exc)


# ---- storing -----------------------------------------------------------------------------------------------
def replace_entries(cand: Candidate, service_key: str, found: Finding) -> None:
    """Put this service's statements in place of the ones it made earlier. Other services keep theirs."""
    book = dict(cand.extra.get("catalogue") or {})
    old = book.get(service_key) or {}
    texts, names = set(old.get("evidence", [])), set(old.get("measurements", []))
    cand.evidence = [e for e in cand.evidence if not (e.provenance == Provenance.CATALOGUE and e.text in texts)]
    cand.measurements = [
        m for m in cand.measurements if not (m.provenance == Provenance.CATALOGUE and m.name in names)
    ]
    cand.evidence += found.evidence
    cand.measurements += found.measurements
    book[service_key] = {
        "evidence": [e.text for e in found.evidence],
        "measurements": [m.name for m in found.measurements],
        "matched": found.matched,
    }
    cand.extra["catalogue"] = book


def _asked_at(cand: Candidate, t: Target) -> tuple[float, float]:
    """Where to ask. A re-measured star moves by a fraction of an arcsec: asking at the old place finds the stored answers.

    Every distance is worked out from the present position, whatever place was asked about.
    """
    before = (cand.extra.get("catalogue") or {}).get("asked")
    if isinstance(before, (list, tuple)) and len(before) == 2:
        place = _pair(*before)
        if place is not None and separation_arcsec(*place, t.ra, t.dec) <= REUSE_ARCSEC:
            return place
    return t.ra, t.dec


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _trail(exposure: Exposure, s: Sighting) -> passing.Trail | None:
    from ..imaging.products import celestial_wcs

    line, wcs = s.shape or {}, celestial_wcs(exposure)
    if line.get("type") != "line" or wcs is None or exposure.is_stack or exposure.jd_utc_mid is None or not exposure.exposure_s:
        return None
    ra, dec = wcs.all_pix2world([line["x1"], line["x2"]], [line["y1"], line["y2"]], 0)
    first, second = _pair(ra[0], dec[0]), _pair(ra[1], dec[1])
    if first is None or second is None or separation_arcsec(*first, *second) < 60:
        return None
    return passing.Trail((first, second), exposure.jd_utc_mid - exposure.exposure_s / 172800, exposure.exposure_s)


def _passes(client: Client, store: Store, cand: Candidate) -> tuple[passing.Match | None, str]:
    """Which satellites fit every sighting of a trail, or why that cannot be said."""
    from ..photometry.timing import resolve_site

    result: passing.Match | None = None
    for s in _dated(cand)[:MAX_SIGHTINGS]:
        exposure = store.exposure(s.exposure_id)
        trail = _trail(exposure, s) if exposure is not None else None
        if exposure is None or trail is None:
            continue
        site = resolve_site([exposure], client.settings)
        if site is None:
            return None, NO_SITE
        found = passing.compare(passing.orbits(client, trail.start), trail, site.lat_deg, site.lon_deg, site.elev_m or 0.0)
        if result is not None:
            both = {p.number for p in result.fits}
            found.fits = [p for p in found.fits if p.number in both]
        result = found
    return result, "" if result is not None else NO_TRAIL


def _orbit_age(days: float) -> str:
    if abs(days) < 0.1:
        return "The orbit was measured at almost the same time."
    return f"The orbit was measured {abs(days):.1f} days {'before' if days > 0 else 'after'} the exposure."


def pass_finding(m: passing.Match) -> Finding:
    """In words. The distance to the satellite is left out: with its orbit it would tell where the telescope stood."""
    f = Finding(matched=bool(m.fits))
    for p in m.fits[: passing.LISTED]:
        f.say(
            f"Possibly {p.name} (catalogue number {p.number}). Its known orbit runs {p.off:.2f}° from the middle of the trail, where "
            f"{p.allowed:.2f}° is allowed, and in the same direction to {p.angle:.1f}°, while the shutter was open. It was about "
            f"{p.height:,.0f} km up, in sunlight. {_orbit_age(p.age)}"
        )
    if len(m.fits) > 1:
        rest = len(m.fits) - passing.LISTED
        f.say(f"{len(m.fits)} satellites fit{f', {rest} more than are listed' if rest > 0 else ''}. They cannot be told apart, because the picture does not say when in the exposure the trail was made.")
    if m.fits and m.chance > SURE_CHANCE:
        f.say(f"The sky was crowded there: about {m.chance:.2f} unrelated satellites would fit by accident.")
    if not m.fits:
        f.say(
            f"None of {m.tested:,} satellites with a public orbit fits this trail. {m.around} others passed within {passing.AROUND:.0f}° in "
            f"sunlight during the exposure, and {m.dark} in the shadow of the Earth, where they cannot be seen. An aircraft, a meteor or "
            "a satellite missing from the public lists would explain that. So would a wrong clock or a wrong place in the file."
        )
    return f


def look_up_passes(client: Client, store: Store, cand: Candidate) -> tuple[bool | None, str]:
    """Compare one trail with the satellites of that night. (whether one fits, or None with the reason why nothing could be said)"""
    m, why = _passes(client, store, cand)
    if m is None:
        return None, why
    replace_entries(cand, passing.ARCHIVE.key, pass_finding(m))
    cand.extra["satellites"] = {
        "checked": _now(), "tested": m.tested, "around": m.around, "dark": m.dark, "sure": len(m.fits) == 1 and m.chance <= SURE_CHANCE,
        "fits": [{"name": p.name, "number": p.number, "off_deg": round(p.off, 3), "allowed_deg": round(p.allowed, 3),
                  "angle_deg": round(p.angle, 2), "height_km": round(p.height), "orbit_age_d": round(p.age, 2)} for p in m.fits[: passing.LISTED]],
    }  # fmt: skip
    return bool(m.fits), ""


@dataclass(slots=True)
class Outcome:
    answered: int = 0
    matched: bool = False
    switched_off: int = 0  # questions left out because lookups are off
    errors: list[str] = field(default_factory=list)


def look_up(book: Book, store: Store, cand: Candidate, t: Target) -> Outcome:
    """Ask every catalogue that suits this candidate and add the answers to it. Saving is left to the caller."""
    out = Outcome()
    ra, dec = _asked_at(cand, t)
    pos = Position(t.ra, t.dec, t.jd, t.scale, t.error, t.n_solutions, t.note)
    areas: dict[str, Area] = {}
    answers: dict[str, Answer] = {}
    missing: list[dict[str, str]] = []
    findings: dict[str, Finding] = {}
    for key in SERVICES_FOR[cand.category]:
        try:
            if key == SKYBOT:
                findings[key] = match_skybot(book.client, t)
            else:
                areas[key], answers[key] = book.area(key, ra, dec, pos.possible + REUSE_ARCSEC)
        except CatalogueError as exc:
            missing.append({"key": key, "service": NAMES[key], "why": _why(exc)})
            if isinstance(exc, OfflineMiss):
                out.switched_off += 1
            else:
                out.errors.append(str(exc))
    c = identity.compare(pos, areas)
    for key, area in areas.items():
        findings[key] = star_finding(key, c, area, answers[key], t, cand)
    out.answered = len(findings)
    out.matched = any(f.matched for f in findings.values())
    for key, found in findings.items():
        replace_entries(cand, key, found)
    if findings:
        cand.extra["catalogue"]["asked"] = [ra, dec]
    if cand.category in IDENTIFIED and (findings or not out.switched_off):
        n = len(missing)
        compared: tuple[Comparisons, Comparisons, Comparisons] = ([], [], [])
        if cand.category == Category.TRANSIT:
            compared = compare_transits(book, c, cand, usable_times(store, cand), missing)
        out.switched_off += sum(m["why"] == SWITCHED_OFF for m in missing[n:])
        out.errors += [m["why"] for m in missing[n:] if m["why"] != SWITCHED_OFF]
        notes = [f"{NAMES[k]}: the answer used was {_when(a)}." for k, a in answers.items() if a.stale]
        cand.extra["identity"] = identity.classify(cand.category, c, missing, _now(), *compared, notes=notes)
    return out


def crossmatch_candidates(
    store: Store, candidate_ids: Sequence[int], settings: Settings, progress: Progress, client: Client | None = None
) -> dict[str, Any]:
    """Look every candidate up in the services that suit its category.

    Returns {"checked", "matched", "skipped", "errors", "messages"}. `progress` may raise Cancelled; candidates
    finished before that are already saved.
    """
    ids = list(dict.fromkeys(int(i) for i in candidate_ids))
    done = 0
    if client is None:
        client = Client(store, settings, lambda: progress(done / max(1, len(ids)), "Asking the catalogues"))
    book = Book(client)
    checked = matched = skipped = missing = 0
    errors: list[str] = []
    messages: list[str] = []
    for done, cid in enumerate(ids):
        progress(done / len(ids), f"Candidate {done + 1} of {len(ids)}")
        cand = store.candidate(cid)
        if cand is None:
            skipped += 1
            messages.append(f"Candidate {cid} no longer exists.")
            continue
        tag = cand.uid or str(cid)
        if cand.category == Category.SATELLITE:
            try:
                fits, why = look_up_passes(client, store, cand)
            except CatalogueError as exc:
                skipped += 1
                missing += isinstance(exc, OfflineMiss)
                if not isinstance(exc, OfflineMiss):
                    errors.append(str(exc))
                continue
            if fits is None:
                skipped += 1
                messages.append(f"{tag}: {why}")
                continue
            checked += 1
            matched += int(fits)
            store.update_candidate_body(cand, "satellite check", "a satellite fits" if fits else "no known satellite fits")
            continue
        if not SERVICES_FOR.get(cand.category):
            skipped += 1
            messages.append(f"{tag}: no catalogue applies to this kind of finding.")
            continue
        target = locate(store, cand)
        if target is None:
            skipped += 1
            messages.append(f"{tag}: {HOW_TO_GET_COORDINATES}")
            if cand.category in IDENTIFIED:
                why = HOW_TO_GET_COORDINATES[0].upper() + HOW_TO_GET_COORDINATES[1:]
                cand.extra["identity"] = identity.without_position(why, _now())
                store.update_candidate_body(cand, "catalogue cross-match", "not possible without sky coordinates")
            continue
        out = look_up(book, store, cand, target)
        missing += out.switched_off
        errors += out.errors
        if not out.answered:
            skipped += 1
            if cand.category in IDENTIFIED and not out.switched_off:
                store.update_candidate_body(cand, "catalogue cross-match", "no service answered")
            continue
        checked += 1
        matched += int(out.matched)
        wanted = len(SERVICES_FOR[cand.category])
        store.update_candidate_body(
            cand, "catalogue cross-match", f"{out.answered} of {wanted} catalogues answered; {'match' if out.matched else 'no match'}"
        )
    if missing and not checked:
        raise JbvbsError(
            "Online catalogue lookups are switched off and no earlier answers are stored for this position. To look "
            "it up, open Settings, find “Online catalogue lookups” and tick “Allow online lookups”. The text there "
            "says exactly what is sent."
        )
    if missing:
        messages.append(
            f"{missing} lookup(s) were left out: online lookups are switched off in Settings and no earlier answer is stored."
        )
    if errors and not services.ALLOW_MIRRORS and any("cds.unistra.fr" in e for e in errors):
        messages.append("The CDS services in Strasbourg may be interrupted; cds.unistra.fr shows their current state.")
    progress(1.0, "Catalogue check finished")
    return {
        "checked": checked,
        "matched": matched,
        "skipped": skipped,
        "errors": list(dict.fromkeys(errors)),
        "messages": list(dict.fromkeys(messages)),
    }
