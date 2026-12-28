"""What the catalogues say about a candidate, in words: one text for the screen, the reports and the exports.

Two assessments are kept apart everywhere: which known object lies at this position, and what the user's own
measurements show. The first never strengthens the second.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ..core.models import Candidate, Category
from . import text as tx

IDENTIFIED = (Category.VARIABLE_STAR, Category.TRANSIT)
NOT_ASKED = "The catalogues have not been asked about this star."
SEPARATE = (
    "Two separate questions. A catalogue entry does not show that the change in your data is real, and strong data do "
    "not show which star it is."
)
SERVICES = {"gaia_dr3": "Gaia DR3", "vsx": "AAVSO Variable Star Index", "simbad": "SIMBAD", "exoplanets": "NASA Exoplanet Archive"}
RESULTS = {"possible": "Could explain it", "unlikely": "Unlikely", "not_tested": "Cannot tell"}
_ORDER = {"possible": 0, "not_tested": 1, "unlikely": 2}
VERDICTS = {
    "consistent": "Consistent with the predicted transit",
    "inconsistent": "Does not agree with the predicted transit",
    "insufficient_coverage": "Too little of the predicted transit was observed",
    "uncertain_ephemeris": "The times cannot be compared",
    "not_predicted": "No transit was predicted during your exposures",
    "no_ephemeris": "No usable transit times are published",
    "not_transiting": "This planet is not known to transit",
}

Facts = list[tuple[str, str]]


def identity(c: Candidate) -> dict[str, Any] | None:
    found = c.extra.get("identity")
    return found if isinstance(found, dict) and found.get("class") else None


def class_label(c: Candidate) -> str:
    """The class in the words of the catalogue rules, or "" for findings that are not identified."""
    if (i := identity(c)) is not None:
        from ..catalogues.identity import LABELS

        return LABELS.get(i["class"], str(i["class"]).replace("_", " ").capitalize())
    return "Not looked up" if c.category in IDENTIFIED else ""


def overview(i: dict[str, Any]) -> Facts:
    place, names = i.get("position") or {}, [str(n) for n in i.get("names") or []]
    rows: Facts = []
    if i.get("star"):
        rows.append(("Star in the catalogues", str(i["star"])))
    if names:
        rows.append(("Also called", ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")))
    if i.get("gaia"):
        rows.append(("Gaia DR3 number", str(i["gaia"])))
    if not tx.missing(place.get("ra")) and not tx.missing(place.get("dec")):
        error = place.get("error_arcsec")
        size = "uncertainty not known" if tx.missing(error) else f"± {error:.2g} arcsec"
        rows.append(("Position searched (calculated)", f"RA {place['ra']:.5f}°, Dec {place['dec']:+.5f}°, {size}"))
    if place.get("note"):
        rows.append(("About the position", str(place["note"])))
    if i.get("answered"):
        rows.append(("Catalogues that answered", ", ".join(SERVICES.get(k, k) for k in i["answered"])))
    for m in i.get("missing") or []:
        rows.append(("No answer from", f"{m.get('service')}: {m.get('why')}"))
    rows.append(("Compared on", f"{tx.date_time(i.get('checked'))} UTC"))
    return rows


def match_title(m: dict[str, Any]) -> str:
    return f"{m.get('name') or m.get('identifier') or 'Unnamed entry'}, from {m.get('service')}"


def match_facts(m: dict[str, Any]) -> Facts:
    sep = m.get("separation")
    rows: Facts = [
        ("Match", "Fits this position well" if m.get("reliable") else "Doubtful"),
        ("Distance", tx.NOT_RECORDED if tx.missing(sep) else f"{sep:.2f} arcsec from your measured position"),
    ]
    if m.get("doubts"):
        rows.append(("Why it is doubtful", " ".join(m["doubts"])))
    kind = " ".join(str(x) for x in (m.get("type"), f"({m['type_text']})" if m.get("type_text") else "") if x)
    if kind:
        rows.append(("Type", kind))
    if not tx.missing(m.get("period_d")):
        rows.append(("Published period", f"{tx.number(m['period_d'], 9)} days"))
    rows += [(str(a), str(b)) for a, b in m.get("facts") or []]
    rows.append(("Looked up", f"{tx.date_time(m.get('fetched'))} UTC"))
    return rows


def _with(value: float | None, error: float | None, scale: float, unit: str, places: int = 1) -> str:
    if tx.missing(value):
        return tx.NOT_RECORDED
    size = "uncertainty not known" if tx.missing(error) else f"± {error * scale:.{places}f}"  # type: ignore[operator]
    return f"{value * scale:.{places}f} {unit}, {size}" if tx.missing(error) else f"{value * scale:.{places}f} {size} {unit}"  # type: ignore[operator]


def transit_title(t: dict[str, Any]) -> str:
    return f"{t.get('planet')}: {VERDICTS.get(t.get('verdict', ''), t.get('verdict'))}"


def transit_facts(t: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(quantity, published, measured by the user)."""
    seen = t.get("observed") or {}
    rows = [("Middle (UTC)", f"{tx.date_time(tx.jd_to_iso(t.get('mid_jd_utc')) or None)} "
             + ("(uncertainty not published)" if tx.missing(t.get("sigma_d")) else f"± {t['sigma_d'] * 1440:.1f} min"), _own_middle(t)),
            ("Duration", _with(t.get("duration_d"), t.get("duration_err_d"), 24, "h", 2), _with(seen.get("duration_d"), seen.get("duration_err_d"), 24, "h", 2)),
            ("Depth", _with(t.get("depth"), t.get("depth_err"), 1000, "parts per thousand"),
             _with(seen.get("depth"), seen.get("depth_err"), 1000, "parts per thousand"))]  # fmt: skip
    return [r for r in rows if not tx.missing(t.get("mid_jd_utc")) or r[0] != "Middle (UTC)"]


def _own_middle(t: dict[str, Any]) -> str:
    diff = t.get("timing_diff_d")
    if tx.missing(diff) or tx.missing(t.get("mid_jd_utc")):
        return tx.NOT_MEASURED
    way = "later" if diff > 0 else "earlier"  # type: ignore[operator]
    size = "uncertainty not known" if tx.missing(t.get("timing_diff_err_d")) else f"± {t['timing_diff_err_d'] * 1440:.1f} min"
    return f"{abs(diff) * 1440:.1f} min {way} than predicted, {size}"  # type: ignore[arg-type, operator]


def transit_notes(t: dict[str, Any]) -> Facts:
    rows: Facts = []
    if not tx.missing(t.get("coverage")):
        text = f"{100 * t['coverage']:.0f} % of the predicted window, {t.get('n_in') or 0} measurements inside it"
        if not tx.missing(t.get("before_h")) and not tx.missing(t.get("after_h")):
            text += f"; {t['before_h']:.1f} h measured before and {t['after_h']:.1f} h after"
        rows.append(("Your coverage", text))
    if not tx.missing(t.get("period_d")):
        text = f"{tx.number(t['period_d'], 9)} days"
        if not tx.missing(t.get("epochs")):
            text += f", {abs(int(t['epochs'])):,} orbits from the published transit to your night"
        rows.append(("Published period", text))
    if t.get("reference"):
        rows.append(("Reference", str(t["reference"])))
    return rows


def checks(c: Candidate) -> list[tuple[str, str, str]]:
    """(cause, result, why), with causes that could explain the finding first."""
    found = [x for x in c.extra.get("checks") or [] if isinstance(x, dict) and x.get("cause")]
    found.sort(key=lambda x: _ORDER.get(x.get("result", ""), 1))
    return [(str(x["cause"]), RESULTS.get(x.get("result", ""), str(x.get("result"))), str(x.get("why") or "")) for x in found]


# ---- tables for the CSV exports ----------------------------------------------------------------
def match_rows(items: Iterable[Candidate]) -> tuple[Sequence[str], Iterable[Sequence[Any]]]:
    cols = ("candidate", "identity_class", "catalogue", "name", "identifier", "separation [arcsec]", "reliable_match", "doubts", "type",
            "period [d]", "looked_up [UTC]", "link")  # fmt: skip
    return cols, (
        [c.uid, class_label(c), m.get("service"), m.get("name"), m.get("identifier"), m.get("separation"), m.get("reliable"),
         " ".join(m.get("doubts") or []), m.get("type"), m.get("period_d"), m.get("fetched"), m.get("url")]
        for c in items for m in (identity(c) or {}).get("matches") or []
    )  # fmt: skip


def transit_rows(items: Iterable[Candidate]) -> tuple[Sequence[str], Iterable[Sequence[Any]]]:
    keys = {
        "planet": "planet", "verdict": "verdict", "mid_bjd_tdb": "predicted_middle [d, BJD TDB]", "mid_jd_utc": "predicted_middle [d, JD UTC]",
        "sigma_d": "prediction_error [d, 1 sigma]", "duration_d": "published_duration [d]", "duration_err_d": "published_duration_error [d]",
        "depth": "published_depth [fraction]", "depth_err": "published_depth_error [fraction]", "period_d": "published_period [d]",
        "epochs": "orbits_since_published_transit", "timing_diff_d": "observed_minus_predicted [d]",
        "timing_diff_err_d": "observed_minus_predicted_error [d]", "coverage": "window_covered [fraction]", "n_in": "measurements_in_window",
        "before_h": "measured_before [h]", "after_h": "measured_after [h]", "reference": "reference", "reference_url": "reference_link",
    }  # fmt: skip
    return ("candidate", *keys.values()), (
        [c.uid, *(t.get(k) for k in keys)] for c in items for t in (identity(c) or {}).get("transits") or []
    )


def check_rows(items: Iterable[Candidate]) -> tuple[Sequence[str], Iterable[Sequence[Any]]]:
    return ("candidate", "ordinary_cause", "result", "why"), ([c.uid, *r] for c in items for r in checks(c))
