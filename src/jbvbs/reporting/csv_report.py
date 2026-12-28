"""The complete tables of a report as CSV files inside one zip file."""

from __future__ import annotations

import zipfile
from pathlib import Path

from ..core import privacy
from ..core.models import Status
from . import content as ct
from . import curves as cv
from . import identity as idn
from . import lightcurves as lx
from . import tables as tb
from . import text as tx
from .candidates import add_tables

ROUNDED = (
    "- The observing site is rounded to 0.1 degrees and its elevation is left out. Files are named without their folders.",
    "- The exact positions and times of satellites and other things near the Earth are included. An expert could work out the site from them.",
    "- Airmass is left out of the light curves, and BJD is rounded to 6 decimals (0.09 s), because the site could be worked out from them.",
)
EXACT = (
    "- DO NOT SHARE: this file holds your exact observing site and the full paths of your files, because you asked for them.",
)


def write(d: ct.Data, path: Path) -> None:
    uids = {c.id: c.uid or "" for c in d.candidates if c.id is not None}
    sessions = {s.id: s.name for s in d.sessions}
    parts: dict[str, tb.Rows] = {
        "exposures": tb.exposures(d.exposures, sessions, d.exact),
        "sessions": tb.session_rows(d.sessions),
        "runs": tb.runs(d.runs),
        "run_parameters": tb.run_parameters(d.runs),
        "run_results": tb.run_results(d.runs),
        "run_messages": tb.run_messages(d.runs),
        "candidates": tb.candidates(d.candidates, d.paths),
        "candidate_measurements": tb.measurements(d.candidates),
        "candidate_sightings": tb.sightings(d.candidates, d.paths, d.exact),
        "candidate_statements": tb.statements(d.candidates),
        "candidate_catalogue_matches": idn.match_rows(d.candidates),
        "candidate_transit_predictions": idn.transit_rows(d.candidates),
        "candidate_ordinary_causes": idn.check_rows(d.candidates),
        "lightcurves": (lx.columns(d.exact), (r for lc in d.curves for r in lx.rows(lc, d.names, d.exact))),
        "lightcurve_periods": tb.periods(d.curves),
        "lightcurve_models": tb.model_points(d.curves),
        "history": tb.history(d.history, uids),
    }
    for r in d.runs:
        for name, records in r.tables.items():
            parts[tx.safe_filename(f"table_run{r.id}_{r.engine}_{name}")] = tb.records(records)
    notes = [
        f"Dataset: {d.dataset.name}. {d.scope}. Exported by {tx.STAMP} at {d.created}",
        tx.UNVERIFIED,
        tx.NOT_VALIDATED,
    ]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        written = add_tables(z, parts, notes, d.exact)
        z.writestr("README.txt", readme(d, written).encode("utf-8-sig"))


def readme(d: ct.Data, written: list[str]) -> str:
    dismissed = sum(c.status == Status.DISMISSED for c in d.candidates)
    lines = [
        f"{d.dataset.name}: investigation report",
        f"{d.scope}",
        f"Exported by {tx.STAMP} at {d.created}",
        "",
        tx.UNVERIFIED,
        tx.NOT_VALIDATED,
        "" if d.exposures else f"\r\n{tx.NO_DATA}\r\n",
        f"Exposures: {len(d.exposures)}. Candidates: {len(d.candidates)}, of which {dismissed} dismissed.",
        "",
        "Conventions",
        "- Column names give the unit and the time system in square brackets.",
        "- An empty field is a missing value. It is never zero and never estimated.",
        "- Lines at the top of each table that start with # describe it.",
        "- Text that a spreadsheet could run as a formula is given a leading apostrophe.",
        "- Pixel positions are raw pixels of the original file, 0-based, with whole numbers at pixel centres.",
        f"- Times are {cv.TIME_LABELS[cv.JD]} unless the column says otherwise.",
        "",
        "Origin of values",
        *(f"- {tx.PROVENANCE_LABELS[k]}: {v}" for k, v in tx.PROVENANCE_MEANING.items()),
        "",
        "Tables in this file (empty ones are left out)",
        *([f"- {w}" for w in written] or ["- none"]),
        "",
        "Privacy",
        *(EXACT if d.exact else ROUNDED),
    ]
    text = "\r\n".join(lines) + "\r\n"
    return text if d.exact else privacy.clean(text)
