"""Export chosen candidates: a zip of CSV tables, or one JSON file."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from ..core import privacy
from ..core.errors import JbvbsError
from ..core.models import Candidate, HistoryEntry
from ..core.store import json_safe, now
from . import identity as idn
from . import tables as tb
from .text import NOT_VALIDATED, STAMP, UNVERIFIED, atomic, csv_text

FORMATS = {"csv": ".zip", "json": ".json"}


def export_candidates(
    candidates: Sequence[Candidate],
    path: Path | str,
    fmt: str,
    *,
    files: Mapping[int, str] | None = None,
    history: Mapping[int, Sequence[HistoryEntry]] | None = None,
) -> Path:
    """``files`` maps exposure ids to files, of which only the names are written; ``history`` maps candidate ids to their log.

    An existing file is replaced: whoever calls this has asked the user.
    """
    path = Path(path)
    files, history = files or {}, history or {}
    if fmt not in FORMATS:
        raise JbvbsError(f"Candidates cannot be exported as {fmt!r}.")
    if not candidates:
        raise JbvbsError("No candidate is selected.")
    if fmt == "json":
        used = {s.exposure_id for c in candidates for s in c.sightings}
        body = {
            "software": STAMP,
            "exported_utc": now(),
            "statements": [UNVERIFIED, NOT_VALIDATED],
            "conventions": {
                "pixels": "raw pixels of the original file, 0-based, integers at pixel centres, row 0 stored first",
                "jd_utc_mid": "Julian date, UTC, mid-exposure",
                "null": "missing value",
            },
            "exposures": {str(i): files[i] for i in sorted(used) if i in files},
            "candidates": [
                {**asdict(c), "history": [asdict(h) for h in history.get(c.id or -1, ())]} for c in candidates
            ],
        }
        with atomic(path) as tmp:
            tmp.write_text(json.dumps(privacy.clean_all(json_safe(body)), indent=2, ensure_ascii=False), encoding="utf-8")
        return path
    uids = {c.id: c.uid or "" for c in candidates if c.id is not None}
    entries = [h for c in candidates for h in history.get(c.id or -1, ())]
    parts = {
        "candidates": tb.candidates(candidates, files),
        "measurements": tb.measurements(candidates),
        "sightings": tb.sightings(candidates, files),
        "evidence": tb.statements(candidates),
        "catalogue_matches": idn.match_rows(candidates),
        "transit_predictions": idn.transit_rows(candidates),
        "ordinary_causes": idn.check_rows(candidates),
        "history": tb.history(entries, uids),
    }
    with atomic(path) as tmp, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        add_tables(z, parts, [f"Candidates exported by {STAMP} at {now()}", UNVERIFIED, NOT_VALIDATED])
    return path


def add_tables(z: zipfile.ZipFile, parts: Mapping[str, tb.Rows], notes: Sequence[str], exact: bool = False) -> list[str]:
    """Add each table that has rows as <name>.csv and return the names written. Folders are cut from every text unless ``exact``."""
    out = []
    for name, (cols, rows) in parts.items():
        data = list(rows) if exact else [privacy.clean_row(cols, r) for r in rows]
        if not data:
            continue
        with z.open(f"{name}.csv", "w", force_zip64=True) as raw, io.TextIOWrapper(raw, "utf-8-sig", newline="") as f:
            f.write(csv_text(cols, data, notes if exact else [privacy.clean(n) for n in notes]))
        out.append(f"{name}.csv")
    return out
