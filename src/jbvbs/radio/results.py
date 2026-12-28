"""Results as CSV, and the user's answers about their recordings. The exact place is left out unless the user wants it in."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..reporting.text import csv_comment, csv_value
from .recording import EPOCH, KINDS, Facts, Recording


def utc(jd: float) -> str:
    t = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=jd - EPOCH)
    return f"{t:%Y-%m-%dT%H:%M:%S}.{t.microsecond // 1000:03d}Z"


def table(r: Recording, title: str, columns: Sequence[str], rows: Iterable[Sequence[Any]], notes: Sequence[str] = (), with_place: bool = False) -> str:
    f, out = r.facts, io.StringIO()
    about = [title, f"File: {r.name} ({r.form})", f"Kind: {KINDS.get(f.kind, 'not stated')}", f"Beginning: {utc(f.start) if f.start is not None else 'not known'}"]
    place = None
    if f.centre is not None:
        about.append(f"Frequency: {f.centre / 1e6:.6f} MHz")
    if f.rate:
        about.append(f"Samples a second: {f.rate:g}")
    if f.place is not None:
        place = f"Place: {f.place[0]:.4f}, {f.place[1]:.4f}" if with_place else "Place: known, left out"
        about.append(place)
    for line in [*about, *notes]:
        text = " ".join(str(line).split())
        out.write(("# " + text if line == place else csv_comment(text)) + "\n")  # the place is two numbers, and a minus belongs to them
    w = csv.writer(out, lineterminator="\n")
    w.writerow(columns)
    for row in rows:
        w.writerow([f"{v:.6g}" if isinstance(v, float) else csv_value(v) for v in row])
    return out.getvalue()


# ---- the answers, kept in the application's own folder and never in the recording --------------------------------
def _book() -> Path:
    from . import online

    return online.folder() / "answers.json"


def _key(r: Recording) -> str:
    stat = r.path.stat()
    return f"{r.path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"


def remember(r: Recording) -> None:
    from . import online

    book = _all()
    book.pop(_key(r), None)
    book[_key(r)] = asdict(r.facts)
    online.write(_book(), json.dumps(dict(list(book.items())[-200:])).encode())


def recall(r: Recording) -> bool:
    """Puts back what the user said about this file earlier."""
    old = _all().get(_key(r))
    if not isinstance(old, dict):
        return False
    known = {f.name for f in fields(Facts)}
    v = {k: tuple(x) if isinstance(x, list) else x for k, x in old.items() if k in known}
    r.facts = Facts(**v)
    return True


def _all() -> dict[str, Any]:
    try:
        d = json.loads(_book().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}
