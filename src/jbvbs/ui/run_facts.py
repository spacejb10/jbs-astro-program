"""Facts about runs, modules and sessions, worded the same on the dashboard, the datasets and the analysis page."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..core.models import Run, Session
from ..core.store import Store
from . import format as fmt
from . import theme

COMBINED = "combined"

_LOOKS = {  # status -> icon, name of the colour in theme.py, word
    "completed": ("done", "GOOD", "Completed"),
    "insufficient_data": ("info", "TEXT_DIM", "Not enough data"),
    "failed": ("error", "ERROR", "Failed"),
    "interrupted": ("warning", "WARN", "Interrupted"),
    "cancelled": ("close", "TEXT_DIM", "Cancelled"),
    "running": ("play", "LINK", "Running"),
    "waiting": ("clock", "TEXT_DIM", "Waiting"),
    "not_run": ("clock", "TEXT_FAINT", "Not run"),
}


def look(status: str) -> tuple[str, str, str]:
    """Symbol, colour and word of a run or module state. The word is always shown beside the symbol."""
    icon, color, word = _LOOKS.get(status, ("info", "TEXT_DIM", fmt.run_status(status)))
    return icon, getattr(theme, color), word


def went_wrong(status: str) -> bool:
    return status in ("failed", "interrupted")


def run_counts(store: Store, dataset_id: int) -> dict[int, int]:
    """Candidates linked to each run, every finding counted once.

    A combined run has those of its modules. A finding that was merged into another as a duplicate is left out, as it
    is in the run's own list and on the Candidates page. Run.n_candidates does neither, so adding it up gives more.
    """
    rows = store._con.execute(
        "SELECT l.run, COUNT(DISTINCT c.id) n FROM ("
        " SELECT r.id run, rc.candidate_id cid FROM runs r JOIN run_candidates rc ON rc.run_id=r.id WHERE r.dataset_id=?"
        " UNION ALL"
        " SELECT r.parent_id, rc.candidate_id FROM runs r JOIN run_candidates rc ON rc.run_id=r.id"
        " WHERE r.dataset_id=? AND r.parent_id IS NOT NULL"
        ") l JOIN candidates c ON c.id=l.cid WHERE c.merged_into IS NULL AND c.category<>'image_quality' GROUP BY l.run",
        (dataset_id, dataset_id),
    )
    return {r["run"]: r["n"] for r in rows}


@dataclass(frozen=True, slots=True)
class Analysed:
    """A dataset with at least one analysis that came to an end."""

    dataset_id: int
    name: str
    last: str  # when the latest of them began
    n_exposures: int
    n_candidates: int  # counted as on the Candidates page


def analysed(store: Store) -> list[Analysed]:
    """The latest first."""
    rows = store._con.execute(
        "SELECT d.id, d.name, r.last, (SELECT COUNT(*) FROM exposures e WHERE e.dataset_id=d.id) n,"
        " (SELECT COUNT(*) FROM candidates c WHERE c.dataset_id=d.id AND c.merged_into IS NULL AND c.category<>'image_quality') found"
        " FROM datasets d JOIN (SELECT dataset_id, MAX(started) last, MAX(id) latest FROM runs"
        " WHERE status IN ('completed','insufficient_data') GROUP BY dataset_id) r ON r.dataset_id=d.id ORDER BY r.latest DESC"
    )
    return [Analysed(r["id"], r["name"], r["last"], r["n"], r["found"]) for r in rows]


def top_runs(runs: Sequence[Run]) -> list[Run]:
    """Without the runs that belong to a combined one: those are reached through it."""
    parents = {r.id for r in runs if r.engine == COMBINED}
    return [r for r in runs if r.parent_id not in parents]


def latest_by_module(runs: Sequence[Run]) -> dict[str, Run]:
    """The newest run of each module; ``runs`` are newest first."""
    out: dict[str, Run] = {}
    for r in runs:
        out.setdefault(r.engine, r)
    return out


def done_modules(runs: Sequence[Run]) -> set[str]:
    """Modules with a completed run. A later failed attempt undoes nothing."""
    return {r.engine for r in runs if r.status == "completed"}


def changed_since(exposures: Sequence[Any], history: Sequence[Any], runs: Sequence[Run]) -> tuple[int, int]:
    """(exposures excluded, exposures restored) since the exposures were last searched, so that the results no longer fit them."""
    last = next((r for r in runs if r.engine == COMBINED and r.status == "completed"), None) or next((r for r in runs if r.status == "completed"), None)
    if last is None:
        return 0, 0
    first: dict[str, str] = {}  # the first change after the search says how each exposure was during it
    for h in reversed([h for h in history if h.when > last.started and h.action in ("exposure excluded", "exposure restored")]):
        first.setdefault(h.detail, h.action)
    out = back = 0
    for e in exposures:
        before = next((a for d, a in first.items() if d == e.path or d.startswith(e.path + " ")), None)
        out += before == "exposure excluded" and e.excluded
        back += before == "exposure restored" and not e.excluded
    return out, back


def when(iso: str | None) -> str:
    """ "26 Dec 2026, 20:14 UTC" """
    t = fmt.parse_time(iso)
    return f"{fmt.date(iso)}, {t:%H:%M} UTC" if t else fmt.NOT_RECORDED


def took(run: Run) -> str:
    a, b = fmt.parse_time(run.started), fmt.parse_time(run.finished)
    if a is None or b is None:
        return ""
    seconds = (b - a).total_seconds()
    return fmt.duration(seconds) if seconds >= 1 else "less than 1 s"


def found_text(run: Run, counts: dict[int, int]) -> str:
    """What stands at the end of a run's line: its candidates, or how it ended."""
    if run.status != "completed":
        return look(run.status)[2]
    n = counts.get(run.id, 0)
    return fmt.count(n, "candidate") if n else "No candidates"


_CODE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit)\b")


def plain_error(text: str | None) -> tuple[str, str]:
    """What the user reads, and the technical text for a tooltip when it is a message meant for programmers."""
    if not text:
        return "", ""
    if text.startswith("This module could not be loaded"):
        return "This module could not be loaded. The details are in the log file.", text
    if _CODE.match(text):
        return "Something unexpected went wrong in this module. The details are in the log file.", text
    return text, ""


def session_name(s: Session) -> str:
    """The name the user gave, or when it really began.

    The importer names a session after the middle of its first exposure, which looks like a wrong start time.
    """
    if s.start and re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d UTC", s.name):
        return when(s.start)
    return s.name


def group_by_prefix(names: Sequence[str]) -> list[tuple[str, list[tuple[int, str]]]]:
    """Say a shared beginning or ending once: [(heading, [(position, rest of the name)])], ungrouped names first.

    "Field A: stars tested" and "Field A: hours observed" share "Field A", and so do "Hot pixels (Camera B)" and
    "Dead pixels (Camera B)".
    """
    found: dict[str, list[tuple[int, str]]] = {}
    for i, name in enumerate(names):
        head, colon, rest = name.partition(": ")
        inside = re.fullmatch(r"(.+) \((.+)\)", name)
        if colon and rest:
            found.setdefault(head, []).append((i, rest[0].upper() + rest[1:]))
        elif inside:
            found.setdefault(inside[2], []).append((i, inside[1]))
        else:
            found.setdefault("", []).append((i, name))
    alone = [(i, names[i]) for head, items in found.items() if head and len(items) == 1 for i, _ in items]
    first = sorted(found.pop("", []) + alone)
    groups = [(head, items) for head, items in found.items() if len(items) > 1]
    return ([("", first)] if first else []) + groups
