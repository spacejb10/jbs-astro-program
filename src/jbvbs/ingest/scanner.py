"""Find FITS and XISF files and raw photos, index them in the database and sort new exposures into observing sessions."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field

from ..core.errors import Cancelled, FitsReadError
from ..core.models import Exposure
from ..core.settings import Settings
from ..core.store import Store
from .headers import datetime_to_jd, jd_to_datetime, parse_datetime
from .raw import COMPUTER_ZONE, is_raw_name
from .reader import is_image_name, read_exposure

log = logging.getLogger("jbvbs.ingest")

_BATCH = 40  # rows per database write: few enough to lose little in a crash, enough to be quick
UNDATED = "Undated"


@dataclass(slots=True)
class ImportSummary:
    added: int = 0
    duplicates: int = 0
    relinked: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)  # (path, reason)
    warnings: list[str] = field(default_factory=list)
    files: set[str] = field(default_factory=set)  # everything that was looked at, spelled as os.path.normcase does


def find_files(paths: Sequence[str], recursive: bool, failed: list[tuple[str, str]]) -> Iterator[str]:
    """Absolute paths of FITS and XISF files and raw photos, each once. Unreadable folders and wrong file types go in ``failed``."""
    seen: set[str] = set()

    def fresh(path: str) -> bool:
        key = os.path.normcase(path)
        if key in seen:
            return False
        seen.add(key)
        return True

    for given in paths:
        path = os.path.abspath(given)
        if os.path.isdir(path):
            walker = os.walk(
                path, onerror=lambda e: failed.append((str(e.filename), "This folder cannot be opened."))
            )
            for folder, subfolders, names in walker:
                subfolders.sort()
                for name in sorted(names):
                    full = os.path.join(folder, name)
                    # "._name" files are macOS leftovers on shared drives, not images.
                    if is_image_name(name) and not name.startswith("._") and fresh(full):
                        yield full
                if not recursive:
                    break
        elif not os.path.exists(path):
            failed.append((path, "File or folder not found."))
        elif not is_image_name(path):
            failed.append((path, "Neither a FITS file (.fit, .fits, .fts, optionally .gz or .fz), nor an XISF file (.xisf), nor a raw photo (.cr2, .cr3, .nef, .arw, .dng and others)."))
        elif fresh(path):
            yield path


def _time_of(e: Exposure) -> float | None:
    """Best time for grouping. The start is good enough here when mid-exposure is unknown."""
    if e.jd_utc_mid is not None:
        return e.jd_utc_mid
    when, has_time = parse_datetime(e.date_obs)
    return datetime_to_jd(when) if when is not None and has_time else None


def group_by_gap(times: Sequence[float], gap_hours: float) -> list[list[int]]:
    """Indices of ``times`` in runs whose neighbours are at most ``gap_hours`` apart."""
    order = sorted(range(len(times)), key=lambda i: times[i])
    out: list[list[int]] = []
    for i in order:
        if out and (times[i] - times[out[-1][-1]]) * 24 <= gap_hours:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def assign_sessions(store: Store, dataset_id: int, new_content_ids: set[str], gap_hours: float) -> None:
    """Place newly imported exposures only. Exposures already in the dataset are never moved.

    A run of new exposures joins an existing session when it lies within the gap of one of that session's
    exposures (more files from the same night); otherwise it gets a session of its own.
    """
    everything = store.exposures(dataset_id)
    new = [
        e for e in everything if e.content_id in new_content_ids and e.session_id is None and e.id is not None
    ]
    placed = [
        (t, e.session_id) for e in everything if e.session_id is not None and (t := _time_of(e)) is not None
    ]
    dated = [(t, e) for e in new if (t := _time_of(e)) is not None]
    for run in group_by_gap([t for t, _ in dated], gap_hours):
        members = [dated[i] for i in run]
        distance, session = min(
            ((abs(t - when), sid) for t, _ in members for when, sid in placed), default=(float("inf"), None)
        )
        if session is None or distance * 24 > gap_hours:
            session = store.create_session(dataset_id, f"{jd_to_datetime(members[0][0]):%Y-%m-%d %H:%M} UTC")
        store.assign_session([e.id for _, e in members if e.id is not None], session)
    undated = [e.id for e in new if e.id is not None and _time_of(e) is None]
    if undated:
        existing = next((s.id for s in store.sessions(dataset_id) if s.name == UNDATED), None)
        store.assign_session(undated, existing or store.create_session(dataset_id, UNDATED))


def _summarise(e: Exposure, counts: dict[str, int]) -> None:
    if e.is_stack:
        _count(counts, "look like stacked images, which are unsuitable for time-series analysis")
    if e.jd_utc_mid is None:
        _count(counts, "have no usable mid-exposure time and cannot take part in time-series analysis")
    elif COMPUTER_ZONE in (e.time_source or ""):
        _count(counts, "do not say which time zone the camera's clock was set to; this computer's time zone was used, so check the times")
    if not e.is_light:
        _count(counts, "are calibration frames (dark, flat or bias); nothing is searched for in them")
    if e.image_type == "unknown":
        _count(counts, "do not say what type of frame they are and are treated as light frames")


def _count(counts: dict[str, int], what: str) -> None:
    counts[what] = counts.get(what, 0) + 1


def _as_kind(e: Exposure, kind: str) -> None:
    """The user says what these frames are. Files that say it themselves are believed, so a wrong folder does no harm."""
    unsaid = e.image_type == "unknown" or (e.image_type == "light" and is_raw_name(e.path))  # a camera never says it
    if unsaid:
        e.image_type = kind
    elif e.image_type == "light":
        raise FitsReadError(f"The file says it is a light frame, so it was not used as a {kind} frame.")


def import_paths(
    store: Store,
    dataset_id: int,
    paths: Sequence[str],
    recursive: bool,
    settings: Settings,
    progress: Callable[[float, str], None],
    cancelled: Callable[[], bool],
    kind: str | None = None,
    skip: Collection[str] = (),
) -> ImportSummary:
    """Index exposures. One bad file never stops the import, and a cancelled import keeps what it has read.

    ``kind``: these are calibration frames of this kind. They are not sorted into sessions, because they are often taken
    on another day. ``skip``: files (as in ``ImportSummary.files``) dealt with already.
    """
    out = ImportSummary()
    progress(0.0, "Looking for exposures")
    files: list[str] = []
    for path in find_files(paths, recursive, out.failed):
        if os.path.normcase(path) in skip:
            continue
        out.files.add(os.path.normcase(path))
        files.append(path)
        if len(files) % 200 == 0:
            progress(0.0, f"Found {len(files)} files")
    if not files and skip:
        return out
    if not files:
        out.warnings.append("No FITS files, XISF files or raw photos were found.")
        return out

    known = {os.path.normcase(p): (p, stamp) for p, stamp in store.known_files(dataset_id).items()}
    before = {e.content_id for e in store.exposures(dataset_id)} if known else set()
    pending: list[Exposure] = []
    new_ids: set[str] = set()
    changed: list[str] = []
    retyped: list[str] = []
    counts: dict[str, int] = {}

    def flush() -> None:
        if pending:
            result = store.add_exposures(dataset_id, pending)
            out.added += result.added
            out.duplicates += result.duplicates
            out.relinked += result.relinked
            pending.clear()

    try:
        for i, path in enumerate(files):
            if cancelled():
                raise Cancelled("Cancelled by the user.")
            progress(i / len(files), f"Reading {os.path.basename(path)} ({i + 1} of {len(files)})")
            previous = known.get(os.path.normcase(path))
            try:
                if previous is not None:
                    stat = os.stat(path)
                    if (stat.st_size, stat.st_mtime_ns) == previous[1]:
                        out.duplicates += 1
                        retyped.append(previous[0])
                        continue
                exposure = read_exposure(path)
                if kind:
                    _as_kind(exposure, kind)
            except FitsReadError as exc:
                out.failed.append((path, str(exc)))
                continue
            except OSError as exc:
                out.failed.append((path, exc.strerror or str(exc)))
                continue
            except MemoryError:
                raise
            except Exception as exc:  # an unforeseen header must not stop the other files
                log.exception("import of %s failed", path)
                out.failed.append((path, f"Unexpected problem: {type(exc).__name__}: {exc}"))
                continue
            if previous is not None:
                exposure.path = previous[0]  # keep the spelling already stored
                changed.append(previous[0])
            _summarise(exposure, counts)
            new_ids.add(exposure.content_id)
            pending.append(exposure)
            if len(pending) >= _BATCH:
                flush()
    finally:
        # Also on cancellation or a crash of one step: rows already read are worth keeping.
        flush()
        if new_ids:
            _retire_changed(store, dataset_id, changed, new_ids, out)
            if kind is None:
                assign_sessions(store, dataset_id, new_ids - before, settings.session_gap_hours)
        if kind and retyped:
            _retype(store, dataset_id, set(retyped), kind, out)
    out.warnings += [f"{n} of the files read {what}." for what, n in counts.items()]
    progress(1.0, "Import finished")
    return out


def _retype(store: Store, dataset_id: int, names: set[str], kind: str, out: ImportSummary) -> None:
    """Files that were imported earlier as ordinary exposures, and are now said to be calibration frames."""
    ids = []
    for e in store.exposures(dataset_id):
        if e.path not in names:
            continue
        before = e.image_type
        try:
            _as_kind(e, kind)
        except FitsReadError as exc:
            out.failed.append((e.path, str(exc)))
            continue
        if e.image_type != before and e.id is not None:
            ids.append(e.id)
    store.set_image_type(ids, kind)


def _retire_changed(
    store: Store, dataset_id: int, changed: list[str], new_ids: set[str], out: ImportSummary
) -> None:
    """A file rewritten on disk has a new content id. Its old entry describes pixels that no longer exist, so
    it is excluded (not deleted: earlier findings may refer to it)."""
    if not changed:
        return
    names = set(changed)
    stale = [
        e.id
        for e in store.exposures(dataset_id)
        if e.path in names and e.content_id not in new_ids and not e.excluded and e.id is not None
    ]
    if stale:
        store.set_excluded(stale, True, "The file was changed on disk after it was imported.")
        out.warnings.append(
            f"{len(stale)} files have changed since they were first imported. The new versions were added and the "
            "old entries excluded."
        )
