"""The user's Messier collection: a small copy of one picture for each object, and when it was taken.

The pictures the user chose are only read. Kept are copies made by the application, in its own data folder.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from ..core import paths
from ..core.errors import JbvbsError

log = logging.getLogger("jbvbs.collection")
_lock = threading.Lock()


@dataclass(frozen=True, slots=True)
class Entry:
    file: str  # of the copy, inside the folder of the collection
    source: str = ""  # only the name of the user's file
    taken: str = ""  # YYYY-MM-DD, empty when it is not known
    added: str = ""

    @property
    def path(self) -> Path:
        return paths.collection_dir() / self.file


def _index() -> Path:
    return paths.collection_dir() / "collection.json"


def _from_names() -> dict[int, Entry]:
    """What the names of the copies still tell when the list itself cannot be read."""
    out = {}
    for f in sorted(paths.collection_dir().glob("M*.jpg"), key=lambda f: f.stat().st_mtime):
        if m := re.fullmatch(r"M(\d{3})-\d+\.jpg", f.name):
            out[int(m[1])] = Entry(f.name)
    return out


def load() -> dict[int, Entry]:
    try:
        rows = json.loads(_index().read_text("utf-8"))
        found = {int(n): Entry(**{k: str(v) for k, v in row.items()}) for n, row in rows.items()}
    except FileNotFoundError:
        found = _from_names()
    except (ValueError, TypeError, AttributeError):
        log.exception("The list of the Messier collection is damaged. It is made again from the pictures")
        found = _from_names()
    except OSError as exc:
        raise JbvbsError(f"Your collection could not be read. {exc.strerror}") from exc
    return {n: e for n, e in sorted(found.items()) if e.path.is_file()}


def _write(entries: dict[int, Entry]) -> None:
    tmp = _index().with_suffix(".part")
    tmp.write_text(json.dumps({str(n): asdict(e) for n, e in sorted(entries.items())}, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(_index())


def _change(number: int, entry: Entry | None) -> None:
    """The list is written first and the old copy removed last, so that a crash never loses a picture."""
    entries = load()
    old = entries.pop(number, None)
    if entry is not None:
        entries[number] = entry
    _write(entries)
    if old is not None and (entry is None or old.file != entry.file):
        old.path.unlink(missing_ok=True)


def put(number: int, jpeg: bytes, source: str, taken: date | None) -> Entry:
    """Add a picture, or put it in the place of the earlier one."""
    try:
        with _lock:
            n = 1
            while (paths.collection_dir() / f"M{number:03d}-{n}.jpg").exists():
                n += 1
            e = Entry(f"M{number:03d}-{n}.jpg", source, taken.isoformat() if taken else "", date.today().isoformat())
            tmp = e.path.with_suffix(".part")
            tmp.write_bytes(jpeg)
            tmp.replace(e.path)
            _change(number, e)
            return e
    except OSError as exc:
        raise JbvbsError(f"The picture could not be stored in your collection. {exc.strerror}") from exc


def set_date(number: int, taken: date | None) -> None:
    with _lock:
        old = load().get(number)
        if old is not None:
            _change(number, Entry(old.file, old.source, taken.isoformat() if taken else "", old.added))


def remove(number: int) -> None:
    with _lock:
        _change(number, None)
