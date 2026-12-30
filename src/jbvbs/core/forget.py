"""Remove datasets; or delete the user's name, the observing place, recently opened files and everything that can be fetched or calculated again.

With the second, results stay: datasets, analyses, candidates, light curves, notes, reports and exports. The user's own exposures and recordings are never touched.
Backups stay too, because they are the only other copy of the results; they hold what was known when they were made.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

from . import paths
from .settings import Settings
from .store import Store

# Fetched from public services or calculated, so they come back when needed.
AGAIN = ("cache", "solar", "catalogues", "deep sky/answers.sqlite3")
RADIO_ANSWERS = "answers.json"  # what the user said about recordings: kept, without the place
RECENT = ("deepsky.recent", "radio.recent", "reports.folder")


def _empty(folder: Path, but: str = "") -> list[str]:
    """Delete what is inside one folder of the application. A link is removed, never followed. Returns what stayed."""
    kept = []
    for item in folder.iterdir() if folder.is_dir() else ():
        if item.name == but:
            continue
        try:
            shutil.rmtree(item) if item.is_dir() and not item.is_symlink() and not item.is_junction() else item.unlink()
        except OSError as exc:
            kept.append(f"{item.name}: {exc.strerror}")
    return kept


def _radio_places(file: Path) -> list[str]:
    try:
        book = json.loads(file.read_text(encoding="utf-8"))
        for facts in book.values():
            facts["place"] = None
        file.write_text(json.dumps(book), encoding="utf-8")
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError, TypeError):  # unreadable: it cannot be cleaned, and may hold a place
        try:
            file.unlink()
        except OSError as exc:
            return [f"{file.name}: {exc.strerror}"]
    return []


def datasets(store: Store, ids: Iterable[int]) -> list[str]:
    """Remove datasets with all their results, and the files the application made for them. Returns what could not be deleted."""
    kept: list[str] = []
    for run in store.delete_datasets(ids):
        folder = paths.runs_dir() / f"run{run:06d}"
        if folder.is_dir():
            kept += _empty(folder)
            with suppress(OSError):  # only when something inside stayed, which is reported
                folder.rmdir()
    if not store.datasets():
        kept += _empty(paths.home() / "cache")  # measurements of exposures that are no longer listed
    with suppress(sqlite3.OperationalError):  # somebody is reading; the room is used again later
        store.shrink()
    return kept


def everything(store: Store, cfg: Settings) -> list[str]:
    """Returns what could not be deleted. `cfg` is the running application's own settings object."""
    cfg.user_name, cfg.site_lat_deg, cfg.site_lon_deg, cfg.site_elev_m = "", None, None, None
    cfg.ui = {k: v for k, v in cfg.ui.items() if k not in RECENT}
    cfg.save()
    kept: list[str] = []
    for name in AGAIN:
        p = paths.home() / name
        if p.is_file():
            try:
                p.unlink()
            except OSError as exc:
                kept.append(f"{p.name}: {exc.strerror}")
        else:
            kept += _empty(p)
    radio = paths.home() / "radio"
    kept += _radio_places(radio / RADIO_ANSWERS) + _empty(radio, but=RADIO_ANSWERS)
    store.forget_private()
    return kept
