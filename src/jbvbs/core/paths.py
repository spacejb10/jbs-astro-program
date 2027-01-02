"""Where the application keeps its own files. Never inside the user's FITS folders."""

from __future__ import annotations

import os
from pathlib import Path


def default_home() -> Path:
    """In the user's own folder: never beside the program, where an update or uninstall could remove it."""
    return Path.home() / "JBs Vibecoded BS Data"


def home() -> Path:
    """Root of all application data. Override with the JBVBS_HOME environment variable."""
    override = os.environ.get("JBVBS_HOME")
    root = Path(override) if override else default_home()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _sub(name: str) -> Path:
    p = home() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def database() -> Path:
    return home() / "investigations.sqlite3"


def lost_database() -> list[Path] | None:
    """None if all is well. If the data folder has clearly been used but its database is gone, the backups found there,
    newest first (possibly none). The application must then ask, not quietly start with an empty one.
    """
    if database().exists():
        return None
    backups = sorted((home() / "backups").glob("*.sqlite3"), key=lambda p: p.stat().st_mtime, reverse=True)
    used = backups or any((home() / "runs").glob("*")) or any(home().glob("investigations.sqlite3-*"))
    return backups if used else None


def settings_file() -> Path:
    return home() / "settings.json"


def cache_dir() -> Path:
    """Regenerable products only: safe to delete."""
    return _sub("cache")


def calibration_dir() -> Path:
    """Prepared darks, flats and bias frames that exposures rely on. Made from the user's files."""
    return _sub("calibration")


def collection_dir() -> Path:
    """Small copies of the pictures in the Messier collection. Chosen by the user, so not regenerable."""
    return _sub("messier")


def runs_dir() -> Path:
    """Artefacts belonging to stored analysis runs: not regenerable without re-running."""
    return _sub("runs")


def exports_dir() -> Path:
    return _sub("exports")


def logs_dir() -> Path:
    return _sub("logs")
