"""Saving files from the interface: asking where, writing in a helper process, and showing what was saved."""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from PySide6.QtCore import QStandardPaths, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QMenu, QPushButton, QWidget

from ..core import paths
from ..core.errors import JbvbsError
from ..core.models import Candidate, LightCurve
from ..ingest.raw import RAW_NAMES
from ..reporting.text import safe_filename
from . import kit, theme
from .widgets import ElidedLabel, button, confirm, row, set_prop

_FITS_NAMES = (".xisf", ".fit", ".fits", ".fts", ".fit.gz", ".fits.gz", ".fits.fz", ".fit.fz")
CURVE_FORMATS = (
    ("csv", "Table (CSV)"), ("png", "Picture (PNG)"), ("html", "Interactive graph (HTML, works offline)"), ("pdf", "Document (PDF)"),
)  # fmt: skip
_last_folder: Path | None = None


def holds_fits(folder: Path, limit: int = 20_000) -> bool:
    """Whether exposures lie directly in this folder."""
    try:
        with os.scandir(folder) as entries:
            return any(e.name.lower().endswith(_FITS_NAMES + RAW_NAMES) for _, e in zip(range(limit), entries, strict=False))
    except OSError:
        return False


def folder_is_fine(parent: QWidget | None, folder: Path) -> bool:
    """Exports stay out of folders with exposures unless the user says so."""
    return not holds_fits(folder) or confirm(
        parent,
        "Save among your exposures?",
        f"{folder} holds exposures. The export would be a new file beside them. No exposure is changed.",
        "Save here",
    )


def pictures_dir() -> Path:
    """The Pictures folder of Windows."""
    found = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
    return Path(found) if found and Path(found).is_dir() else paths.exports_dir()


def ask_path(parent: QWidget | None, title: str, name: str, suffix: str, kind: str, memory: str = "", first: Path | None = None) -> Path | None:
    """A complete path the user has agreed to, or None. The system dialog asks before replacing a file.

    With ``memory`` the folder is remembered under that name, also after a restart; it begins with the folder ``first``.
    """
    global _last_folder
    kept = kit.recall(memory) if memory else None
    before = (Path(kept) if isinstance(kept, str) and kept else first) if memory else _last_folder
    folder = before if before and before.is_dir() else paths.exports_dir()
    start = folder / f"{safe_filename(name)}{suffix}"
    chosen, _ = QFileDialog.getSaveFileName(parent, title, str(start), f"{kind} (*{suffix})")
    if not chosen:
        return None
    path = Path(chosen)
    if path.suffix.lower() != suffix:
        path = path.with_name(path.name + suffix)
        if path.exists() and not confirm(parent, "Replace the file?", f"{path} exists already.", "Replace", danger=True):
            return None
    if not folder_is_fine(parent, path.parent):
        return None
    if memory:
        kit.remember(memory, str(path.parent))
    else:
        _last_folder = path.parent
    return path


def in_helper(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run in a short-lived process, so that the drawing libraries never load into the interface. Blocks: call it
    from a background thread."""
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as helper:
        return helper.submit(fn, *args, **kwargs).result()


def write_curves(
    curves: Sequence[LightCurve], path: Path, fmt: str, files: Mapping[int, str], candidate: Candidate | None, unit: str,
    system: str,
) -> Path:  # fmt: skip
    """For a background thread. CSV needs no drawing library, so it is written at once."""
    from ..reporting.lightcurves import export_lightcurves

    kw: dict[str, Any] = {"files": dict(files), "candidate": candidate, "unit": unit, "system": system}
    if fmt == "csv":
        return export_lightcurves(curves, path, fmt, **kw)
    return in_helper(export_lightcurves, list(curves), path, fmt, **kw)


def menu_button(text: str, choices: Sequence[tuple[str, str]], on_choice: Callable[[str], Any]) -> QPushButton:
    b = button(text)
    menu = QMenu(b)
    for key, title in choices:
        menu.addAction(title).triggered.connect(lambda _checked=False, k=key: on_choice(k))
    b.setMenu(menu)
    return b


def open_file(path: Path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class SavedNote(QWidget):
    """One line: what is being saved or was saved, with links to it."""

    def __init__(self) -> None:
        super().__init__()
        self._path: Path | None = None
        self.text = ElidedLabel()
        self.text.setProperty("role", "faint")
        self.file = button("Open file", lambda: self._open(False), "link")
        self.folder = button("Open folder", lambda: self._open(True), "link")
        lay = row(self.text, self.file, self.folder, spacing=theme.S2)
        lay.setStretch(0, 1)
        self.setLayout(lay)
        self.hide()

    def _open(self, folder: bool) -> None:
        if self._path is None:
            return
        target = self._path.parent if folder else self._path
        if target.exists():
            open_file(target)
        else:
            self.failed(JbvbsError(f"{target} no longer exists."))

    def _show(self, text: str, path: Path | None, role: str) -> None:
        self._path = path
        self.text.setText(text)
        set_prop(self.text, "role", role)
        for b in (self.file, self.folder):
            b.setVisible(path is not None)
        self.show()

    def working(self, text: str) -> None:
        self._show(text, None, "faint")

    def saved(self, path: Path) -> None:
        self._show(f"Saved {path}", path, "faint")

    def failed(self, exc: Exception) -> None:
        self._show(f"Not saved. {exc}", None, "error")
