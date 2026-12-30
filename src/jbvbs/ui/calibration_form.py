"""The optional step of an import: darks, flats and bias frames. Someone who has none presses Import and is done."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QFileDialog, QGridLayout, QWidget

from . import format as fmt
from . import theme
from .kit import menu_button, recall, remember
from .widgets import Dialog, button, label

ROWS = (
    ("dark", "Darks", "Taken with the cap on, same exposure time as your images. They remove hot pixels and sensor glow."),
    ("flat", "Flats", "Taken of an even light. They remove dust shadows and dark corners. They also need bias frames or darks."),
    ("bias", "Bias", "The shortest exposure, cap on. Needed for flats when your darks do not have the same gain."),
)


def chosen_text(paths: list[str]) -> str:
    if not paths:
        return "None"
    folders = [p for p in paths if Path(p).is_dir()]
    if len(folders) == len(paths):
        return f"Folder {Path(paths[0]).name or paths[0]}" if len(paths) == 1 else fmt.count(len(paths), "folder")
    return Path(paths[0]).name if len(paths) == 1 else fmt.count(len(paths), "file")


class CalibrationForm(Dialog):
    """``chosen`` holds {"dark": [path, ...], ...}, without the kinds that were left empty; ``use`` whether to clean at all."""

    def __init__(self, parent: QWidget | None, file_filter: str, importing: bool = True):
        text = (
            "Optional. If you did not take any, just press Import: everything works without them."
            if importing
            else "The exposures of this dataset are cleaned with the ones that fit. Choose at least one kind."
        )
        super().__init__(
            parent, "Add calibration frames?" if importing else "Add calibration frames", f"{text} Your files are only read, never changed.",
            "Import" if importing else "Add",
        )  # fmt: skip
        self.setMinimumWidth(560)
        self._filter = file_filter
        self._paths: dict[str, list[str]] = {}
        self._names = {}
        self._clear = {}
        self.table = QWidget()
        grid = QGridLayout(self.table)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(theme.S3)
        grid.setVerticalSpacing(theme.S2)
        grid.setColumnStretch(1, 1)
        for i, (kind, title, about) in enumerate(ROWS):
            name = label("None")
            pick = menu_button("Choose", [
                ("Choose a folder", self._then(self._pick_folder, kind, title)),
                ("Choose files", self._then(self._pick_files, kind, title)),
            ])  # fmt: skip
            pick.setAccessibleName(f"Choose {title.lower()}")
            clear = button("Clear", self._then(self.set_paths, kind, []), "quiet")
            clear.setAccessibleName(f"Clear {title.lower()}")
            clear.setEnabled(False)
            grid.addWidget(label(title, "section"), 3 * i, 0)
            grid.addWidget(name, 3 * i, 1)
            grid.addWidget(clear, 3 * i, 2)
            grid.addWidget(pick, 3 * i, 3)
            grid.addWidget(label(about, "dim", wrap=True), 3 * i + 1, 0, 1, 4)
            grid.setRowMinimumHeight(3 * i + 2, theme.S1)
            self._names[kind], self._clear[kind] = name, clear
        self.switch = QCheckBox("Use calibration frames, also those found among the exposures")
        self.switch.setToolTip("Off: nothing is cleaned, and calibration frames in the folder are only listed")
        self.switch.setChecked(not importing or recall("import.calibrate") is not False)
        self.switch.toggled.connect(self.table.setEnabled)
        self.switch.setVisible(importing)
        self.table.setEnabled(self.switch.isChecked())
        self.fields.addWidget(self.switch)
        self.fields.addWidget(self.table)
        if importing:
            self.accepted.connect(lambda: remember("import.calibrate", self.use))
        else:
            self.validate = lambda: None if self.chosen else "Choose a folder or files first."

    @staticmethod
    def _then(work: Callable[..., None], *args: object) -> Callable[[], None]:
        return lambda: work(*args)

    @property
    def use(self) -> bool:
        return self.switch.isChecked()

    @property
    def chosen(self) -> dict[str, list[str]]:
        return {k: v for k, v in self._paths.items() if v} if self.use else {}

    def set_paths(self, kind: str, paths: list[str]) -> None:
        self._paths[kind] = paths
        self._names[kind].setText(chosen_text(paths))
        self._names[kind].setToolTip("\n".join(paths[:10]))
        self._clear[kind].setEnabled(bool(paths))

    def _pick_folder(self, kind: str, title: str) -> None:
        folder = QFileDialog.getExistingDirectory(self, f"Choose the folder with your {title.lower()}")
        if folder:
            self.set_paths(kind, [folder])

    def _pick_files(self, kind: str, title: str) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, f"Choose your {title.lower()}", "", self._filter)
        if files:
            self.set_paths(kind, files)
