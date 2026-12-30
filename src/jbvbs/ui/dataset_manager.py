"""All datasets in one list: rename them, remove some or all."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QFrame, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from ..core import forget
from ..core.models import Dataset
from . import background, theme
from . import format as fmt
from .context import AppContext
from .kit import remember
from .widgets import Dialog, ask_text, button, confirm, inform, label, row

NOT_TOUCHED = "Your own image files are not touched, and reports you saved are kept."


def rename(parent: QWidget, ctx: AppContext, d: Dataset) -> bool:
    if not ask_text(parent, "Rename dataset", "", "Rename", d.name, submit=lambda n: ctx.store.update_dataset(d.id, name=n)):
        return False
    ctx.data_changed.emit()
    return True


def remove(parent: QWidget, ctx: AppContext, chosen: Sequence[Dataset], done: Callable[[], None] = lambda: None) -> bool:
    """Ask, then remove in the background. False when nothing was started."""
    if not chosen:
        return False
    if any(ctx.jobs.active(dataset_id=d.id) for d in chosen):
        one = len(chosen) == 1
        inform(parent, "This dataset is in use" if one else "One of these datasets is in use",
               "A job is running or waiting for it. Cancel the job first, then try again.")  # fmt: skip
        return False
    names = ", ".join(f"“{d.name}”" for d in chosen[:5]) + (f" and {len(chosen) - 5} more" if len(chosen) > 5 else "")
    n = fmt.count(sum(d.n_exposures for d in chosen), "exposure")
    everything = len(chosen) > 1 and len(chosen) == len(ctx.store.datasets())
    title = f"Remove {names}?" if len(chosen) == 1 else f"Remove all {len(chosen)} datasets?" if everything else f"Remove {len(chosen)} datasets?"
    text = (
        f"{'' if len(chosen) == 1 else names + chr(10) * 2}This removes the list of {n} together with the analysis runs, candidates, light "
        f"curves and notes. It cannot be undone.\n\n{NOT_TOUCHED}"
    )
    if not confirm(parent, title, text, "Remove dataset" if len(chosen) == 1 else "Remove datasets", danger=True):
        return False
    ids, store = [d.id for d in chosen], ctx.store

    def finished(kept: list[str]) -> None:
        for i in ids:  # a later dataset may get the same number
            remember(f"datasets.sky.{i}", None)
        ctx.data_changed.emit()
        done()
        if kept:
            inform(parent, "The datasets were removed", f"{fmt.count(len(kept), 'leftover file')} could not be deleted, probably because it is in use.")

    def failed(exc: Exception) -> None:
        ctx.data_changed.emit()
        done()
        inform(parent, "The datasets could not be removed", str(exc))

    background.run(parent, lambda: forget.datasets(store, ids), finished, failed)
    return True


class DatasetManager(Dialog):
    def __init__(self, parent: QWidget, ctx: AppContext):
        super().__init__(parent, "Your datasets", f"Rename them, or tick the ones you no longer need and remove them. {NOT_TOUCHED}", "Close", cancel=None)
        self.ctx = ctx
        self.setMinimumWidth(560)
        self.boxes: dict[int, QCheckBox] = {}
        self.renames: dict[int, QWidget] = {}
        self._datasets: dict[int, Dataset] = {}
        self.all = QCheckBox("Select all")
        self.all.clicked.connect(self._tick_all)
        self.remove = button("Remove selected", self._remove, "danger")
        self.remove.setAutoDefault(False)
        self._area = QScrollArea()
        self._area.setWidgetResizable(True)
        self._area.setFrameShape(QFrame.Shape.NoFrame)
        self._area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.fields.addWidget(self._area)
        self.fields.addLayout(row(self.all, None, self.remove))
        self._fill()

    def _fill(self) -> None:
        self._datasets = {d.id: d for d in self.ctx.store.datasets()}
        ticked = {i for i, b in self.boxes.items() if b.isChecked()}
        self.boxes, self.renames = {}, {}
        inside = QWidget()
        lay = QVBoxLayout(inside)
        lay.setContentsMargins(0, 0, theme.S2, 0)
        lay.setSpacing(theme.S2)
        for d in self._datasets.values():
            box = QCheckBox(d.name.replace("&", "&&"))
            box.setToolTip(d.name)
            box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            box.setChecked(d.id in ticked)
            box.toggled.connect(self._show_state)
            again = button("Rename", lambda d=d: self._rename(d))
            again.setAutoDefault(False)
            again.setAccessibleName(f"Rename {d.name}")
            line = row(box, label(fmt.count(d.n_exposures, "exposure"), "dim"), again, spacing=theme.S3)
            line.setStretch(0, 1)
            lay.addLayout(line)
            self.boxes[d.id], self.renames[d.id] = box, again
        if not self._datasets:
            lay.addWidget(label("There are no datasets.", "dim"))
        lay.addStretch(1)
        self._area.setWidget(inside)
        self._area.setFixedHeight(min(320, max(60, inside.sizeHint().height() + 4)))
        self._show_state()

    def _chosen(self) -> list[Dataset]:
        return [self._datasets[i] for i, b in self.boxes.items() if b.isChecked()]

    def _show_state(self) -> None:
        n = len(self._chosen())
        self.all.setEnabled(bool(self.boxes))
        self.all.setChecked(bool(self.boxes) and n == len(self.boxes))
        self.remove.setEnabled(n > 0)
        self.remove.setText(f"Remove {n} selected" if n else "Remove selected")

    def _tick_all(self, on: bool) -> None:
        for b in self.boxes.values():
            b.setChecked(on)

    def _rename(self, d: Dataset) -> None:
        if rename(self, self.ctx, d):
            self._fill()

    def _remove(self) -> None:
        if remove(self, self.ctx, self._chosen(), self._fill):
            self.remove.setEnabled(False)
            self.remove.setText("Removing")
