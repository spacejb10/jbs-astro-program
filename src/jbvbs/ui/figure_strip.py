"""Key figures in a row, and grouped lists of measurements: the same on the dashboard, datasets and analysis pages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QGridLayout, QSizePolicy, QVBoxLayout, QWidget

from ..core.models import Measurement
from . import format as fmt
from . import run_facts, theme
from .widgets import KeyValues, clear_layout, column, label, set_prop

_ABSENT = (fmt.NOT_RECORDED, "Not measured", "Not run", "–")


class Figure(QWidget):
    """A name, its value in large type, and a quiet note."""

    def __init__(self, name: str):
        super().__init__()
        self.name = label(name, "dim")
        self.value = label(role="figure-small", wrap=True, selectable=True)
        self.value.setFont(theme.ui_font(17, tabular=True))
        self.note = label(role="faint", wrap=True)
        self.setLayout(column(self.name, self.value, self.note, None, spacing=2))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def show_value(self, value: str, note: str = "", tip: str = "") -> None:
        self.value.setText(value)
        set_prop(self.value, "role", "missing" if value in _ABSENT else "figure-small")
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self.setToolTip(tip)


class FigureStrip(QWidget):
    """As many figures side by side as fit; the rest continue below."""

    def __init__(self, *names: str, cell: int = 150, stretch: Sequence[int] = ()):
        super().__init__()
        self._cell = cell
        self._stretch = stretch  # shares of the width, where the values differ much in length
        self._columns = 0
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(theme.S5)
        self._grid.setVerticalSpacing(theme.S3)
        self.figures: dict[str, Figure] = {n: Figure(n) for n in names}
        self._arrange(len(names) or 1)

    def __getitem__(self, name: str) -> Figure:
        return self.figures[name]

    def _arrange(self, columns: int) -> None:
        if columns == self._columns:
            return
        for c in range(max(columns, self._columns)):
            share = self._stretch[c] if c < len(self._stretch) else 1
            self._grid.setColumnStretch(c, share if c < columns else 0)
        self._columns = columns
        for i, f in enumerate(self.figures.values()):
            self._grid.addWidget(f, i // columns, i % columns)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        n = max(1, len(self.figures))
        fits = max(1, min(n, (event.size().width() + theme.S5) // (self._cell + theme.S5)))
        self._arrange(2 if fits == 3 and n == 4 else fits)  # never three and a lonely one

    def minimumSizeHint(self) -> QSize:
        return QSize(self._cell, super().minimumSizeHint().height())


class GroupedValues(QWidget):
    """Measurements with their shared beginning or ending said once, as a heading."""

    def __init__(self, label_width: int = 220):
        super().__init__()
        self._width = label_width
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(theme.S2)

    def set_measurements(self, items: Sequence[Measurement]) -> None:
        clear_layout(self._lay)
        for heading, members in run_facts.group_by_prefix([m.name for m in items]):
            if heading:
                self._lay.addWidget(label(heading, "section", wrap=True))
            kv = KeyValues(self._width)
            kv.set_rows([(name, fmt.measurement(items[i]), measurement_tip(items[i])) for i, name in members])
            self._lay.addWidget(kv)


def measurement_tip(m: Measurement) -> str:
    origin = fmt.PROVENANCE_LABELS.get(m.provenance, str(m.provenance))
    return "\n".join(p for p in (origin, m.note, fmt.exact(m)) if p)
