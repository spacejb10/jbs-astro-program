"""A few candidates side by side. Numbers and names stay in place while the rows below them scroll."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QGridLayout, QVBoxLayout, QWidget

from ..core.models import Candidate, Exposure
from ..reporting import identity as idn
from ..reporting.content import seen_in
from . import format as fmt
from . import kit, names, theme
from .candidate_detail import position_text, sky_position, time_span
from .context import AppContext
from .cutouts import SIDE, CutoutStrip
from .widgets import Scroll, button, clear_layout, column, hline, label

NAME_W, CELL_W, GAP = 112, 84, theme.S3


def comparison_rows(items: Sequence[Candidate], shared: bool = False) -> list[tuple[str, list[str]]]:
    """(name, one text per candidate). A quantity one of them lacks reads "Not measured"; with ``shared`` only
    quantities that at least two of them have are listed."""
    rows: list[tuple[str, list[str]]] = [
        ("Category", [names.kind_name(c.category) for c in items]),
        ("Evidence", [kit.EVIDENCE_WORDS.get(c.quality, c.quality) for c in items]),
        ("Review", [fmt.STATUS_LABELS.get(c.status, c.status) for c in items]),
        ("Seen in", [seen_in(c) for c in items]),
        ("Time", [time_span(c) for c in items]),
        ("First position (raw px)", [position_text(c) for c in items]),
    ]
    if any(sky_position(c) for c in items):
        rows.append(("RA, Dec", [f"{fmt.ra(p[0])}, {fmt.dec(p[1])}" if (p := sky_position(c)) else fmt.NOT_RECORDED for c in items]))
    if any(idn.class_label(c) for c in items):
        rows.append(("Catalogues", [idn.class_label(c) or "Not applicable" for c in items]))
    for name in dict.fromkeys(m.name for c in items for m in c.measurements):
        found = [next((m for m in c.measurements if m.name == name), None) for c in items]
        if shared and sum(m is not None for m in found) < 2:
            continue
        rows.append((name, [f"{fmt.measurement(m)}\n{kit.ORIGINS[m.provenance][0]}" if m else "Not measured" for m in found]))
    rows.append(("Reasons", ["\n".join(c.quality_reasons) or fmt.NOT_RECORDED for c in items]))
    rows.append(("Ordinary causes", ["\n".join(c.alternatives) or fmt.NOT_RECORDED for c in items]))
    return rows


def _grid(n: int) -> tuple[QWidget, QGridLayout]:
    w = QWidget()
    grid = QGridLayout(w)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(GAP)
    grid.setVerticalSpacing(theme.S2)
    corner = QWidget()  # a column with nothing in it would also lose its gap
    corner.setFixedSize(NAME_W, 1)
    grid.addWidget(corner, 0, 0, Qt.AlignmentFlag.AlignTop)
    grid.setColumnStretch(n + 1, 1)
    return w, grid


class ComparisonView(QWidget):
    def __init__(self, ctx: AppContext, on_open: Callable[[int], None]):
        super().__init__()
        self.ctx, self._on_open = ctx, on_open
        self._items: list[Candidate] = []
        self._exposures: dict[int, Exposure] = {}
        self._cells: list[QWidget] = []  # everything that is as wide as a column
        self._width = 0
        self._top, self._rows = QVBoxLayout(), QVBoxLayout()
        holder = QWidget()
        self.everything = QCheckBox("Also show measurements that only one of them has")
        self.everything.toggled.connect(lambda _on: self._fill())
        holder.setLayout(column(self._rows, self.everything, None, spacing=theme.S3, margins=(theme.S5, theme.S2, theme.S3, theme.S5)))
        self._top.setContentsMargins(theme.S5, theme.S3, 0, theme.S2)
        self.scroll = Scroll(holder)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setLayout(column(self._top, hline(), self.scroll, spacing=0))

    def minimumSizeHint(self) -> QSize:
        return QSize(260, 80)

    def show_candidates(self, items: Sequence[Candidate], exposures: dict[int, Exposure]) -> None:
        if [repr(c) for c in items] == [repr(c) for c in self._items]:
            return
        self._items, self._exposures = list(items), exposures
        self._fill()
        self.scroll.verticalScrollBar().setValue(0)

    # ---- columns -------------------------------------------------------------------------------
    def _column_width(self) -> int:
        """The names above and the rows below are two grids. Both use this width, so that they always line up."""
        n = max(1, len(self._items))
        room = self.scroll.viewport().width() - theme.S5 - theme.S3 - NAME_W - n * GAP
        return max(CELL_W, room // n)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self, self._fit)  # the scroll area below gets its new size after this

    def _fit(self) -> None:
        width = self._column_width()
        if not self._items or width == self._width:
            return
        if width < SIDE or self._width < SIDE:  # the pictures have to be drawn at another size
            self._fill()
            return
        self._width = width
        for w in self._cells:
            w.setFixedWidth(width)

    def _fill(self) -> None:
        items = self._items
        clear_layout(self._top)
        clear_layout(self._rows)
        width = self._width = self._column_width()
        self._cells = []

        def cell(w: QWidget) -> QWidget:
            w.setFixedWidth(width)
            self._cells.append(w)
            return w

        head, grid = _grid(len(items))
        top = Qt.AlignmentFlag.AlignTop
        for i, c in enumerate(items, 1):
            b = button(c.uid or "", lambda n=c.id: self._on_open(n or -1), "link", tip="Show only this candidate")
            grid.addWidget(b, 0, i, Qt.AlignmentFlag.AlignLeft)
            grid.addWidget(cell(label(names.display_title(c), wrap=True)), 1, i, top)
        self._top.addWidget(head)
        body, grid = _grid(len(items))
        grid.addWidget(label("Cut-out", "dim"), 0, 0, top)
        for i, c in enumerate(items, 1):
            strip = CutoutStrip(self.ctx, limit=1, bare=True, side=min(SIDE, width))
            strip.show_candidate(c, self._exposures)
            grid.addWidget(cell(strip), 0, i, top)
        rows = comparison_rows(items, shared=not self.everything.isChecked())
        self.everything.setVisible(self.everything.isChecked() or len(rows) < len(comparison_rows(items)))
        for r, (name, cells) in enumerate(rows, 1):
            grid.addWidget(hline(), 2 * r - 1, 0, 1, len(items) + 1)
            title = label(name, "dim", wrap=True)
            title.setFixedWidth(NAME_W)
            grid.addWidget(title, 2 * r, 0, top)
            for i, text in enumerate(cells, 1):
                w = label(text, "missing" if text in (fmt.NOT_RECORDED, "Not measured") else None, wrap=True, selectable=True)
                w.setFont(theme.ui_font(13, tabular=True))
                grid.addWidget(cell(w), 2 * r, i, top)
        self._rows.addWidget(body)
