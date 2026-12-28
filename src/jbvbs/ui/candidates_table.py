"""A sortable table of candidates with links to the image and, when present, the candidate page."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QWidget

from ..core.models import Candidate, Sighting
from . import format as fmt
from . import theme
from .context import AppContext
from .kit import EVIDENCE_WORDS, evidence_pixmap
from .names import display_title, kind_name
from .rows import RowColumn, RowsModel
from .widgets import button, column, label, make_table, row

_QUALITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def swatch(category: str) -> QPixmap:
    """The small coloured square that stands for a category everywhere."""
    pm = QPixmap(20, 20)
    pm.fill(theme.CATEGORY_COLORS.get(category, theme.TEXT_FAINT))
    pm.setDevicePixelRatio(2)
    return pm


def first_position(c: Candidate) -> Sighting | None:
    """The sighting to show in the image viewer: the first one that has a position."""
    return next(
        (s for s in c.sightings if s.x is not None and s.y is not None),
        c.sightings[0] if c.sightings else None,
    )


def exposures_of(c: Candidate) -> int:
    """Exposures, not positions: a defect map holds many positions in one exposure."""
    return len({s.exposure_id for s in c.sightings})


COLUMNS = (
    RowColumn("Number", lambda c: c.uid or "", width=110),
    RowColumn("Finding", display_title, width=330, tip=lambda c: c.title),
    RowColumn("Category", lambda c: kind_name(c.category), width=200, icon=lambda c: swatch(c.category)),
    RowColumn(
        "Evidence",
        lambda c: EVIDENCE_WORDS.get(c.quality, c.quality),
        lambda c: _QUALITY_ORDER.get(c.quality, 9),
        width=110,
        tip=lambda c: "\n".join(c.quality_reasons),
        icon=lambda c: evidence_pixmap(c.quality),
    ),
    RowColumn("Exposures", lambda c: f"{exposures_of(c):,}", exposures_of, right=True, width=90),
    RowColumn(
        "Review",
        lambda c: fmt.STATUS_LABELS.get(c.status, c.status),
        width=100,
        tip=lambda c: c.status_reason or "",
    ),
)


class CandidatesTable(QWidget):
    """Evidence labels describe how strong the evidence is. They are not probabilities."""

    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self.model = RowsModel(COLUMNS)
        self.table = make_table(self.model)
        self.table.setAccessibleName("Candidates")
        for i, c in enumerate(COLUMNS):
            self.table.setColumnWidth(i, c.width)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._update())
        self.table.doubleClicked.connect(lambda _i: self._open())
        self._image = button("Show in image", self._show_image, icon="viewer")
        self._image.setVisible(ctx.has_page("viewer"))
        self._page = button("Open candidate", self._show_candidate, icon="candidates")
        self._page.setVisible(ctx.has_page("candidates"))
        self._count = label(role="faint")
        self.setLayout(column(self.table, row(self._count, None, self._image, self._page)))
        self.set_candidates([])

    def set_candidates(self, items: Sequence[Candidate]) -> None:
        kept = {c.id for c in self.selected()}
        self.model.set_rows(items)
        for n, c in enumerate(self.model.rows):
            if c.id in kept:
                self.table.selectRow(n)
        self._count.setText(fmt.count(len(items), "candidate"))
        shown = min(12, max(1, len(items)))
        self.table.setFixedHeight(theme.ROW_H * shown + 44)
        self._update()

    def selected(self) -> list[Candidate]:
        return [self.model.rows[i.row()] for i in self.table.selectionModel().selectedRows()]

    def _update(self) -> None:
        chosen = self.selected()
        self._image.setEnabled(len(chosen) == 1 and first_position(chosen[0]) is not None)
        self._page.setEnabled(len(chosen) == 1)

    def _open(self) -> None:
        self._show_candidate() if self.ctx.has_page("candidates") else self._show_image()

    def _show_image(self) -> None:
        chosen = self.selected()
        s = first_position(chosen[0]) if chosen else None
        if s is not None and self.ctx.has_page("viewer"):
            kwargs: dict[str, Any] = {"exposure_id": s.exposure_id, "candidate_id": chosen[0].id}
            if s.x is not None and s.y is not None:
                kwargs.update(x=s.x, y=s.y)
            self.ctx.navigate("viewer", **kwargs)

    def _show_candidate(self) -> None:
        chosen = self.selected()
        if chosen and self.ctx.has_page("candidates"):
            self.ctx.navigate("candidates", candidate_id=chosen[0].id)
