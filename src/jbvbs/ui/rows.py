"""A generic sortable table model over a list of objects, described by columns."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from . import theme
from .widgets import Index, plain_tip, sort_missing_last


@dataclass(frozen=True, slots=True)
class RowColumn:
    title: str
    text: Callable[[Any], str]
    sort: Callable[[Any], Any] | None = None  # defaults to the text
    right: bool = False
    width: int = 110
    mono: bool = False
    tip: Callable[[Any], str] | None = None
    icon: Callable[[Any], Any] | None = None


class RowsModel(QAbstractTableModel):
    def __init__(self, columns: Sequence[RowColumn]):
        super().__init__()
        self.columns = columns
        self.rows: list[Any] = []
        self._sort: tuple[int, bool] | None = None
        self._mono, self._tabular = theme.mono_font(), theme.ui_font(13, tabular=True)

    def set_rows(self, rows: Sequence[Any]) -> None:
        self.beginResetModel()
        self.rows = self._sorted(list(rows))
        self.endResetModel()

    def _sorted(self, rows: list[Any]) -> list[Any]:
        if self._sort is None:
            return rows
        column, descending = self._sort
        c = self.columns[column]
        return sort_missing_last(rows, c.sort or c.text, descending)

    def rowCount(self, parent: Index = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent: Index = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.columns)

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        if orientation is Qt.Orientation.Horizontal and 0 <= section < len(self.columns):
            if role == Qt.ItemDataRole.DisplayRole:
                return self.columns[section].title
            if role == Qt.ItemDataRole.TextAlignmentRole and self.columns[section].right:
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def data(self, index: Index, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not (0 <= index.row() < len(self.rows) and 0 <= index.column() < len(self.columns)):
            return None
        c, item = self.columns[index.column()], self.rows[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return c.text(item)
        if role == Qt.ItemDataRole.ToolTipRole and c.tip:
            return plain_tip(c.tip(item) or "") or None
        if role == Qt.ItemDataRole.FontRole:
            return self._mono if c.mono else self._tabular
        if role == Qt.ItemDataRole.DecorationRole and c.icon:
            return c.icon(item)
        if role == Qt.ItemDataRole.TextAlignmentRole and c.right:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if not 0 <= column < len(self.columns):
            return
        self.layoutAboutToBeChanged.emit()
        old = self.persistentIndexList()
        items = [self.rows[i.row()] for i in old]
        self._sort = (column, order == Qt.SortOrder.DescendingOrder)
        self.rows = self._sorted(self.rows)
        where = {id(r): n for n, r in enumerate(self.rows)}
        new = [self.index(where[id(r)], o.column()) for r, o in zip(items, old, strict=True)]
        self.changePersistentIndexList(old, new)
        self.layoutChanged.emit()
