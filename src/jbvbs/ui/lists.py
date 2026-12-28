"""A list whose items have a title and a quieter second line."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

from . import theme

SUBTITLE = Qt.ItemDataRole.UserRole + 1
TRAILING = Qt.ItemDataRole.UserRole + 2
MARK = Qt.ItemDataRole.UserRole + 3  # colour of a small square before the title


class _Delegate(QStyledItemDelegate):
    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> QSize:
        return QSize(80, 46 if index.data(SUBTITLE) else 32)

    def paint(
        self, p: QPainter, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        state, rect = option.state, option.rect.adjusted(0, 1, -1, -1)  # type: ignore[attr-defined]
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        selected = bool(state & QStyle.StateFlag.State_Selected)
        focused = bool(state & QStyle.StateFlag.State_HasFocus)
        hovered = bool(state & QStyle.StateFlag.State_MouseOver)
        fill = theme.ACCENT_SOFT if selected else theme.ROW_HOVER if hovered else None
        if fill or focused:
            p.setBrush(QColor(fill) if fill else Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(theme.FOCUS)) if focused else Qt.PenStyle.NoPen)
            p.drawRoundedRect(rect.toRectF().adjusted(0.5, 0.5, -0.5, -0.5), theme.RADIUS, theme.RADIUS)
        inner = rect.adjusted(10, 0, -10, 0)
        mark = index.data(MARK)
        subtitle, trailing = index.data(SUBTITLE), index.data(TRAILING)
        enabled = bool(index.flags() & Qt.ItemFlag.ItemIsEnabled)
        title_box = QRect(inner.left(), inner.top() + 5, inner.width(), 18) if subtitle else inner
        if mark:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(mark))
            p.drawRoundedRect(title_box.left(), title_box.center().y() - 4, 9, 9, 2, 2)
            inner.setLeft(inner.left() + 18)
            title_box.setLeft(inner.left())
        if trailing:
            p.setFont(theme.ui_font(12, tabular=True))
            p.setPen(QColor(theme.TEXT_DIM))
            width = p.fontMetrics().horizontalAdvance(trailing)
            p.drawText(title_box, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, trailing)
            title_box.setRight(title_box.right() - width - 8)
        p.setFont(theme.ui_font(13, QFont.Weight.DemiBold if selected else QFont.Weight.Normal))
        p.setPen(QColor(theme.TEXT if enabled else theme.TEXT_FAINT))
        self._line(p, title_box, index.data(Qt.ItemDataRole.DisplayRole) or "")
        if subtitle:
            p.setFont(theme.ui_font(12, tabular=True))
            p.setPen(QColor(theme.TEXT_DIM if selected else theme.TEXT_FAINT))
            self._line(p, QRect(inner.left(), inner.top() + 23, inner.width(), 16), subtitle)
        p.restore()

    @staticmethod
    def _line(p: QPainter, box: QRect, text: str) -> None:
        text = p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, box.width())
        p.drawText(box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)


class TwoLineList(QListWidget):
    def __init__(self, name: str):
        super().__init__()
        self.setAccessibleName(name)
        self.setItemDelegate(_Delegate(self))
        self.setMouseTracking(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def add(
        self,
        title: str,
        subtitle: str = "",
        data: Any = None,
        trailing: str = "",
        mark: str | None = None,
        tip: str = "",
    ) -> QListWidgetItem:
        item = QListWidgetItem(title, self)
        item.setData(SUBTITLE, subtitle)
        item.setData(TRAILING, trailing)
        item.setData(MARK, mark)
        item.setData(Qt.ItemDataRole.UserRole, data)
        item.setToolTip(tip)
        item.setData(
            Qt.ItemDataRole.AccessibleDescriptionRole, " ".join(t for t in (subtitle, trailing) if t)
        )
        return item

    def select_data(self, data: Any) -> bool:
        """Select the item carrying this data without telling listeners."""
        for i in range(self.count()):
            if self.item(i).data(Qt.ItemDataRole.UserRole) == data:
                self.blockSignals(True)
                self.setCurrentRow(i)
                self.blockSignals(False)
                self.viewport().update()
                return True
        return False

    def fit_height(self, max_rows: int | None = None) -> None:
        """Show every item without an inner scroll bar, up to ``max_rows``."""
        n = self.count() if max_rows is None else min(self.count(), max_rows)
        self.setFixedHeight(sum(self.sizeHintForRow(i) for i in range(n)) + 4)
