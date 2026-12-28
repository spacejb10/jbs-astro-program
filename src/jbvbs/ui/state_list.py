"""The list used on the dashboard and the analysis page: a symbol, a title, a quieter line, and an answer at the right."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFocusEvent, QKeyEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from . import theme
from .lists import SUBTITLE, TRAILING, TwoLineList

PICTURE = Qt.ItemDataRole.UserRole + 10
TRAILING_COLOR = Qt.ItemDataRole.UserRole + 11


class _Delegate(QStyledItemDelegate):
    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> QSize:
        return QSize(80, 46 if index.data(SUBTITLE) else 32)

    def paint(
        self, p: QPainter, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> None:
        state, rect = option.state, option.rect.adjusted(0, 1, -1, -1)  # type: ignore[attr-defined]
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        hovered = bool(state & QStyle.StateFlag.State_MouseOver)
        focused = bool(state & QStyle.StateFlag.State_HasFocus)
        if hovered or focused:
            p.setBrush(QColor(theme.ROW_HOVER) if hovered else Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(theme.FOCUS), theme.FOCUS_WIDTH) if focused else Qt.PenStyle.NoPen)
            p.drawRoundedRect(rect.toRectF().adjusted(1, 1, -1, -1), theme.RADIUS, theme.RADIUS)
        inner = rect.adjusted(3, 0, -6, 0)
        subtitle, trailing, picture = index.data(SUBTITLE), index.data(TRAILING), index.data(PICTURE)
        if trailing:
            p.setFont(theme.ui_font(13, tabular=True))
            p.setPen(QColor(index.data(TRAILING_COLOR) or theme.TEXT_DIM))
            p.drawText(inner, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), trailing)
            inner.setRight(inner.right() - p.fontMetrics().horizontalAdvance(trailing) - 12)
        title = QRect(inner.left(), inner.top() + 4, inner.width(), 19) if subtitle else QRect(inner)
        if isinstance(picture, QPixmap):
            size = picture.deviceIndependentSize()
            p.drawPixmap(
                round(title.left() + 8 - size.width() / 2), round(title.center().y() + 1 - size.height() / 2), picture
            )
            title.setLeft(title.left() + 26)
        p.setFont(theme.ui_font(13))
        p.setPen(QColor(theme.TEXT))
        self._line(p, title, index.data(Qt.ItemDataRole.DisplayRole) or "")
        if subtitle:
            p.setFont(theme.ui_font(12, tabular=True))
            p.setPen(QColor(theme.TEXT_FAINT))
            self._line(p, QRect(title.left(), inner.top() + 23, title.width(), 17), subtitle)
        p.restore()

    @staticmethod
    def _line(p: QPainter, box: QRect, text: str) -> None:
        text = p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, box.width())
        p.drawText(box, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)


class StateList(TwoLineList):
    """Every row leads somewhere: a click or Enter announces ``opened`` with the row's data. Nothing stays selected."""

    opened = Signal(object)

    def __init__(self, name: str):
        super().__init__(name)
        self.setItemDelegate(_Delegate(self))
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        self.itemClicked.connect(self._open)

    def add_row(
        self,
        title: str,
        subtitle: str = "",
        data: Any = None,
        trailing: str = "",
        picture: QPixmap | None = None,
        trailing_color: str = "",
        tip: str = "",
    ) -> None:
        item = self.add(title, subtitle, data, trailing, tip=tip)
        item.setData(PICTURE, picture)
        item.setData(TRAILING_COLOR, trailing_color)

    def _open(self, item: Any) -> None:
        self.opened.emit(item.data(Qt.ItemDataRole.UserRole))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentItem():
            self._open(self.currentItem())
        else:
            super().keyPressEvent(event)

    def focusInEvent(self, event: QFocusEvent) -> None:
        super().focusInEvent(event)
        if self.currentRow() < 0 and event.reason() != Qt.FocusReason.MouseFocusReason:
            self.setCurrentRow(0)  # so that the keyboard shows where it is
