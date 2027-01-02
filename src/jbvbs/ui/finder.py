"""The search: type what you want to do, and go there. Empty, it lists everything the application can do."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QEvent, QModelIndex, QPersistentModelIndex, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QDialog,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from . import features, icons, registry, theme
from .widgets import column, label

ROW, HEAD = 50, 32
FEATURE = Qt.ItemDataRole.UserRole


class _Rows(QStyledItemDelegate):
    """The name and its page above, what it does below."""

    def sizeHint(self, _option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> QSize:
        return QSize(100, HEAD if index.data(FEATURE) is None else ROW)

    def paint(self, p: QPainter, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> None:
        r, f = QRect(option.rect), index.data(FEATURE)  # type: ignore[attr-defined]
        middle = int(Qt.AlignmentFlag.AlignVCenter)
        p.save()
        if f is None:
            p.setFont(theme.ui_font(12, QFont.Weight.DemiBold))
            p.setPen(QColor(theme.TEXT_FAINT))
            p.drawText(r.adjusted(12, 8, -12, 0), middle, index.data())
            p.restore()
            return
        state = option.state  # type: ignore[attr-defined]
        chosen, over = bool(state & QStyle.StateFlag.State_Selected), bool(state & QStyle.StateFlag.State_MouseOver)
        if chosen or over:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QColor(theme.ACCENT) if chosen else Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.ACCENT_SOFT if chosen else theme.ROW_HOVER))
            p.drawRoundedRect(r.adjusted(2, 1, -2, -1), theme.corner(6), theme.corner(6))
        e = registry.entry(f.page)
        p.drawPixmap(r.x() + 14, r.y() + 15, icons.pixmap(e.icon if e else "search", theme.ACCENT_HOVER, 20, p.device().devicePixelRatioF()))
        x, w = r.x() + 48, r.width() - 62
        small, bold = theme.ui_font(12), theme.ui_font(13, QFont.Weight.DemiBold)
        place = features.where(f)
        side = QFontMetrics(small).horizontalAdvance(place) + 12 if place else 0
        p.setFont(small)
        p.setPen(QColor(theme.TEXT_DIM))
        p.drawText(QRect(x, r.y() + 6, w, 18), int(Qt.AlignmentFlag.AlignRight) | middle, place)
        p.drawText(QRect(x, r.y() + 25, w, 18), middle, QFontMetrics(small).elidedText(f.about, Qt.TextElideMode.ElideRight, w))
        p.setFont(bold)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRect(x, r.y() + 6, w - side, 18), middle, QFontMetrics(bold).elidedText(f.title, Qt.TextElideMode.ElideRight, w - side))
        p.restore()


class Finder(QDialog):
    def __init__(self, window: QWidget):
        super().__init__(window)
        self.setWindowTitle("Search")
        self.chosen: features.Feature | None = None
        self.field = QLineEdit()
        self.field.setPlaceholderText("What do you want to do? For example: craters, aurora, satellites")
        self.field.setAccessibleName("Search everything the application can do")
        self.field.setClearButtonEnabled(True)
        self.field.setMinimumHeight(38)
        self.field.textChanged.connect(self._fill)
        self.field.installEventFilter(self)
        self.list = QListWidget()
        self.list.setAccessibleName("What the application can do")
        self.list.setItemDelegate(_Rows(self.list))
        self.list.setMouseTracking(True)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.itemClicked.connect(self._take)
        self.list.itemActivated.connect(self._take)
        self.none = label("Nothing here is called that. Try another word, or clear the search to see everything.", "dim", wrap=True)
        self.setLayout(column(self.field, self.none, self.list, label("Up and Down to choose, Enter to open, Esc to close. Ctrl+K opens this anywhere.", "faint", wrap=True),
                              spacing=theme.S3, margins=(theme.S4, theme.S4, theme.S4, theme.S3)))  # fmt: skip
        size = window.size()
        self.resize(min(680, size.width() - 60), min(600, size.height() - 50))
        self._fill("")

    def showEvent(self, event: Any) -> None:
        theme.tint_title_bar(self)
        super().showEvent(event)
        self.field.setFocus()

    def _fill(self, text: str) -> None:
        found = features.search(text)
        self.list.clear()
        group = None
        for f in found:
            e = registry.entry(f.page)
            if not text.strip() and e and e.section != group:
                group = e.section
                if group:
                    head = QListWidgetItem("Settings" if group == registry.BOTTOM else group)
                    head.setFlags(Qt.ItemFlag.NoItemFlags)
                    self.list.addItem(head)
            item = QListWidgetItem(f"{f.title}. {f.about}")  # read out by screen readers; drawn by the delegate
            item.setData(FEATURE, f)
            self.list.addItem(item)
        self.none.setVisible(not found)
        self._move(1, start=-1)
        self.list.scrollToTop()

    def _move(self, step: int, start: int | None = None) -> None:
        i = (self.list.currentRow() if start is None else start) + step
        while 0 <= i < self.list.count():
            if self.list.item(i).data(FEATURE) is not None:
                self.list.setCurrentRow(i)
                return
            i += step

    def _take(self, item: QListWidgetItem | None) -> None:
        f = item.data(FEATURE) if item is not None else None
        if f is not None:
            self.chosen = f
            self.accept()

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        if watched is self.field and event.type() == QEvent.Type.KeyPress:
            key = event.key()  # type: ignore[attr-defined]
            if key in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                self._move(1 if key == Qt.Key.Key_Down else -1)
                return True
            if key in (Qt.Key.Key_PageDown, Qt.Key.Key_PageUp):
                for _ in range(6):
                    self._move(1 if key == Qt.Key.Key_PageDown else -1)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._take(self.list.currentItem())
                return True
        return super().eventFilter(watched, event)
