"""One choice out of a few, shown as a row of buttons, as a submenu, or as both at once."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import QMenu, QPushButton, QSizePolicy, QTableView, QWidget

from . import kit
from .rows import RowsModel
from .widgets import button, row


class Choice(QObject):
    """Holds the chosen key. With ``memory`` it is remembered between sessions."""

    changed = Signal()  # the user chose something else
    updated = Signal()  # what the controls show is out of date

    def __init__(self, title: str, items: Sequence[tuple[Any, str]], memory: str = "", default: Any = None):
        super().__init__()
        self.title, self._memory = title, memory
        self.items = list(items)
        self.reasons: dict[Any, str] = {}  # key -> why it cannot be chosen now
        self.key = self.items[0][0] if default is None else default
        if memory and (kept := kit.recall(memory)) in dict(self.items):
            self.key = kept

    @property
    def text(self) -> str:
        return dict(self.items).get(self.key, "")

    def set(self, key: Any) -> None:
        """Without telling the page, and without remembering it."""
        self.key = key
        self.updated.emit()

    def set_items(self, items: Sequence[tuple[Any, str]]) -> None:
        self.items = list(items)
        if self.key not in dict(self.items):
            self.key = self.items[0][0]
        self.updated.emit()

    def allow(self, key: Any, on: bool, reason: str = "") -> None:
        if on:
            self.reasons.pop(key, None)
        else:
            self.reasons[key] = reason
        self.updated.emit()

    def pick(self, key: Any) -> None:
        if key == self.key or key in self.reasons:
            self.updated.emit()  # puts a button that was pressed again back in place
            return
        self.key = key
        if self._memory:
            kit.remember(self._memory, key)
        self.updated.emit()
        self.changed.emit()


class Segments(QWidget):
    """The choice as buttons side by side. One that cannot be used says why in its tooltip."""

    def __init__(self, choice: Choice):
        super().__init__()
        self.choice = choice
        self.buttons: dict[Any, QPushButton] = {}
        for key, text in choice.items:
            b = button(text, lambda k=key: choice.pick(k), "quiet")
            b.setCheckable(True)
            self.buttons[key] = b
        self.setLayout(row(*self.buttons.values(), spacing=2))
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setAccessibleName(choice.title)
        choice.updated.connect(self._show)
        self._show()

    def _show(self) -> None:
        for key, b in self.buttons.items():
            b.setChecked(key == self.choice.key)
            b.setEnabled(key not in self.choice.reasons)
            b.setToolTip(self.choice.reasons.get(key, ""))


class ChoiceMenu(QMenu):
    """The choice as a submenu whose title says what is chosen now."""

    def __init__(self, choice: Choice, parent: QWidget):
        super().__init__(parent)
        self.choice = choice
        self.setToolTipsVisible(True)
        self._group = QActionGroup(self)
        choice.updated.connect(self._show)
        self._show()

    def _show(self) -> None:
        c = self.choice
        self.setTitle(f"{c.title}: {c.text}")
        self.setEnabled(len(c.items) > 1)
        self.clear()
        for key, text in c.items:
            a = self.addAction(text)
            a.setCheckable(True)
            a.setChecked(key == c.key)
            a.setEnabled(key not in c.reasons)
            a.setToolTip(c.reasons.get(key, ""))
            self._group.addAction(a)
            a.triggered.connect(lambda _checked=False, k=key: c.pick(k))


def usual_order(table: QTableView) -> None:
    """Forget a sorting by column, so that the rows keep the order in which they are handed over."""
    model = table.model()
    assert isinstance(model, RowsModel)
    model._sort = None
    table.horizontalHeader().blockSignals(True)
    table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
    table.horizontalHeader().blockSignals(False)
