"""A row of controls for the window's top row that adapts to the width there is."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme
from .widgets import row


class FitRow(QWidget):
    """A row of controls that gives up the less important ones when it gets narrow.

    ``steps`` are functions, each setting one complete state, from everything shown to the least.
    """

    def __init__(self, *items: Any, steps: Sequence[Callable[[], Any]], least: int = 260):
        super().__init__()
        self._steps, self._least = steps, least
        self._needs: list[int] = []
        self._at = -1
        self.setLayout(row(*items, spacing=theme.S2))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _measure(self) -> None:
        self._needs = []
        for apply in self._steps:
            apply()
            for i in range(self.layout().count()):
                if (w := self.layout().itemAt(i).widget()) is not None:
                    w.updateGeometry()  # its size is remembered, and a change deep inside it would go unnoticed
            self.layout().invalidate()
            self._needs.append(self.layout().sizeHint().width())
        self._at = len(self._steps) - 1

    def refit(self, again: bool = False) -> None:
        """``again``: a text in the row became longer or shorter."""
        if again or not self._needs:
            self._measure()
        at = next((i for i, need in enumerate(self._needs) if need <= self.width()), len(self._steps) - 1)
        if at != self._at:
            self._at = at
            self._steps[at]()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.refit()

    def sizeHint(self) -> QSize:
        return QSize(self._needs[0] if self._needs else 600, theme.CONTROL_H)

    def minimumSizeHint(self) -> QSize:
        return QSize(self._least, theme.CONTROL_H)
