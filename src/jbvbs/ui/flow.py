"""A row of controls that continues on the next line when the window is too narrow."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme


class FlowRow(QWidget):
    def __init__(self, *items: QWidget, spacing: int = theme.S2):
        super().__init__()
        self.items: Sequence[QWidget] = items
        self._gap = spacing
        for w in items:
            w.setParent(self)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def _arrange(self, width: int) -> int:
        """Place the children and return the height used. Items of a line are centred on each other."""
        lines: list[list[QWidget]] = [[]]
        x = 0
        for w in self.items:
            if w.isHidden():
                continue
            need = w.sizeHint().width()
            if lines[-1] and x + need > width:
                lines.append([])
                x = 0
            lines[-1].append(w)
            x += need + self._gap
        y = 0
        for line in lines:
            height = max((w.sizeHint().height() for w in line), default=0)
            x = 0
            for w in line:
                size = w.sizeHint()
                w.setGeometry(x, y + (height - size.height()) // 2, min(size.width(), width), size.height())
                x += size.width() + self._gap
            y += height + self._gap
        return max(0, y - self._gap)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.arrange()

    def arrange(self) -> None:
        self.setFixedHeight(self._arrange(self.width()))

    def sizeHint(self) -> QSize:
        return QSize(sum(w.sizeHint().width() + self._gap for w in self.items), theme.CONTROL_H)

    def minimumSizeHint(self) -> QSize:
        return QSize(60, theme.CONTROL_H)
