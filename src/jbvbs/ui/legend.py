"""A legend beside a graph instead of on top of it, so that it never hides a measurement."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme


@dataclass(frozen=True, slots=True)
class Key:
    text: str
    color: str
    kind: str = "point"  # point | hollow | ring | line | band | bar
    symbol: str = "o"  # pyqtgraph symbol name, for points


class Legend(QWidget):
    ROW, SWATCH, GAP = 20, 16, 18

    def __init__(self) -> None:
        super().__init__()
        self.keys: list[Key] = []
        self.setFont(theme.ui_font(12, tabular=True))
        policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def set_keys(self, keys: Sequence[Key]) -> None:
        self.keys = list(keys)
        self.setAccessibleName("Legend: " + "; ".join(k.text for k in self.keys))
        self.setVisible(bool(self.keys))
        self._fit()
        self.update()

    def _places(self, width: int) -> list[tuple[int, int, int]]:
        """(x, y, text width) of every entry, wrapping where the next one does not fit."""
        fm, x, y, out = QFontMetricsF(self.font()), 0, 0, []
        for k in self.keys:
            w = min(ceil(fm.horizontalAdvance(k.text)) + 2, max(40, width - self.SWATCH - 6))
            full = self.SWATCH + 6 + w
            if x and x + full > width:
                x, y = 0, y + self.ROW
            out.append((x, y, w))
            x += full + self.GAP
        return out

    def heightForWidth(self, width: int) -> int:
        places = self._places(max(1, width))
        return places[-1][1] + self.ROW if places else 0

    def _fit(self) -> None:
        self.setFixedHeight(self.heightForWidth(self.width()))

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._fit()

    def sizeHint(self) -> QSize:
        return QSize(200, self.heightForWidth(max(200, self.width())))

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        fm = QFontMetricsF(self.font())
        for k, (x, y, w) in zip(self.keys, self._places(self.width()), strict=True):
            draw_swatch(p, QRectF(x, y, self.SWATCH, self.ROW), k)
            p.setPen(QColor(theme.TEXT_DIM))
            text = fm.elidedText(k.text, Qt.TextElideMode.ElideRight, w)
            p.drawText(QRectF(x + self.SWATCH + 6, y, w + 2, self.ROW), int(Qt.AlignmentFlag.AlignVCenter), text)


def draw_swatch(p: QPainter, box: QRectF, k: Key) -> None:
    from pyqtgraph.graphicsItems.ScatterPlotItem import Symbols

    color, middle = QColor(k.color), box.center()
    p.save()
    if k.kind == "line":
        p.setPen(QPen(color, 2))
        p.drawLine(QPointF(box.left(), middle.y()), QPointF(box.right(), middle.y()))
    elif k.kind in ("band", "bar"):
        color.setAlphaF(0.3 if k.kind == "band" else 1.0)
        h = 12 if k.kind == "band" else 8
        p.fillRect(QRectF(box.left(), middle.y() - h / 2, box.width(), h), color)
    else:
        size = 13 if k.kind == "ring" else 9
        p.translate(middle)
        p.scale(size, size)
        pen = QPen(color, 1.4 / size)
        p.setPen(Qt.PenStyle.NoPen if k.kind == "point" else pen)
        p.setBrush(color if k.kind == "point" else Qt.BrushStyle.NoBrush)
        p.drawPath(Symbols["o" if k.kind == "ring" else k.symbol])
    p.restore()
