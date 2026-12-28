"""The whole sky in the light of hydrogen, with the Milky Way along the middle. A click or the arrow keys choose a spot."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..radio import hydrogen as hy
from . import theme
from .waterfall import COLOURS

NAMED = (("Centre of the Milky Way", 0.0, 0.0), ("Cygnus", 80.0, 0.0), ("Andromeda galaxy", 121.17, -21.57), ("Orion", 209.0, -19.4),
         ("Large Magellanic Cloud", 280.47, -32.89), ("Outer Milky Way", 180.0, 0.0))  # fmt: skip


def read_sheet(path: str) -> np.ndarray | None:
    q = QImage(path)
    if q.isNull():
        return None
    q = q.convertToFormat(QImage.Format.Format_Grayscale8)
    return np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())[:, : q.width()].astype(np.float32)


def coloured(sheet: np.ndarray) -> np.ndarray:
    """The map as colours, for a worker thread. Faint gas is lifted, or only the plane of the Milky Way would show."""
    m = hy.sky_map(sheet, 1400)
    level = np.clip(np.nan_to_num(m) / 255, 0, 1) ** 0.42
    table = pg.colormap.get(COLOURS).getLookupTable(nPts=256, alpha=False)
    out = np.zeros((*m.shape, 4), np.uint8)
    out[..., :3] = table[(level * 255).astype(np.uint8)]
    out[..., 3] = np.where(np.isfinite(m), 255, 0)
    return np.ascontiguousarray(out)


class HydrogenMap(QWidget):
    chosen = Signal(float, float)  # galactic longitude and latitude

    def __init__(self) -> None:
        super().__init__()
        self.picture: QPixmap | None = None
        self.at: tuple[float, float] | None = None
        self.hover: tuple[float, float] | None = None
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Map of the hydrogen in the whole sky. Arrow keys move the mark, Enter shows its hydrogen.")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(800, 380)

    def set_picture(self, rgba: np.ndarray) -> None:
        h, w = rgba.shape[:2]
        self.picture = QPixmap.fromImage(QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy())
        self.update()

    def set_at(self, lon: float, lat: float) -> None:
        self.at = (lon % 360, max(-90.0, min(90.0, lat)))
        self.update()

    def oval(self) -> QRectF:
        w = min(self.width() - 16.0, (self.height() - 16.0) * 2)
        return QRectF((self.width() - w) / 2, (self.height() - w / 2) / 2, w, w / 2)

    def point(self, lon: float, lat: float) -> QPointF:
        x, y = hy.to_map(lon, lat)
        r = self.oval()
        return QPointF(r.center().x() + x * r.width() / 2, r.center().y() - y * r.height() / 2)

    def sky_at(self, p: QPointF) -> tuple[float, float] | None:
        r = self.oval()
        lon, lat = hy.from_map(np.array((p.x() - r.center().x()) / (r.width() / 2)), np.array((r.center().y() - p.y()) / (r.height() / 2)))
        return (float(lon), float(lat)) if np.isfinite(lon) else None

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        r = self.oval()
        path = QPainterPath()
        path.addEllipse(r)
        p.fillPath(path, QColor(theme.SURFACE))
        if self.picture is not None:
            p.drawPixmap(r, self.picture, QRectF(self.picture.rect()))
        p.setPen(QPen(QColor(theme.FOCUS if self.hasFocus() else theme.LINE_STRONG), 2 if self.hasFocus() else 1))
        p.drawPath(path)
        if self.picture is not None:
            p.setFont(theme.ui_font(12))
            m = QFontMetricsF(p.font())
            for name, lon, lat in NAMED if r.width() > 520 else NAMED[:1]:
                if lon == 180.0:
                    continue
                q = self.point(lon, lat)
                wide = m.horizontalAdvance(name)
                box = QRectF(q.x() - wide / 2 - 5, q.y() + 9, wide + 10, 19)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(0, 0, 0, 170))
                p.drawRoundedRect(box, 4, 4)
                p.setPen(QColor(255, 255, 255))
                p.drawText(box, Qt.AlignmentFlag.AlignCenter, name)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(q, 4, 4)
        if self.at is not None:
            q = self.point(*self.at)
            for color, width in ((QColor(0, 0, 0), 5), (QColor(255, 255, 255), 2)):  # to be seen on any colour of the map
                p.setPen(QPen(color, width))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(q, 10, 10)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p.drawLine(QPointF(q.x() + 10 * dx, q.y() + 10 * dy), QPointF(q.x() + 17 * dx, q.y() + 17 * dy))

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.picture is not None and (s := self.sky_at(event.position())):
            self.set_at(*s)
            self.chosen.emit(*s)

    def mouseMoveEvent(self, event: Any) -> None:
        s = self.sky_at(event.position())
        self.setToolTip("" if s is None else f"Galactic longitude {s[0]:.0f}°, latitude {s[1]:+.0f}°. Click to see its hydrogen.")

    def keyPressEvent(self, event: Any) -> None:
        move = {Qt.Key.Key_Left: (2, 0), Qt.Key.Key_Right: (-2, 0), Qt.Key.Key_Up: (0, 2), Qt.Key.Key_Down: (0, -2)}.get(event.key())
        if move is not None:
            lon, lat = self.at or (0.0, 0.0)
            self.set_at(lon + move[0], lat + move[1])
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.at is not None:
            self.chosen.emit(*self.at)
        else:
            super().keyPressEvent(event)
