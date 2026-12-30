"""The field of the camera drawn over a deep-sky object, to be moved and turned with the mouse."""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLabel, QSizePolicy, QWidget

from ..planning import framing as fr
from . import theme
from .widgets import Dialog, label

WIDEST = 30.0  # degrees that are shown at most


def view_degrees(size: float | None, width: float | None, rig: fr.Rig, tiles: tuple[int, int] = (1, 1)) -> float:
    """How much sky to show, so that both the object and the camera's field fit when turned."""
    a, b = (s * (1 + (n - 1) * (1 - fr.OVERLAP)) for s, n in zip(rig.sides, tiles, strict=True))
    return min(WIDEST, round(max(math.hypot(a, b) * 1.08, (size or 0) * 1.25) / 60, 2))


class FramingView(QWidget):
    """North is up and east to the left. All places are in arcminutes from the object."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.picture = QPixmap()
        self.rig: fr.Rig | None = None
        self.size_: tuple[float | None, float | None] = (None, None)
        self.span = 60.0  # arcmin from side to side
        self.tiles = (1, 1)
        self.angle = 0.0  # degrees, from north towards east
        self.east = self.north = 0.0  # where the middle of the frame is
        self._from: tuple[QPointF, float, float] | None = None
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setMaximumWidth(480)
        self.setSizePolicy(policy)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setAccessibleName("Your camera's field over the object. Arrow keys move it, plus and minus turn it")
        self.setToolTip("Drag to move the frame, turn the mouse wheel to rotate it")

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        return min(w, self.maximumWidth())  # a layout may ask for more than it gives

    def sizeHint(self) -> QSize:
        return QSize(380, 380)

    def show_object(self, size: float | None, width: float | None, rig: fr.Rig, tiles: tuple[int, int], degrees: float) -> None:
        self.size_, self.rig, self.tiles, self.span = (size, width), rig, tiles, degrees * 60
        self.update()

    def set_picture(self, body: bytes | None) -> None:
        self.picture = QPixmap()
        if body:
            self.picture.loadFromData(body)
        self.update()

    def reset(self, angle: float | None = None) -> None:
        self.east = self.north = 0.0
        self.angle = self.angle if angle is None else angle
        self.changed.emit()
        self.update()

    def turn(self, angle: float) -> None:
        self.angle = angle % 180
        self.changed.emit()
        self.update()

    def _move(self, east: float, north: float) -> None:
        most = self.span / 2
        self.east, self.north = max(-most, min(most, east)), max(-most, min(most, north))
        self.changed.emit()
        self.update()

    # ---- hands ---------------------------------------------------------------------------------
    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._from = event.position(), self.east, self.north
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: Any) -> None:
        if self._from is not None:
            d, k = event.position() - self._from[0], self.span / max(1, self.width())
            self._move(self._from[1] - d.x() * k, self._from[2] - d.y() * k)

    def mouseReleaseEvent(self, _event: Any) -> None:
        self._from = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def wheelEvent(self, event: Any) -> None:
        self.turn(self.angle + (5 if event.angleDelta().y() > 0 else -5))
        event.accept()

    def keyPressEvent(self, event: Any) -> None:
        step = self.span / 50
        moves = {Qt.Key.Key_Left: (step, 0), Qt.Key.Key_Right: (-step, 0), Qt.Key.Key_Up: (0, step), Qt.Key.Key_Down: (0, -step)}
        if event.key() in moves:
            east, north = moves[event.key()]
            self._move(self.east + east, self.north + north)
        elif event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
            self.turn(self.angle + (-5 if event.key() == Qt.Key.Key_Minus else 5))
        else:
            super().keyPressEvent(event)

    # ---- drawing -------------------------------------------------------------------------------
    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        side = min(self.width(), self.height())
        k = side / self.span  # pixels per arcmin
        area = QRectF(0, 0, side, side)
        p.setClipRect(area)
        p.fillRect(area, QColor(theme.VIEW_BG))
        if not self.picture.isNull():
            p.drawPixmap(area, self.picture, QRectF(self.picture.rect()))
        elif self.size_[0]:
            a, b = self.size_[0] * k, (self.size_[1] or self.size_[0]) * k
            p.setPen(QPen(QColor(255, 255, 255, 150), 1.2, Qt.PenStyle.DashLine))
            p.setBrush(QColor(255, 255, 255, 26))
            p.drawEllipse(area.center(), a / 2, b / 2)
        if self.rig is not None:
            w, h = (s * k for s in self.rig.sides)
            p.save()
            p.translate(area.center() + QPointF(-self.east * k, -self.north * k))
            p.rotate(-self.angle)
            p.setBrush(Qt.BrushStyle.NoBrush)
            nx, ny = self.tiles
            for pen in (QPen(QColor(0, 0, 0, 170), 4), QPen(QColor("gold"), 2)):  # readable on any picture
                p.setPen(pen)
                for i in range(nx):
                    for j in range(ny):
                        x, y = ((c - (n - 1) / 2) * s * (1 - fr.OVERLAP) for c, n, s in ((i, nx, w), (j, ny, h)))
                        p.drawRect(QRectF(x - w / 2, y - h / 2, w, h))
            p.restore()
        p.setPen(QColor(255, 255, 255, 190))
        p.drawText(area.adjusted(0, 4, 0, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter, "N")
        p.drawText(area.adjusted(6, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "E")
        if self.hasFocus():
            p.setPen(QPen(QColor(theme.FOCUS), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(area.adjusted(1, 1, -1, -1))
        p.end()


class CameraDialog(Dialog):
    """Choose a set-up found in the user's own photos, or a camera from the list and the telescope's focal length."""

    def __init__(self, parent: QWidget | None, own: list[fr.Rig], now: fr.Rig | None):
        super().__init__(parent, "Your camera and telescope", "", "Use this")
        self.own = own
        self.box = QComboBox()
        self.box.setAccessibleName("Camera")
        for r in own:
            self.box.addItem(f"From your photos: {r.camera}, {r.focal:.0f} mm", r)
        for c in fr.CAMERAS:
            self.box.addItem(c.name, c)
        self.focal = QDoubleSpinBox()
        self.focal.setAccessibleName("Focal length")
        self.focal.setRange(8, 20000)
        self.focal.setDecimals(0)
        self.focal.setSuffix(" mm")
        self.focal.setValue(now.focal if now else 500)
        self.hint: QLabel = label("Focal length of the telescope or lens. It is printed on the tube. With a reducer or Barlow, multiply by its number, for example 0.8.", "dim", wrap=True)
        self.result = label(role="strong", wrap=True)
        for w in (label("Camera", "dim"), self.box, self.hint, self.focal, self.result):
            self.fields.addWidget(w)
        if now is not None and (at := next((i for i in range(self.box.count()) if self._same(self.box.itemData(i), now)), -1)) >= 0:
            self.box.setCurrentIndex(at)
        self.box.currentIndexChanged.connect(self._show)
        self.focal.valueChanged.connect(self._show)
        self._show()

    @staticmethod
    def _same(a: Any, b: fr.Rig) -> bool:
        return a == b or (isinstance(a, fr.Camera) and a.name == b.camera)

    def rig(self) -> fr.Rig:
        c = self.box.currentData()
        return c if isinstance(c, fr.Rig) else fr.Rig(c.name, c.width, c.height, c.pixel, c.focal or self.focal.value())

    def _show(self) -> None:
        c = self.box.currentData()
        ask = isinstance(c, fr.Camera) and c.focal is None
        self.focal.setVisible(ask)
        self.hint.setVisible(ask)
        self.result.setText(f"One picture covers {field_text(self.rig())}.")


def field_text(rig: fr.Rig) -> str:
    a, b = rig.sides
    if max(a, b) >= 60:
        return f"{a / 60:.1f}° by {b / 60:.1f}°"
    return f"{a:.0f}′ by {b:.0f}′"
