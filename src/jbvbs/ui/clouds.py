"""The minstfarlig mode: clouds in front of everything, as on every clear night that was planned. Only drawn on the window.

With it come a guiding graph and a sensor tilt that nobody wants to see. Both are made up, say so, and have nothing to do with the user's data.
Pictures, measurements and exports never see any of it, and every click goes through.
"""

from __future__ import annotations

import math
import random

from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QMovie,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QLabel, QWidget

from . import kit, theme
from .palettes import PLANETS

KEY = "minstfarlig"  # the last switch in Settings, Application
SWITCH = "minstfarligSwitch"  # object name of that switch with its text: nothing may cover it, or it could not be found again
FLAG = (160, 100)  # 16 to 10, as the flag is
MENU = 200  # px: the menu at the left, which must stay readable
MANY = 30
STEP = 500  # milliseconds between two moves: slow enough to leave the processor cool
PUFFS = ((0.20, 0.66, 0.17), (0.38, 0.44, 0.24), (0.60, 0.40, 0.27), (0.79, 0.62, 0.19), (0.50, 0.68, 0.22))  # x, y, radius in widths


def draw_cloud(width: int, dots: float) -> QPixmap:
    height = round(width * 0.56)
    out = QPixmap(round(width * dots), round(height * dots))
    out.setDevicePixelRatio(dots)
    out.fill(Qt.GlobalColor.transparent)
    shape = QPainterPath()
    shape.setFillRule(Qt.FillRule.WindingFill)
    for x, y, r in PUFFS:
        shape.addEllipse(QPointF(x * width, y * height), r * width * 0.9, r * width * 0.82)
    shape.addRoundedRect(QRectF(0.08 * width, 0.62 * height, 0.84 * width, 0.3 * height), 0.14 * height, 0.14 * height)
    shade = QLinearGradient(0, 0, 0, height)
    for at, name in ((0.0, "INK"), (0.55, "MOON"), (1.0, "FAINT")):
        c = QColor(PLANETS[name])
        c.setAlpha(225)
        shade.setColorAt(at, c)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setClipRect(QRectF(0, 0, width, 0.92 * height))
    p.fillPath(shape.simplified(), shade)
    p.end()
    return out


class Panel(QWidget):
    """A small dark window that lets clicks through."""

    SIZE = (330, 190)
    title = ""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.resize(*self.SIZE)
        self.luck = random.Random()

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        back = QColor(PLANETS["SKY"])
        back.setAlpha(235)
        p.setBrush(back)
        p.setPen(QPen(QColor(PLANETS["FAINT"]), 1))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 7, 7)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setFont(theme.ui_font(12))
        self.say(p, 8, self.title, "INK")
        self.draw(p)
        p.end()

    def say(self, p: QPainter, y: float, text: str, color: str, side: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft) -> None:
        p.setPen(QColor(PLANETS[color]))
        p.drawText(QRectF(12, y, self.width() - 24, 20), int(side), text)

    def draw(self, p: QPainter) -> None:
        raise NotImplementedError


class BadGuiding(Panel):
    """Two lines that jump about, and now and then leave altogether."""

    title = "minstfarlig guiding"
    POINTS = 60

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.lines = [[0.0] * self.POINTS for _ in range(2)]
        for _ in range(self.POINTS):
            self.go_on()

    def go_on(self) -> None:
        for line in self.lines:
            jump = self.luck.choice((-1, 1)) * self.luck.uniform(14, 24) if self.luck.random() < 0.07 else 0.0
            line.append(max(-26.0, min(26.0, 0.72 * line[-1] + self.luck.gauss(0, 4.5) + jump)))
            del line[0]
        self.update()

    def draw(self, p: QPainter) -> None:
        w, middle, tall = self.width() - 24, 98.0, 58.0
        p.setPen(QPen(QColor(PLANETS["FAINT"]), 0.6, Qt.PenStyle.DotLine))
        for k in (-1, -0.5, 0, 0.5, 1):
            p.drawLine(QPointF(12, middle + k * tall), QPointF(12 + w, middle + k * tall))
        for line, color in zip(self.lines, ("EUROPA", "GANYMEDE"), strict=True):
            path = QPainterPath()
            for i, v in enumerate(line):
                at = QPointF(12 + w * i / (self.POINTS - 1), middle - v / 26 * tall)
                path.lineTo(at) if i else path.moveTo(at)
            p.strokePath(path, QPen(QColor(PLANETS[color]), 1.6))
        ra, dec = (math.sqrt(sum(v * v for v in line) / self.POINTS) for line in self.lines)
        self.say(p, 164, f"RA {ra:.1f}″", "EUROPA")
        self.say(p, 164, f"Dec {dec:.1f}″", "GANYMEDE", Qt.AlignmentFlag.AlignHCenter)
        self.say(p, 164, f"Total {math.hypot(ra, dec):.1f}″", "INK", Qt.AlignmentFlag.AlignRight)
        self.say(p, 8, "Star lost" if max(abs(line[-1]) for line in self.lines) > 15 else "“Guiding”", "OLD", Qt.AlignmentFlag.AlignRight)


class BadTilt(Panel):
    """A sensor that should be a rectangle."""

    title = "minstfarlig sensor tilt"
    CORNERS = ((78, 58, "9.8"), (276, 34, "14.2"), (236, 140, "2.1"), (104, 154, "6.6"))  # x, y, star size

    def draw(self, p: QPainter) -> None:
        p.setPen(QPen(QColor(PLANETS["FAINT"]), 1, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(95, 46, 140, 94))  # as it should be
        spots = [QPointF(x, y) for x, y, _ in self.CORNERS]
        p.setPen(QPen(QColor(PLANETS["OLD"]), 2))
        p.drawPolygon(QPolygonF(spots))
        middle = QPointF(165, 93)
        p.setPen(QPen(QColor(PLANETS["OLD"]), 1))
        for s in spots:
            p.drawLine(middle, s)
        p.setPen(QColor(PLANETS["INK"]))
        for s, (_, _, size) in zip(spots, self.CORNERS, strict=True):
            left = s.x() < middle.x()
            p.drawText(QRectF(s.x() - 46 if left else s.x() + 6, s.y() - 10, 40, 20), int(Qt.AlignmentFlag.AlignRight if left else Qt.AlignmentFlag.AlignLeft), size)
        self.say(p, 164, "Tilt 576 %", "GANYMEDE")
        self.say(p, 164, "Extreme", "OLD", Qt.AlignmentFlag.AlignRight)


class Crash(QLabel):
    """A short clip of a game. It plays only while the window is in front."""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clip = QMovie(str(theme.ASSET_ROOT / "minstfarlig.gif"), parent=self)
        self.setMovie(self.clip)
        self.clip.jumpToFrame(0)
        self.resize(self.clip.currentPixmap().size())

    def play(self, on: bool) -> None:
        if on != (self.clip.state() == QMovie.MovieState.Running):
            self.clip.start() if on else self.clip.stop()


class Flag(QWidget):
    """The Swedish flag: fields of 5, 2 and 9 across, and 4, 2 and 4 down."""

    BLUE, YELLOW = QColor(0, 106, 167), QColor(254, 204, 2)

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.resize(*FLAG)

    def paintEvent(self, _event: QPaintEvent) -> None:
        w, h = self.width(), self.height()
        p = QPainter(self)
        p.fillRect(self.rect(), self.BLUE)
        p.fillRect(QRectF(w * 5 / 16, 0, w * 2 / 16, h), self.YELLOW)
        p.fillRect(QRectF(0, h * 4 / 10, w, h * 2 / 10), self.YELLOW)
        p.end()


class Clouds(QObject):
    """Belongs to a window and drifts over it."""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.window = window
        self.clouds: list[tuple[QLabel, float]] = []
        luck = random.Random()
        for i in range(MANY):
            wide = luck.randint(190, 400)
            c = QLabel(window)
            c.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            c.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            c.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            c.setPixmap(draw_cloud(wide, window.devicePixelRatioF()))
            c.adjustSize()
            # spread over the window, one in each of six columns and five rows
            x, y = (i % 6 + luck.random() * 0.7) / 6, (i // 6 % 5 + luck.random() * 0.6) / 5
            c.move(round(x * window.width()) - wide // 4, round(y * window.height()))
            c.show()
            self.clouds.append((c, luck.choice((2, 2, 3))))
        self.guiding, self.tilt = BadGuiding(window), BadTilt(window)
        self.crash = Crash(window)
        self.flag = Flag(window)
        self.panels: tuple[QWidget, ...] = (self.guiding, self.tilt, self.crash, self.flag)
        for panel in self.panels:
            panel.show()
        self._place()
        self._timer = QTimer(self, interval=STEP)
        self._timer.timeout.connect(self.drift)
        self._timer.start()
        window.installEventFilter(self)
        self.to_front()

    def to_front(self) -> None:
        """New parts of the window would otherwise lie on top."""
        for w in (*(c for c, _ in self.clouds), *self.panels):
            w.raise_()

    def _switch(self) -> QRect:
        """Where the switch of this mode is on the window. Empty while it is not to be seen."""
        switch = self.window.findChild(QWidget, SWITCH)
        if switch is None or not switch.isVisible():
            return QRect()
        seen = switch.visibleRegion().boundingRect()  # without what is scrolled away
        return QRect(switch.mapTo(self.window, seen.topLeft()), seen.size()) if not seen.isEmpty() else QRect()

    def _place(self) -> None:
        """The graphs one above the other at the right, the clip to their left, in the lower corner, or in the upper one if the switch
        would be covered. The flag in the other corner, beside the menu. What still covers the switch is hidden for as long."""
        switch, w, h = self._switch(), self.window.width(), self.window.height()
        self.flag.move(MENU + 16, h - self.flag.height() - 24)
        for low in (True, False):
            right, y = w - self.guiding.width() - 24, 24
            for panel in (self.guiding, self.tilt):
                panel.move(right, h - y - panel.height() if low else y + 40)
                y += panel.height() + 12
            self.crash.move(right - self.crash.width() - 12, h - self.crash.height() - 36 if low else 64)
            if not any(panel.geometry().intersects(switch) for panel in (self.guiding, self.tilt, self.crash)):
                break
        for thing in (*(c for c, _ in self.clouds), *self.panels):
            thing.setVisible(not thing.geometry().intersects(switch))

    def drift(self) -> None:
        watched = self.window.isActiveWindow() and not self.window.isMinimized()
        self.crash.play(watched)
        if not watched:
            return  # nobody looks
        self.guiding.go_on()
        for c, speed in self.clouds:
            x = c.x() + speed
            c.move(-c.width() if x > self.window.width() else x, min(c.y(), max(0, self.window.height() - c.height() // 2)))
        self._place()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ChildAdded:
            QTimer.singleShot(0, self, self.to_front)
        elif event.type() == QEvent.Type.Resize:
            self._place()
        return False

    def clear(self) -> None:
        self._timer.stop()
        self.crash.play(False)
        self.window.removeEventFilter(self)
        for w in (*(c for c, _ in self.clouds), *self.panels):
            w.hide()
            w.deleteLater()
        self.clouds = []
        self.deleteLater()


def over(window: QWidget) -> Clouds | None:
    return next((c for c in window.findChildren(Clouds, options=Qt.FindChildOption.FindDirectChildrenOnly) if c.clouds), None)


def set_cloudy(window: QWidget, on: bool) -> None:
    there = over(window)
    if on and there is None:
        Clouds(window)
    elif not on and there is not None:
        there.clear()


def as_left(window: QWidget) -> None:
    """As it was when the application was last closed."""
    if kit.recall(KEY, False):
        set_cloudy(window, True)


__all__ = ["KEY", "Clouds", "as_left", "over", "set_cloudy"]
