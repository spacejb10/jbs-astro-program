"""A day at a glance: one line for each radio source, with a bar while it is above the horizon."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QEvent, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..radio import jupiter
from ..radio.sky import Up
from . import theme
from .sky_events import moment

LINE, TOP, FOOT = 28, 6, 26


def hhmm(jd: float, system: str) -> str:
    return f"{moment(jd + 30 / 86400, system):%H:%M}"


class UpChart(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[Up] = []
        self.storms: list[jupiter.Storm] = []
        self.system = ""
        self.now = 0.0
        self.setMouseTracking(True)
        self.setAccessibleName("When each source is above the horizon in the next 24 hours")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def show_day(self, rows: Sequence[Up], storms: Sequence[jupiter.Storm], now: float, system: str) -> None:
        self.rows, self.storms, self.now, self.system = list(rows), [s for s in storms if s.visible], now, system
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(600, TOP + LINE * max(len(self.rows), 1) + FOOT)

    def minimumSizeHint(self) -> QSize:
        return QSize(320, self.sizeHint().height())

    @property
    def names_width(self) -> float:
        m = QFontMetricsF(theme.ui_font(13))
        return max([m.horizontalAdvance(r.source.name) for r in self.rows] + [60.0]) + 16

    @property
    def tops_width(self) -> float:
        return 92.0 if self.width() > 560 else 0.0

    def x_of(self, jd: float) -> float:
        r, left = self.rows[0], self.names_width
        return left + (jd - r.start) / (r.end - r.start) * (self.width() - left - self.tops_width)

    def paintEvent(self, _event: Any) -> None:
        if not self.rows:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        usual, small = theme.ui_font(13), theme.ui_font(11, tabular=True)
        foot = TOP + LINE * len(self.rows)
        first, last = self.rows[0].start, self.rows[0].end
        left, right = self.x_of(first), self.x_of(last)
        # hours on the clock that is shown, every three hours, or six where it is narrow
        every = 3 if right - left > 420 else 6
        t = moment(first, self.system)
        hour = first + (math.ceil((t.hour + t.minute / 60 + t.second / 3600) / every) * every - (t.hour + t.minute / 60 + t.second / 3600)) / 24
        p.setFont(small)
        while hour <= last:
            x = self.x_of(hour)
            p.setPen(QPen(QColor(theme.PLOT_GRID), 1))
            p.drawLine(int(x), TOP, int(x), foot)
            p.setPen(QColor(theme.TEXT_DIM))
            if left + 48 < x < right - 14:
                p.drawText(QRectF(x - 30, foot + 4, 60, 18), Qt.AlignmentFlag.AlignCenter, hhmm(hour, self.system))
            hour += every / 24
        p.drawText(QRectF(left, foot + 4, 40, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "now")
        for i, r in enumerate(self.rows):
            y = TOP + i * LINE
            p.setFont(usual)
            p.setPen(QColor(theme.TEXT if not r.never else theme.TEXT_FAINT))
            p.drawText(QRectF(0, y, left - 8, LINE), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, r.source.name)
            track = QRectF(left, y + 8, right - left, LINE - 16)
            p.setPen(QPen(QColor(theme.LINE_STRONG), 1) if theme.STRONG else Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SURFACE))
            p.drawRoundedRect(track, 4, 4)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.PLOT_SERIES[0]))
            for a, b in r.spans:
                p.drawRoundedRect(QRectF(self.x_of(a), track.top(), max(self.x_of(b) - self.x_of(a), 2), track.height()), 4, 4)
            if r.source.key == "jupiter":
                p.setBrush(QColor(theme.PLOT_SERIES[1]))
                for s in self.storms:
                    a, b = max(s.begin, first), min(s.end, last)
                    if b > a:
                        p.drawRoundedRect(QRectF(self.x_of(a), track.top() - 3, max(self.x_of(b) - self.x_of(a), 3), track.height() + 6), 3, 3)
            if self.tops_width:
                p.setFont(small)
                p.setPen(QColor(theme.TEXT_DIM))
                p.drawText(QRectF(right + 8, y, self.tops_width - 8, LINE), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                           "not up" if r.never else f"up to {r.top:.0f}°")  # fmt: skip

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip and self.rows:
            i = int((event.pos().y() - TOP) // LINE)  # type: ignore[attr-defined]
            if 0 <= i < len(self.rows):
                QToolTip.showText(event.globalPos(), self.words(self.rows[i]), self)  # type: ignore[attr-defined]
            else:
                QToolTip.hideText()
            return True
        return super().event(event)

    def words(self, r: Up) -> str:
        if r.never:
            when = "Does not rise at your place in this time."
        elif r.always:
            when = f"Up all the time, highest at {hhmm(r.top_at, self.system)}, {r.top:.0f}°."
        else:
            when = "Up " + " and ".join(f"{hhmm(a, self.system)} to {hhmm(b, self.system)}" for a, b in r.spans) + f". Highest at {hhmm(r.top_at, self.system)}, {r.top:.0f}°."
        return f"{r.source.name}. {when} {r.source.about}"
