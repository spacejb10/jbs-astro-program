"""Line icons drawn from path data, so the application ships no third-party artwork."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from ..core import brand
from . import theme

# 24 x 24 viewBox, stroked paths.
_PATHS: dict[str, str] = {
    # pages
    "dashboard": "M4 18a8.5 8.5 0 1 1 16 0M12 15l4-5M4 18h16",
    "datasets": "M12 4l8 4-8 4-8-4zM4 12l8 4 8-4M4 16l8 4 8-4",
    "viewer": "M4 5h16v14H4zM8.5 10.5a1 1 0 1 0 0-.01M4 17l5-4 3 2.5 4-4.5 4 4",
    "blink": "M8 8V4.500h12V16h-4M4 8h12v11.500H4zM8 11l5 2.800-5 2.700z",
    "analysis": "M3 13h4l2.5-7 4 13 2.5-6h5",
    "candidates": "M12 4v4M12 16v4M4 12h4M16 12h4M12 12h.01M12 6.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11",
    "lightcurves": "M4 4v16h16M7.5 9h.01M10 9.5h.01M12.5 14h.01M15 14.5h.01M17.5 9h.01M20 9.5h.01",
    "timeline": "M4 12h16M7 9v6M12 7v10M17 9v6",
    "reports": "M6 3.5h8l4 4V20.5H6zM14 3.5v4h4M9 12h6M9 15.5h6",
    "settings": "M4 7h9M17 7h3M15 5v4M4 12h3M11 12h9M9 10v4M4 17h7M15 17h5M13 15v4",
    "home": "M4 11l8-7 8 7M6 9.5V20h12V9.5M10 20v-6h4v6",
    # sections of the home screen
    "galaxy": "M12 12h.01M12 7.5a4.5 4.5 0 0 1 4.5 4.5c0 5-5 8.5-11 7M12 16.5A4.5 4.5 0 0 1 7.5 12c0-5 5-8.5 11-7",
    "planet": "M12 6.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11M17.300 9.700c2.700-.5 4.300-.3 4.500.4.4 1.400-4 3.800-9.500 5.200s-10 1.500-10.400.1c-.2-.8 1.700-2 4.600-3.100",
    "sun": "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6L7 7M17 17l1.4 1.4M5.6 18.4L7 17M17 7l1.4-1.4",
    "moon": "M19.5 14.500A8 8 0 0 1 9.500 4.500 8 8 0 1 0 19.500 14.500z",
    "radio": "M5 8a9 9 0 0 0 11 11zM10.500 13.500l4-4M15 4.500a4.500 4.500 0 0 1 4.500 4.500M15 9h.01M8 17.500L6.500 21h6",
    # actions
    "pause": "M9 6v12M15 6v12",
    "flip": "M12 4v16M8.500 8l-4 4 4 4M15.500 8l4 4-4 4",
    "chevron-right": "M9.5 7l5 5-5 5",
    "chevron-down": "M7 9.5l5 5 5-5",
    "zoom-in": "M10.5 5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11M15 15l4.5 4.5M10.5 8v5M8 10.5h5",
    "zoom-out": "M10.5 5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11M15 15l4.5 4.5M8 10.5h5",
    "fullscreen": "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5",
    "adjust": "M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16M12 4v16M12 8h5.5M12 12h8M12 16h5.5",
    "marks": "M12 3v5M12 16v5M3 12h5M16 12h5",
    "tag": "M4 5h8l8 8-7 7-9-9zM8 9h.01",
    "check": "M5 12.5l4.5 4.5L19 7.5",
    "done": "M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16M8.5 12.2l2.5 2.5 4.5-5",
    "flag": "M6 21V4M6 5h11l-2 3.5 2 3.5H6",
    "clock": "M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16M12 7.5V12l3 2",
    "play": "M7.5 5l11 7-11 7z",
    "more": "M6 12h.01M12 12h.01M18 12h.01",
    "panel": "M4 5h16v14H4zM14.5 5v14",
    "export": "M12 4v11M8 11l4 4 4-4M5 19.5h14",
    "refresh": "M19 12a7 7 0 1 1-2-4.9M17.5 3.5v4h-4",
    "columns": "M4 5h16v14H4zM9.5 5v14M14.5 5v14",
    "graphs": "M4 4.5h16v6.5H4zM4 14h7v5.5H4zM14 14h6v5.5h-6z",
    "events": "M4 6h16v14H4zM4 10h16M8 3.5v4M16 3.5v4M12 12.2l.9 1.9 2 .2-1.5 1.4.4 2-1.8-1-1.8 1 .4-2-1.5-1.4 2-.2z",
    "telescope": "M4 14.5l12-7 2 3.5-12 7zM11.5 14.5L9 21M12 14l3 7M17 6.5l2-1 2.5 4.5-2 1",
    "book": "M5 4.5h11.5a2 2 0 0 1 2 2V20H7a2 2 0 0 1-2-2zM5 17.5a2 2 0 0 1 2-1.5h11.5",
    "ruler": "M3.5 15.5l12-12 5 5-12 12zM7 12l2 2M10 9l2 2M13 6l2 2",
    "bulb": "M9 17h6M10 20h4M12 4a5.5 5.5 0 0 0-3 10v3h6v-3a5.5 5.5 0 0 0-3-10",
    "plus": "M12 5v14M5 12h14",
    "pencil": "M5 19l1-4L16 5l3 3L9 18z",
    "trash": "M5 7h14M10 7V4.5h4V7M7 7l1 12.5h8L17 7M10.5 10.5v5.5M13.5 10.5v5.5",
    "folder": "M3.5 6h6l2 2.5h9V19h-17z",
    "file": "M7 3.5h7l4 4v13H7zM14 3.5v4h4",
    "previous": "M14.5 6l-6 6 6 6",
    "next": "M9.5 6l6 6-6 6",
    "back": "M10 6l-6 6 6 6M4 12h16",
    "close": "M6 6l12 12M18 6L6 18",
    "search": "M10.5 5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11M15 15l4.5 4.5",
    "fit": "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
    "warning": "M12 4.5l8.5 15h-17zM12 10v4.5M12 17v.01",
    "error": "M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16M12 8v5M12 16v.01",
    "help": "M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16M9.7 10a2.3 2.3 0 1 1 3.300 2.100c-.7.4-1 .8-1 1.600M12 16.200v.01",
    "info": "M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16M12 11v5M12 8v.01",
}  # fmt: skip


def names() -> list[str]:
    return list(_PATHS)


@lru_cache(maxsize=256)
def pixmap(name: str, color: str, size: int = 20, ratio: float = 2.0) -> QPixmap:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="{_PATHS[name]}"/></svg>'
    )
    pm = QPixmap(round(size * ratio), round(size * ratio))
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(0, 0, pm.width(), pm.height()))
    painter.end()
    pm.setDevicePixelRatio(ratio)
    return pm


def icon(name: str, color: str | None = None, active: str | None = None) -> QIcon:
    """An icon that brightens when checked or hovered and fades when disabled."""
    color, active = color or theme.TEXT_DIM, active or theme.TEXT
    ic = QIcon()
    for mode, c in (
        (QIcon.Mode.Normal, color),
        (QIcon.Mode.Active, active),
        (QIcon.Mode.Disabled, theme.DISABLED),
    ):
        ic.addPixmap(pixmap(name, c), mode, QIcon.State.Off)
    ic.addPixmap(pixmap(name, theme.ACCENT_HOVER), QIcon.Mode.Normal, QIcon.State.On)
    return ic


def app_pixmap(size: int) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(QByteArray(brand.mark_svg(size).encode())).render(p, QRectF(0, 0, size, size))
    p.end()
    return pm


def app_icon() -> QIcon:
    ic = QIcon()
    for size in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        ic.addPixmap(app_pixmap(size))
    return ic
