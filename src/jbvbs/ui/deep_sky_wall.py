"""The galaxy wall: one card per galaxy, cut out of the picture. Also draws the whole page as one PNG."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QPersistentModelIndex,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QAbstractItemView, QListView, QStyle, QStyledItemDelegate

from ..catalogues import deepsky as ds
from ..catalogues import distance as dist
from ..core.errors import JbvbsError
from . import palettes, theme
from .deep_sky_scene import crop, image_of, paint_names
from .viewer_scene import _curves
from .widgets import plain_tip, sort_missing_last

NOT_KNOWN = "Not known"
FURTHEST = "Furthest visible here"
CROP, CROP_HEIGHT = 172, 124  # wide enough for the captions; a galaxy fills at most 0.6 of its cut-out
CARD = QSize(CROP + 18, CROP_HEIGHT + 104)
SORTS = (("distance", "Distance"), ("size", "Size"), ("brightness", "Brightness"))
SEEN_SHORT = {"seen": "visible here", "not seen": "not visible here", "unsure": "hidden or unsure", "": "not checked"}


ALL, SEEN = "all", "seen"
FILTERS = ((ALL, "All targets"), (ds.GALAXY, "Galaxies"), (SEEN, "Visible galaxies"), (ds.NEBULA, "Nebulae"), (ds.CLUSTER, "Star clusters"),
           (ds.QUASAR, "Quasars"), (ds.STAR, "Stars"))  # fmt: skip
STARS = (ds.STAR, ds.OTHER)


def pick(things: Sequence[ds.Thing], key: str) -> list[ds.Thing]:
    """The targets of one filter. Stars have their own, because thousands of them would bury everything else."""
    if key == ALL:
        return [t for t in things if t.kind not in STARS]
    if key == SEEN:
        return [t for t in things if t.kind == ds.GALAXY and t.seen == "seen"]
    return [t for t in things if t.kind in (STARS if key == ds.STAR else (key,))]


def sort_targets(things: Sequence[ds.Thing], by: str, reverse: bool = False) -> list[ds.Thing]:
    """Furthest, largest on the picture or brightest first. What is not known always comes last."""
    keys: dict[str, tuple[Callable[[ds.Thing], Any], bool]] = {
        "distance": (lambda t: t.distance.years if t.distance else None, True), "size": (lambda t: t.size, True),
        "brightness": (lambda t: t.mag, False),
    }  # fmt: skip
    key, down = keys[by]
    return sort_missing_last(sorted(things, key=lambda t: t.mag if t.mag is not None else 99.0), key, down != reverse)


def first_up(text: str) -> str:
    return text[:1].upper() + text[1:]


def type_text(t: ds.Thing) -> str:
    """What it is, and for galaxies and quasars whether it can be seen."""
    if t.kind in (ds.GALAXY, ds.QUASAR):
        return f"{'Galaxy' if t.kind == ds.GALAXY else 'Quasar'}, {SEEN_SHORT[t.seen]}"
    return t.what


def mag_text(t: ds.Thing) -> str:
    return NOT_KNOWN if t.mag is None else f"{t.mag:.1f} ({t.band})"


def caption(t: ds.Thing) -> tuple[str, str, str, str]:
    """Name, distance, what kind of distance, brightness."""
    kind = ""
    if t.distance is not None and t.distance.far:
        kind = "Light travel time, rough" if t.distance.kind == dist.COLOURS else "Light travel time"
    unknown = "Distance: click to ask" if t.gaia and t.no_distance == ds.ASK_FOR_DISTANCE else f"Distance: {NOT_KNOWN}"
    return t.name, unknown if t.distance is None else first_up(dist.distance_text(t.distance)), kind, (
        f"Brightness: {NOT_KNOWN}" if t.mag is None else f"Magnitude {mag_text(t)}")  # fmt: skip


class WallModel(QAbstractListModel):
    def __init__(self) -> None:
        super().__init__()
        self.things: list[ds.Thing] = []
        self.furthest: ds.Thing | None = None
        self._source: Any = None
        self._curves: list[Any] = []
        self._crops: dict[tuple[str, float, float], QImage] = {}

    def set_source(self, opened: Any) -> None:
        self._source, self._crops = opened, {}
        self._curves = _curves(opened.display) if opened is not None else []

    def set_things(self, things: list[ds.Thing], furthest: ds.Thing | None) -> None:
        self.beginResetModel()
        self.things, self.furthest = things, furthest
        self.endResetModel()

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.things)

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not (index.isValid() and 0 <= index.row() < len(self.things)):
            return None
        t = self.things[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return t.name
        if role in (Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.AccessibleTextRole):
            badge = [FURTHEST] if t is self.furthest else []
            text = "\n".join([*badge, *(c for c in caption(t) if c), type_text(t)])
            return plain_tip(text) if role == Qt.ItemDataRole.ToolTipRole else text
        return None

    def picture(self, t: ds.Thing, size: int) -> QImage:
        key = (t.name, t.x, size)
        if key not in self._crops:
            if len(self._crops) > 600:
                self._crops.clear()
            self._crops[key] = crop(self._source.picture, self._source.display, self._curves, t, size)
        return self._crops[key]


def draw_card(
    p: QPainter, area: QRectF, t: ds.Thing, picture: QImage, furthest: bool, ink: tuple[str, str, str], accent: tuple[str, str],
    font_px: int, tall: float = 1.0,
) -> None:  # fmt: skip
    """Crop, badge and captions. ``ink``: strong, dim, faint. ``accent``: badge and the text on it.
    ``tall``: height of the crop as a share of its width; the rest is left out at the top and bottom."""
    side, k = area.width(), font_px / 12
    square = QRectF(area.x(), area.y(), side, side * tall)
    p.drawImage(square, picture, QRectF(0, picture.height() * (1 - tall) / 2, picture.width(), picture.height() * tall))
    m_line = round(17 * k)
    if furthest:
        p.setFont(theme.ui_font(font_px, theme.QFont.Weight.DemiBold))
        width = p.fontMetrics().horizontalAdvance(FURTHEST) + 12 * k
        box = QRectF(square.x() + 4 * k, square.y() + 4 * k, min(width, side - 8 * k), m_line + 4 * k)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(accent[0]))
        p.drawRoundedRect(box, 4 * k, 4 * k)
        p.setPen(QColor(accent[1]))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, FURTHEST)
    name, far, kind, mag = caption(t)
    y = square.bottom() + 4 * k
    for text, color, weight in ((name, ink[0], theme.QFont.Weight.DemiBold), (far, ink[0], theme.QFont.Weight.Normal),
                                (mag, ink[1], theme.QFont.Weight.Normal), (type_text(t), ink[1], theme.QFont.Weight.Normal),
                                (kind, ink[2], theme.QFont.Weight.Normal)):  # fmt: skip
        if not text:
            continue
        p.setFont(theme.ui_font(font_px, weight))
        p.setPen(QColor(color))
        p.drawText(QRectF(area.x(), y, side, m_line), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(side)))  # fmt: skip
        y += m_line


class CardDelegate(QStyledItemDelegate):
    def sizeHint(self, _option: Any, _index: Any) -> QSize:
        return CARD

    def paint(self, p: QPainter, option: Any, index: Any) -> None:
        model: WallModel = index.model()
        t = model.things[index.row()]
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRect(option.rect).adjusted(3, 3, -3, -3)
        chosen, over = option.state & QStyle.StateFlag.State_Selected, option.state & QStyle.StateFlag.State_MouseOver
        p.setPen(QPen(QColor(theme.FOCUS), 2) if chosen else Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT_SOFT if chosen else theme.ROW_HOVER) if chosen or over else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, theme.RADIUS, theme.RADIUS)
        ratio = p.device().devicePixelRatioF()
        picture = model.picture(t, round(CROP * ratio))
        draw_card(p, QRectF(r.x() + 6, r.y() + 6, CROP, r.height() - 8), t, picture, t is model.furthest,
                  (theme.TEXT, theme.TEXT_DIM, theme.TEXT_FAINT), (theme.ACCENT, theme.ON_ACCENT), 12, CROP_HEIGHT / CROP)  # fmt: skip
        p.restore()


class Wall(QListView):
    picked = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.cards = WallModel()
        self.setModel(self.cards)
        self.setItemDelegate(CardDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setSpacing(theme.S1)
        self.setMouseTracking(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.verticalScrollBar().setSingleStep(40)
        self.setFrameShape(QListView.Shape.NoFrame)
        self.setAccessibleName("Targets in this image")
        self.clicked.connect(lambda i: self.picked.emit(self.cards.things[i.row()]))
        self.activated.connect(lambda i: self.picked.emit(self.cards.things[i.row()]))

    def minimumSizeHint(self) -> QSize:
        return QSize(200, 80)

    def show_chosen(self, t: ds.Thing | None) -> None:
        row = next((i for i, g in enumerate(self.cards.things) if g is t), None)
        if row is None:
            self.clearSelection()
            self.setCurrentIndex(QModelIndex())
        else:
            self.setCurrentIndex(self.cards.index(row))
            self.scrollTo(self.cards.index(row))


# ---- the whole page as a picture -----------------------------------------------------------------
WIDTH = 2400
MARGIN = 48
MAX_HEIGHT = 24000


def columns_for(n: int) -> int:
    return 6 if n <= 60 else 9 if n <= 180 else 12


def export_png(
    opened: Any, targets: Sequence[ds.Thing], heading: str, shown: Sequence[ds.Thing], furthest: ds.Thing | None, title: str, path: Path
) -> int:
    """Draw picture, names and wall. Returns how many targets had room. For a background thread."""
    ink = palettes.MIDNIGHT
    picture, display = opened.picture, opened.display
    curves = _curves(display)
    h, w = picture.shape
    inner = WIDTH - 2 * MARGIN
    zoom = min(inner / w, 2000 / h)
    pw, ph = round(w * zoom), round(h * zoom)
    columns, gap = columns_for(len(targets)), 24
    side = (inner - gap * (columns - 1)) / columns
    font = max(15, round(side / 17))
    card = side + round(17 * font / 12) * 5 + 8 * font / 12 + 24
    top = MARGIN + 120
    wall = top + ph + 100
    room = max(1, int((MAX_HEIGHT - wall - 220) // card)) * columns
    drawn = list(targets[:room])
    rows = math.ceil(len(drawn) / columns)
    height = round(wall + rows * card + 220)
    out = QImage(WIDTH, height, QImage.Format.Format_RGB32)
    if out.isNull():
        raise JbvbsError("There is not enough free memory for the picture.")
    out.fill(QColor(ink.BG))
    p = QPainter(out)
    for hint in (QPainter.RenderHint.Antialiasing, QPainter.RenderHint.SmoothPixmapTransform, QPainter.RenderHint.TextAntialiasing):
        p.setRenderHint(hint)

    def write(text: str, y: float, px: int, color: str, bold: bool = False, tall: float = 60) -> None:
        p.setFont(theme.ui_font(px, theme.QFont.Weight.DemiBold if bold else theme.QFont.Weight.Normal))
        p.setPen(QColor(color))
        flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap)
        p.drawText(QRectF(MARGIN, y, inner, tall), flags, text)

    write(title, MARGIN, 44, ink.TEXT, True)
    if furthest is not None:
        write(f"{FURTHEST}: {furthest.name}, {dist.distance_text(furthest.distance)}", MARGIN + 62, 28, ink.TEXT_DIM)
    left = MARGIN + (inner - pw) / 2
    p.drawImage(QRectF(left, top, pw, ph), image_of(display.data))
    p.save()
    p.setClipRect(QRectF(left, top, pw, ph))
    p.translate(left, top)
    paint_names(p, shown, lambda x, y: ((x + 0.5) * zoom, (y + 0.5) * zoom), zoom, picture.scale, picture.north(), False, (pw, ph), 22)
    p.restore()
    many = f"{heading} in this image: {len(targets):,}"
    write(many + (f", the first {len(drawn)} shown" if len(drawn) < len(targets) else ""), top + ph + 32, 32, ink.TEXT, True)
    for i, t in enumerate(drawn):
        x, y = MARGIN + (i % columns) * (side + gap), wall + (i // columns) * card
        draw_card(p, QRectF(x, y, side, card), t, crop(picture, display, curves, t, round(side)), t is furthest,
                  (ink.TEXT, ink.TEXT_DIM, ink.TEXT_FAINT), (ink.ACCENT, ink.ON_ACCENT), font)  # fmt: skip
    found = opened.found
    notes = [f"Names, distances and brightness come from catalogues ({', '.join(found.answered)}), not from this image."]
    if any(t.distance is not None and t.distance.far for t in drawn):
        notes.append(dist.ASSUMPTIONS)
    write("\n".join(notes), height - 170, 22, ink.TEXT_FAINT, tall=150)
    p.end()
    tmp = path.with_name(path.name + ".part")
    if not out.save(str(tmp), "PNG"):  # type: ignore[call-overload]
        raise JbvbsError("The picture could not be saved there. Choose another folder.")
    tmp.replace(path)
    return len(drawn)
