"""The picture with what floats on it: values under the pointer, the selected finding, notes, and the full view."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QEvent, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from ..core.models import Candidate, Category
from . import icons, kit, names, theme
from .legend import Key, draw_swatch
from .viewer_scene import ImageScene
from .widgets import EmptyState, button, column, label, plain_tip, row, tool

CARD_W = 292
HINT = "Point at the picture to read stored values"


def symbol_pixmap(category: str, size: int = 16) -> QPixmap:
    """The symbol of a category as it is drawn on the picture."""
    pm = QPixmap(size * 2, size * 2)
    pm.setDevicePixelRatio(2)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    color = theme.CATEGORY_COLORS.get(category, theme.PLOT_NEUTRAL)
    p.translate(size / 2, size / 2)
    p.scale(1.25, 1.25)
    p.translate(-size / 2, -size / 2)
    draw_swatch(p, QRectF(0, 0, size, size), Key("", color, "hollow", theme.CATEGORY_SYMBOLS.get(category, "o")))
    p.end()
    return pm


def floating() -> QFrame:
    f = QFrame()
    f.setProperty("surface", "float")
    f.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
    return f


class Readout(QFrame):
    """Position, stored value and sky position under the pointer. The parts keep their width, so nothing jumps."""

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("surface", "float")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.place, self.value, self.sky, self.note = label(), label(), label(role="dim"), label(role="faint")
        self.value.setToolTip("ADU: the number the camera stored for this pixel. It is never changed by the brightness controls.")
        self.sky.setToolTip("Right ascension and declination from the plate solution of this exposure")
        for w in (self.place, self.value, self.sky):
            w.setFont(theme.ui_font(12, tabular=True))
        self.setLayout(row(self.place, self.value, self.sky, self.note, spacing=theme.S4, margins=(10, 5, 10, 5)))
        self.message(HINT)

    def reset_widths(self, shape: tuple[int, int], sky: bool) -> None:
        """Room for the largest position of a new picture. The value finds its width as it goes."""
        self.place.setMinimumWidth(self.place.fontMetrics().horizontalAdvance(f"x {shape[1]}  y {shape[0]}") + 4)
        self.value.setMinimumWidth(0)
        self.sky.setMinimumWidth(self.sky.fontMetrics().horizontalAdvance("RA 00 00 00.0  Dec +00 00 00") + 4 if sky else 0)

    def message(self, text: str) -> None:
        """One line instead of values."""
        self.place.hide()
        self.sky.hide()
        self.value.setMinimumWidth(0)
        self.value.setText(text)

    def reading(self, name: str) -> None:
        self.message(f"Reading {name}")
        self.note.setText("")

    def show_values(self, place: str, value: str, sky: str) -> None:
        self.place.setText(place)
        self.value.setText(value)
        self.value.setMinimumWidth(max(self.value.minimumWidth(), self.value.sizeHint().width()))
        self.sky.setText(sky)
        self.place.show()
        self.sky.setVisible(bool(sky))

    def text(self) -> str:
        return "  ".join(w.text() for w in (self.place, self.value, self.sky) if not w.isHidden() and w.text())


class FindingCard(QFrame):
    """The selected finding. It stays while the user steps through the exposures."""

    closed = Signal()
    open_candidate = Signal()
    go_back = Signal()  # to the exposure in which it was seen

    def __init__(self, links: bool = True):
        super().__init__()
        self.setProperty("surface", "float")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setAccessibleName("Selected finding")
        self.setFixedWidth(CARD_W)
        self.symbol, self.number = QLabel(), label(role="strong")
        head = row(self.symbol, self.number, None, tool("close", "Close this card (Esc)", self.closed.emit))
        self.title = label(wrap=True)
        self.kind = label(role="faint", wrap=True)
        self.evidence = QVBoxLayout()
        self.here = label(role="dim", wrap=True)
        self.open_button = button("Open candidate", self.open_candidate.emit, "link")
        self.back_button = button("", self.go_back.emit, "link")
        self._links = links
        for b in (self.open_button, self.back_button):
            b.setStyleSheet("padding: 0;")  # in line with the text above
        foot = row(self.open_button, self.back_button, None, spacing=theme.S3)
        self.setLayout(column(head, self.title, self.kind, self.evidence, self.here, foot, spacing=6,
                              margins=(theme.S3, theme.S1, theme.S1, theme.S2)))  # fmt: skip
        self._quality: str | None = None
        self.hide()

    def show_finding(self, c: Candidate, here: str, back: str) -> None:
        self.symbol.setPixmap(symbol_pixmap(c.category))
        self.symbol.show()
        self.number.setText(c.uid or "")
        self.title.setText(names.display_title(c).replace("_", "_\u200b"))  # lets a long file name wrap
        state = ", dismissed" if c.status == "dismissed" else ""
        self.kind.setText(f"{names.kind_name(c.category)}, unverified{state}")
        self._set_quality(c.quality)
        self._place(here, back, self._links)

    def show_position(self, here: str, back: str) -> None:
        """A place that was opened from another page without a finding."""
        self.symbol.hide()
        self.number.setText("Marked position")
        self.title.setText("")
        self.kind.setText("")
        self._set_quality(None)
        self._place(here, back, False)

    def _set_quality(self, quality: str | None) -> None:
        if quality == self._quality:
            return
        self._quality = quality
        while self.evidence.count():
            w = self.evidence.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        if quality:
            self.evidence.addWidget(kit.evidence_tag(quality))

    def _place(self, here: str, back: str, link: bool) -> None:
        for w, text in ((self.title, self.title.text()), (self.kind, self.kind.text()), (self.here, here)):
            w.setText(text)
            w.setVisible(bool(text))
        self.open_button.setVisible(link)
        self.back_button.setText(back)
        self.back_button.setVisible(bool(back))
        self.show()

    def fit_height(self) -> None:
        self.layout().activate()
        self.setFixedHeight(self.layout().totalHeightForWidth(CARD_W))


def absent_text(category: str) -> str:
    """What it means that a finding has no entry for an exposure. Not the same for every kind."""
    if category in (Category.VARIABLE_STAR, Category.TRANSIT):
        return "Not measured in this exposure."
    if category == Category.SENSOR_DEFECT:
        return "Not listed for this exposure. A defect stays in the same place on the sensor."
    return "Not detected in this exposure."


class Canvas(QWidget):
    """The picture fills everything; the pieces on it are placed by hand and never change its size."""

    def __init__(self, links: bool = True):
        super().__init__()
        self.scene = ImageScene()
        self.scene.setParent(self)
        self.message = EmptyState()
        self.message.setParent(self)
        self.message.setProperty("surface", "bg")
        self.message.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.message.hide()
        self.readout, self.card = Readout(), FindingCard(links)
        self.excluded = floating()
        self._excluded_text = label()
        mark = QLabel()
        mark.setPixmap(icons.pixmap("warning", theme.WARN, 16))
        self.excluded.setLayout(row(mark, self._excluded_text, spacing=6, margins=(10, 5, 10, 5)))
        self.loading = floating()
        self._loading_text = label()
        self.loading.setLayout(row(self._loading_text, margins=(theme.S4, theme.S2, theme.S4, theme.S2)))
        self.pieces: list[QWidget] = [self.readout, self.card, self.excluded, self.loading]
        for w in self.pieces:
            w.setParent(self)
            w.installEventFilter(self)
        self.excluded.hide()
        self.loading.hide()

    def minimumSizeHint(self) -> QSize:
        return QSize(300, 200)

    def sizeHint(self) -> QSize:
        return QSize(800, 500)

    def set_loading(self, text: str) -> None:
        """Dim the previous picture and say what is coming. An empty text ends it."""
        self._loading_text.setText(text)
        self.loading.setVisible(bool(text))
        if text:
            self.scene.set_dimmed(True)
        self.arrange()

    def set_excluded(self, reason: str | None, text: str = "Excluded from analysis") -> None:
        self._excluded_text.setText(text if reason is not None else "")
        self.excluded.setToolTip(plain_tip(reason or ""))
        self.excluded.setVisible(reason is not None)
        self.arrange()

    def show_problem(self, title: str, text: str) -> None:
        self.message.set("error", title, text)
        self.message.show()
        self.readout.hide()
        self.arrange()

    def clear_problem(self) -> None:
        self.message.hide()
        self.readout.show()

    def arrange(self) -> None:
        w, h = self.width(), self.height()
        self.scene.setGeometry(0, 0, w, h)
        self.message.setGeometry(0, 0, w, h)
        r = self.readout
        r.note.show()
        if r.sizeHint().width() > w - 2 * theme.S3:
            r.note.hide()
        r.resize(min(r.sizeHint().width(), w - 2 * theme.S3), r.sizeHint().height())
        r.move(theme.S3, h - r.height() - theme.S3)
        if not self.card.isHidden():
            self.card.fit_height()
        self.card.move(max(0, w - self.card.width() - theme.S3), theme.S3)
        self.excluded.adjustSize()
        self.excluded.move(theme.S3, theme.S3)
        self.loading.adjustSize()
        self.loading.move((w - self.loading.width()) // 2, (h - self.loading.height()) // 2)
        for piece in self.pieces:
            piece.raise_()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.arrange()

    def eventFilter(self, _watched: Any, event: Any) -> bool:
        if event.type() == QEvent.Type.LayoutRequest:  # a text changed
            self.arrange()
        return False


class FullView(QWidget):
    """The picture alone on the whole screen. It borrows the page's picture and gives it back when it closes."""

    left = Signal()

    def __init__(self, owner: QWidget, content: QWidget, stepper: QWidget, zoom: QWidget):
        super().__init__(owner, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle("Image viewer, full view")
        self.setProperty("surface", "bg")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        window = owner.window()
        if window.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen):  # pictures taken without a screen
            self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.setGeometry(window.screen().geometry())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(content)
        self.bar = floating()
        self.bar.setParent(self)
        self.bar.setLayout(row(stepper, zoom, tool("close", "Leave the full view (Esc)", self.left.emit), margins=(4, 2, 4, 2)))
        self.bar.installEventFilter(self)

    def _place(self) -> None:
        self.bar.adjustSize()
        self.bar.move((self.width() - self.bar.width()) // 2, theme.S3)
        self.bar.raise_()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._place()

    def eventFilter(self, _watched: Any, event: Any) -> bool:
        if event.type() == QEvent.Type.LayoutRequest:
            self._place()
        return False

    def closeEvent(self, event: Any) -> None:
        event.ignore()  # the page takes its picture back first, then removes this window
        self.left.emit()
