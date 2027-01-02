"""The larger shared pieces every page is built from: side panel, folding section, banner, tags, chips and menus.

Use these instead of building a local version, so that all pages look and behave the same. See docs/DESIGN.md.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import QEvent, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.models import Provenance
from ..core.settings import Settings
from . import icons, theme
from .flow import FlowRow
from .widgets import ElidedButton, Scroll, button, clear_layout, column, label, row, set_prop, tool

# ---- what the user last chose ----------------------------------------------------------------
_settings: Settings | None = None


def bind_memory(settings: Settings) -> None:
    """The context calls this once, so that open panels and similar choices survive a restart."""
    global _settings
    _settings = settings


def recall(key: str, default: Any = None) -> Any:
    return default if _settings is None else _settings.ui.get(key, default)


def remember(key: str, value: Any) -> None:
    """Kept in the settings and written when the window closes. Use plain values: text, numbers, bool, lists."""
    if _settings is not None:
        _settings.ui[key] = value


# ---- layout ------------------------------------------------------------------------------------
MAX_TILES_W = 1760  # pages of tiles may be wider than others: tiles stay readable


def reading_column(
    *items: Any, max_width: int = theme.MAX_CONTENT, spacing: int = theme.S5, margin: int = theme.S5
) -> Scroll:
    """A scrolling page of blocks that stops growing at ``max_width``, so lines stay readable on a large monitor."""
    inner = QWidget()
    inner.setLayout(column(*items, None, spacing=spacing))
    inner.setMaximumWidth(max_width)
    outer = QWidget()
    lay = QHBoxLayout(outer)
    lay.setContentsMargins(margin, theme.S4, margin, margin)
    lay.setSpacing(0)
    lay.addWidget(inner, 1000)
    lay.addStretch(1)
    return Scroll(outer)


class SidePanel(QWidget):
    """Details at the right of a page, closed until wanted. Holds one or more named sections and shows one at a time.

    ``toggle(key)`` opens a section, or closes the panel when that section is already open. With ``memory`` set, the
    open section is remembered under that name.
    """

    changed = Signal(object)  # str | None: the section now open

    def __init__(self, memory: str = "", width: int = theme.PANEL_W):
        super().__init__()
        self._memory, self._width = memory, width
        self._sections: dict[str, tuple[str, Scroll]] = {}
        self._buttons: dict[str, QToolButton | QPushButton] = {}
        self.open_key: str | None = None
        self.setProperty("surface", "panel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFixedWidth(width)
        self.title = label(role="heading")
        self.close_button = tool("close", "Close this panel", self.close_panel)
        head = row(self.title, None, self.close_button, margins=(theme.S4, theme.S2, theme.S2, 0))
        head.setStretch(0, 1)
        self.stack = QStackedWidget()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(head)
        lay.addWidget(self.stack, 1)
        self.hide()

    def add(self, key: str, title: str, content: QWidget) -> QWidget:
        holder = QWidget()
        holder.setLayout(column(content, None, margins=(theme.S4, theme.S2, theme.S4, theme.S4)))
        scroll = Scroll(holder)
        self._sections[key] = (title, scroll)
        self.stack.addWidget(scroll)
        return content

    def attach(self, key: str, b: QToolButton | QPushButton) -> None:
        """Make a button open and close this section and show whether it is open."""
        b.setCheckable(True)
        b.setChecked(self.open_key == key)
        b.clicked.connect(lambda _checked=False: self.toggle(key))
        self._buttons[key] = b

    def set_title(self, key: str, title: str) -> None:
        self._sections[key] = (title, self._sections[key][1])
        if self.open_key == key:
            self.title.setText(title)

    def open(self, key: str, by_user: bool = True) -> None:
        title, scroll = self._sections[key]
        self.title.setText(title)
        self.stack.setCurrentWidget(scroll)
        self.open_key = key
        self.setVisible(True)
        self._changed(by_user)

    def close_panel(self, by_user: bool = True) -> None:
        self.open_key = None
        self.hide()
        self._changed(by_user)

    def toggle(self, key: str) -> None:
        if self.open_key == key:
            self.close_panel()
        else:
            self.open(key)

    def restore(self, default: str | None = None) -> None:
        """Open what was open last time."""
        key = recall(f"panel.{self._memory}", default) if self._memory else default
        if key in self._sections:
            self.open(key, by_user=False)

    def _changed(self, by_user: bool) -> None:
        for key, b in self._buttons.items():
            b.setChecked(key == self.open_key)
        if by_user and self._memory:
            remember(f"panel.{self._memory}", self.open_key)
        self.changed.emit(self.open_key)


class PanelHost(QWidget):
    """The main part of a page with a side panel at its right.

    Where both do not fit (``replace_below`` pixels), the open panel takes the whole place, until it is closed.
    """

    def __init__(self, main: QWidget, panel: SidePanel, replace_below: int = 0):
        super().__init__()
        self.main, self.panel, self._below = main, panel, replace_below
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self._line = QFrame()
        self._line.setProperty("line", "v")
        lay.addWidget(main, 1)
        lay.addWidget(self._line)
        lay.addWidget(panel)
        panel.changed.connect(lambda _key: self._arrange())
        self._arrange()

    @property
    def replaced(self) -> bool:
        return self.panel.open_key is not None and self.width() < self._below

    def _arrange(self) -> None:
        is_open, full = self.panel.open_key is not None, self.replaced
        self.main.setVisible(not full)
        self._line.setVisible(is_open and not full)
        if full:
            self.panel.setMinimumWidth(0)
            self.panel.setMaximumWidth(16777215)
        else:
            self.panel.setFixedWidth(self.panel._width)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._arrange()

    def minimumSizeHint(self) -> QSize:
        return QSize(320, 120)


class Fold(QWidget):
    """A section that opens on demand. ``summary`` says beside the title what is inside while it is closed."""

    toggled = Signal(bool)

    def __init__(self, title: str, summary: str = "", is_open: bool = False, memory: str = ""):
        super().__init__()
        self._memory = f"fold.{memory}" if memory else ""
        self.head = ElidedButton(title)
        self.head.setProperty("kind", "fold")
        self.head.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.head.clicked.connect(lambda _checked=False: self.toggle())
        self.head.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.summary = label(summary, "faint")
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.content = QWidget()
        self.box = QVBoxLayout(self.content)
        self.box.setContentsMargins(24, theme.S1, 0, theme.S3)
        self.box.setSpacing(theme.S2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = row(self.head, self.summary)
        head.setStretch(1, 1)
        lay.addLayout(head)
        lay.addWidget(self.content)
        self.set_open(bool(recall(self._memory, is_open)) if self._memory else is_open)

    def add(self, w: QWidget) -> QWidget:
        self.box.addWidget(w)
        return w

    def set_title(self, title: str, summary: str | None = None) -> None:
        self.head.setText(title)
        if summary is not None:
            self.summary.setText(summary)
        self._name()

    def set_open(self, on: bool) -> None:
        self.is_open = on
        self.content.setVisible(on)
        self.head.setIcon(icons.icon("chevron-down" if on else "chevron-right"))
        self._name()

    def _name(self) -> None:
        self.head.setAccessibleName(f"{self.head.text()}, {'open' if self.is_open else 'closed'}")

    def toggle(self) -> None:
        self.set_open(not self.is_open)
        if self._memory:
            remember(self._memory, self.is_open)
        self.toggled.emit(self.is_open)


# ---- messages ----------------------------------------------------------------------------------
class Banner(QFrame):
    """One message across the top of a page, with what can be done about it. Hidden until ``show_message``."""

    ICONS = {"info": "info", "good": "done", "warn": "warning", "error": "error"}
    dismissed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._icon = QLabel()
        self.text = label(wrap=True, selectable=True)
        self._buttons = QHBoxLayout()
        self._buttons.setSpacing(theme.S2)
        self._close = tool("close", "Dismiss this message", self._dismiss)
        lay = row(self._icon, self.text, self._buttons, self._close, spacing=theme.S3,
                  margins=(theme.S4, theme.S2, theme.S2, theme.S2))  # fmt: skip
        lay.setStretch(1, 1)
        self.setLayout(lay)
        self.hide()

    def show_message(
        self, kind: str, text: str, *actions: tuple[str, Callable[[], Any]], closable: bool = True
    ) -> None:
        colors = {"info": theme.ACCENT, "good": theme.GOOD, "warn": theme.WARN, "error": theme.ERROR}
        set_prop(self, "banner", kind)
        self._icon.setPixmap(icons.pixmap(self.ICONS[kind], colors[kind], 18))
        self.text.setText(text)
        clear_layout(self._buttons)
        for title, callback in actions:
            self._buttons.addWidget(button(title, callback))
        self._close.setVisible(closable)
        self.show()

    def _dismiss(self) -> None:
        self.hide()
        self.dismissed.emit()


# ---- small marks -------------------------------------------------------------------------------
class Tag(QWidget):
    """A small symbol with a word: a state or an origin. The word always carries the meaning, never the colour alone."""

    def __init__(self, text: str = "", icon: str = "", color: str = "", tip: str = ""):
        super().__init__()
        self._icon, self._text = QLabel(), label(role="faint")
        self.setLayout(row(self._icon, self._text, spacing=5))
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.set(text, icon, color, tip)

    def set(self, text: str, icon: str = "", color: str = "", tip: str = "") -> None:
        self._icon.setVisible(bool(icon))
        if icon:
            self._icon.setPixmap(icons.pixmap(icon, color or theme.TEXT_FAINT, 14))
        self._text.setText(text)
        self._text.setVisible(bool(text))
        self.setToolTip(tip)
        self.setAccessibleName(text)


# Where a statement comes from: the same five words and symbols on every page and in every report.
ORIGINS: dict[str, tuple[str, str, str]] = {
    Provenance.OBSERVED: ("Observed", "telescope", "Read directly from your exposures"),
    Provenance.CALCULATED: ("Calculated", "ruler", "Worked out from your exposures"),
    Provenance.MODELLED: ("Modelled", "lightcurves", "A fitted or predicted value, not a measurement"),
    Provenance.CATALOGUE: ("Catalogue", "book", "From an external catalogue, not measured by your telescope"),
    Provenance.INTERPRETATION: ("Interpretation", "bulb", "A possible reading of the evidence, not verified"),
}


def origin_tag(provenance: str) -> Tag:
    text, icon, tip = ORIGINS.get(provenance, (str(provenance), "info", ""))
    return Tag(text, icon, tip=tip)


# ---- choosing ----------------------------------------------------------------------------------
class ChipRow(FlowRow):
    """One choice out of a few, with an optional count on each: filters above a list."""

    chosen = Signal(object)

    def __init__(self, name: str):
        super().__init__(spacing=6)
        self.setAccessibleName(name)
        self.key: Any = None
        self._chips: dict[Any, QPushButton] = {}

    def set_chips(self, chips: Sequence[tuple[Any, str, int | None]], current: Any = None) -> None:
        """Each chip is (key, text, count). Keeps the current choice when it still exists."""
        for b in self._chips.values():
            b.hide()
            b.deleteLater()
        self._chips = {}
        for key, text, count in chips:
            b = button(text if count is None else f"{text}  {count:,}", lambda k=key: self._pick(k), "chip")
            b.setCheckable(True)
            b.setParent(self)
            b.show()
            self._chips[key] = b
        self.items = list(self._chips.values())
        keep = current if current in self._chips else self.key
        self.select(keep if keep in self._chips else next(iter(self._chips), None))
        self.setFixedHeight(max(theme.CONTROL_H, self._arrange(max(self.width(), 60))))

    def select(self, key: Any) -> None:
        """Show a choice without announcing it."""
        self.key = key
        for k, b in self._chips.items():
            b.setChecked(k == key)

    def go_to(self, key: Any) -> None:
        """As if it had been clicked. A key that is not there is ignored."""
        if key in self._chips:
            self._pick(key)

    def _pick(self, key: Any) -> None:
        self.select(key)
        self.chosen.emit(key)


def fill_menu(menu: QMenu, items: Sequence[Any]) -> dict[str, QAction]:
    """Items are (text, function), (text, function, checked) for an on/off choice, None for a line, or a heading text."""
    actions: dict[str, QAction] = {}
    for item in items:
        if item is None:
            menu.addSeparator()
        elif isinstance(item, str):
            _heading(menu, item)  # not addSection: this style draws that without its text
        else:
            text, callback, *checked = item
            a = menu.addAction(text)
            if checked:
                a.setCheckable(True)
                a.setChecked(bool(checked[0]))
                a.toggled.connect(callback)
            else:
                a.triggered.connect(lambda _checked=False, f=callback: f())
            actions[text] = a
    return actions


def _heading(menu: QMenu, text: str) -> None:
    a = menu.addAction(text)
    a.setEnabled(False)


def menu_button(text: str, items: Sequence[Any] = (), icon: str = "", kind: str | None = None, tip: str = "") -> QPushButton:
    """A button that opens a menu. Fill it later with ``fill_menu(b.menu(), ...)`` when the items change."""
    b = button(text, None, kind, icon or None, tip)
    b.setProperty("menu", "true")
    m = QMenu(b)
    fill_menu(m, items)
    b.setMenu(m)
    return b


def more_button(items: Sequence[Any] = (), tip: str = "More") -> QToolButton:
    """The three dots: actions that are needed rarely."""
    b = tool("more", tip)
    b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    m = QMenu(b)
    fill_menu(m, items)
    b.setMenu(m)
    return b


class Stepper(QWidget):
    """Previous, "11 of 52", next: moving through exposures or candidates looks the same on every page."""

    stepped = Signal(int)  # -1 or +1

    def __init__(self, what: str, previous_keys: str = "", next_keys: str = ""):
        super().__init__()
        self._what = what
        self.previous = tool("previous", f"Previous {what}", lambda: self.stepped.emit(-1), previous_keys or None)
        self.next = tool("next", f"Next {what}", lambda: self.stepped.emit(1), next_keys or None)
        self.text = label(role="dim")
        self.text.setFont(theme.ui_font(13, tabular=True))
        self.text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setLayout(row(self.previous, self.text, self.next, spacing=2))
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.set_position(None, 0)

    def set_position(self, index: int | None, total: int) -> None:
        """``index`` counts from 0; None when nothing is selected."""
        self.text.setMinimumWidth(self.text.fontMetrics().horizontalAdvance(f"{total:,} of {total:,}") + 8)
        self.text.setText(f"{total:,}" if index is None else f"{index + 1:,} of {total:,}")
        self.previous.setEnabled(total > 0 and index is not None and index > 0)
        self.next.setEnabled(total > 0 and (index is None or index < total - 1))
        self.setAccessibleName(f"{self._what}: {self.text.text()}")


class Veil(QWidget):
    """Covers a graph or list while its content is being prepared, so that old content is never taken for new."""

    def __init__(self, over: QWidget):
        super().__init__(over)
        self._text = label(role="dim")
        self._text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setLayout(row(None, self._text, None))
        self._timer = QTimer(self, singleShot=True, interval=120)  # quick answers should not flash
        self._timer.timeout.connect(self._appear)
        over.installEventFilter(self)
        self.hide()

    def show_text(self, text: str, at_once: bool = False) -> None:
        self._text.setText(text)
        if at_once or self.isVisible():
            self._appear()
        else:
            self._timer.start()

    def lift(self) -> None:
        self._timer.stop()
        self.hide()

    def _appear(self) -> None:
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()

    def eventFilter(self, watched: Any, event: Any) -> bool:
        if event.type() == QEvent.Type.Resize and watched is self.parent():
            self.setGeometry(watched.rect())
        return False

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        color = QColor(theme.BG)
        color.setAlphaF(0.82)
        p.fillRect(self.rect(), color)


# ---- strength of evidence ----------------------------------------------------------------------
EVIDENCE_WORDS = {"high": "Strong", "medium": "Moderate", "low": "Weak"}


def evidence_pixmap(quality: str, height: int = 12) -> QPixmap:
    """Three rising bars, filled as far as the evidence goes. Never a traffic light: strong evidence for a cosmic ray
    is not "good", and it is not a probability."""
    filled = {"low": 1, "medium": 2, "high": 3}.get(quality, 0)
    ratio, width = 2.0, 14
    pm = QPixmap(round(width * ratio), round(height * ratio))
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    for i in range(3):
        # A missing bar is only its foot. Two shades of bars could not be told apart in every theme.
        h = height * (i + 1) / 3 if i < filled else 1.5
        p.fillRect(QRectF(i * 5, height - h, 3.4, h), QColor(theme.TEXT_DIM))
    p.end()
    return pm


def evidence_tag(quality: str) -> QWidget:
    mark = QLabel()
    mark.setPixmap(evidence_pixmap(quality))
    w = QWidget()
    w.setLayout(row(mark, label(f"{EVIDENCE_WORDS.get(quality, quality)} evidence", "dim"), spacing=6))
    w.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    w.setToolTip("How well the measurements support this reading. It is not a probability.")
    return w
