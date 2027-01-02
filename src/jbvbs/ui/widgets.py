"""Small shared widgets and dialogs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from html import escape
from typing import Any

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, QSize, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QBoxLayout,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import format as fmt
from . import icons, theme

Index = QModelIndex | QPersistentModelIndex


def set_prop(w: QWidget, name: str, value: Any) -> None:
    """Change a property the style sheet selects on, and restyle."""
    if w.property(name) != value:
        w.setProperty(name, value)
        w.style().unpolish(w)
        w.style().polish(w)


def label(text: str = "", role: str | None = None, wrap: bool = False, selectable: bool = False) -> QLabel:
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    if role:
        w.setProperty("role", role)
    if wrap:
        w.setWordWrap(True)
    if selectable:
        w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return w


def hline() -> QFrame:
    f = QFrame()
    f.setProperty("line", "h")
    return f


def vline() -> QFrame:
    f = QFrame()
    f.setProperty("line", "v")
    return f


def button(
    text: str,
    on_click: Callable[[], Any] | None = None,
    kind: str | None = None,
    icon: str | None = None,
    tip: str = "",
) -> QPushButton:
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    if icon:
        b.setIcon(icons.icon(icon, {"primary": theme.ON_ACCENT, "danger": theme.ON_DANGER}.get(kind or "", theme.TEXT_DIM)))
        b.setIconSize(QSize(18, 18))
    b.setToolTip(tip)
    b.setAutoDefault(False)
    if kind in ("chip", "fold", "quiet"):
        b.setFocusPolicy(Qt.FocusPolicy.TabFocus if kind != "quiet" else Qt.FocusPolicy.StrongFocus)
    if kind == "link":
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    if on_click:
        b.clicked.connect(lambda _checked=False: on_click())
    return b


def tool(
    icon: str, tip: str, on_click: Callable[[], Any] | None = None, shortcut: str | None = None
) -> QToolButton:
    """Icon-only button. The tooltip doubles as its name for screen readers."""
    b = QToolButton()
    b.setIcon(icons.icon(icon))
    b.setIconSize(QSize(18, 18))
    b.setAccessibleName(tip)
    b.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    b.setToolTip(f"{tip} ({shortcut})" if shortcut else tip)
    if shortcut:
        b.setShortcut(shortcut)
    if on_click:
        b.clicked.connect(lambda _checked=False: on_click())
    return b


def clear_layout(layout: Any) -> None:
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()
        elif item.layout():
            clear_layout(item.layout())


def row(
    *items: Any, spacing: int = theme.S2, margins: tuple[int, int, int, int] = (0, 0, 0, 0)
) -> QHBoxLayout:
    """Horizontal layout of widgets; ``None`` adds a stretch."""
    lay = QHBoxLayout()
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    for it in items:
        if it is None:
            lay.addStretch(1)
        elif isinstance(it, QWidget):
            lay.addWidget(it)
        else:
            lay.addLayout(it)
    return lay


def column(
    *items: Any, spacing: int = theme.S2, margins: tuple[int, int, int, int] = (0, 0, 0, 0)
) -> QVBoxLayout:
    lay = QVBoxLayout()
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    for it in items:
        if it is None:
            lay.addStretch(1)
        elif isinstance(it, QWidget):
            lay.addWidget(it)
        else:
            lay.addLayout(it)
    return lay


class Scroll(QScrollArea):
    """Vertical scrolling for a page or panel; the content follows the available width."""

    def __init__(self, inner: QWidget | None = None):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.inner = inner or QWidget()
        self.inner.setProperty("surface", "clear")
        self.setWidget(self.inner)

    def minimumSizeHint(self) -> QSize:
        return QSize(self.inner.minimumSizeHint().width() + 12, 80)


def plain_tip(text: str) -> str:
    """A tooltip for text that comes from a file. Qt shows text with tags as a web page, and would load the pictures it names,
    also from another computer. This makes the tags visible instead."""
    return f"<span style='white-space:pre-wrap'>{escape(text)}</span>" if "<" in text else text


class ElidedLabel(QLabel):
    """One line that shortens in the middle, for paths. The full text is in the tooltip."""

    def __init__(self, text: str = "", mode: Qt.TextElideMode = Qt.TextElideMode.ElideMiddle):
        super().__init__()
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setText(text)

    def setText(self, text: str) -> None:
        self.setToolTip(plain_tip(text))
        super().setText(text)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        text = self.fontMetrics().elidedText(self.text(), self._mode, self.width())
        p.drawText(self.rect(), int(self.alignment() | Qt.AlignmentFlag.AlignVCenter), text)


class ElidedButton(QPushButton):
    """A button that shortens its text at the end rather than widening its panel. The full text is then in the tooltip."""

    LEAST = 80

    def __init__(self, text: str = ""):
        super().__init__(text)
        self.setAutoDefault(False)

    def minimumSizeHint(self) -> QSize:
        size = super().minimumSizeHint()
        return QSize(min(size.width(), self.LEAST), size.height())

    def shown_text(self) -> str:
        fm = self.fontMetrics()
        room = self.width() - (self.sizeHint().width() - fm.horizontalAdvance(self.text()))
        return self.text() if room >= fm.horizontalAdvance(self.text()) else fm.elidedText(self.text(), Qt.TextElideMode.ElideRight, room)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.setToolTip("" if self.shown_text() == self.text() else plain_tip(self.text()))

    def paintEvent(self, _event: Any) -> None:
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = self.shown_text()
        QStylePainter(self).drawControl(QStyle.ControlElement.CE_PushButton, option)


class EmptyState(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.title_text = ""
        self._icon = QLabel()
        self._title = label(role="title", wrap=True)
        self._body = label(role="dim", wrap=True)
        self._buttons = QHBoxLayout()
        box = QWidget()
        box.setMaximumWidth(520)
        lay = QVBoxLayout(box)
        lay.setSpacing(theme.S3)
        for w in (self._icon, self._title, self._body):
            lay.addWidget(w)
        lay.addSpacing(theme.S2)
        lay.addLayout(self._buttons)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(theme.S6, theme.S5, theme.S6, theme.S5)
        outer.addStretch(1)
        outer.addWidget(box, 4, Qt.AlignmentFlag.AlignVCenter)
        outer.addStretch(2)

    def set(self, icon: str, title: str, body: str, *actions: tuple[str, Callable[[], Any]]) -> None:
        """Each action is (button text, function). The first one is the recommended one."""
        self.title_text = title
        self._icon.setPixmap(icons.pixmap(icon, theme.TEXT_FAINT, 40))
        self._title.setText(title)
        self._body.setText(body)
        clear_layout(self._buttons)
        for i, (text, callback) in enumerate(actions):
            self._buttons.addWidget(button(text, callback, None if i else "primary"))
        self._buttons.addStretch(1)


class KeyValues(QWidget):
    """Aligned label/value pairs. "Not recorded" is drawn fainter than real values."""

    def __init__(self, label_width: int = 120):
        super().__init__()
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(theme.S4)
        self._grid.setVerticalSpacing(6)
        self._grid.setColumnMinimumWidth(0, label_width)
        self._grid.setColumnStretch(1, 1)

    def set_rows(self, rows: Sequence[tuple[str, str] | tuple[str, str, str]]) -> None:
        """Each row is (name, value) or (name, value, tooltip)."""
        clear_layout(self._grid)
        for i, r in enumerate(rows):
            name = label(r[0], "dim")
            faint = r[1] in (fmt.NOT_RECORDED, "Not measured")
            value = label(r[1], "missing" if faint else None, wrap=True, selectable=True)
            value.setFont(theme.ui_font(13, tabular=True))
            if len(r) > 2:
                name.setToolTip(plain_tip(r[2]))
                value.setToolTip(plain_tip(r[2]))
            self._grid.addWidget(name, i, 0, Qt.AlignmentFlag.AlignTop)
            self._grid.addWidget(value, i, 1, Qt.AlignmentFlag.AlignTop)


class Section(QWidget):
    """A titled block: heading, optional note at its right, then content."""

    def __init__(self, title: str, *trailing: QWidget):
        super().__init__()
        self.heading = label(title, "heading")
        self.box = QVBoxLayout()
        self.box.setSpacing(theme.S2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(theme.S3)
        lay.addLayout(row(self.heading, None, *trailing))
        lay.addLayout(self.box)

    def add(self, w: QWidget) -> QWidget:
        self.box.addWidget(w)
        return w


class NoteList(QWidget):
    """A list of sentences with a small mark; amber or red only for warnings and errors."""

    def __init__(self, texts: Sequence[str] = (), kind: str = "info"):
        super().__init__()
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(6)
        self.set_texts(texts, kind)

    def set_texts(self, texts: Sequence[str], kind: str = "info") -> None:
        clear_layout(self._lay)
        name, color = {
            "warn": ("warning", theme.WARN),
            "error": ("error", theme.ERROR),
            "good": ("done", theme.GOOD),
            "info": ("info", theme.TEXT_FAINT),
        }[kind]
        for t in texts:
            mark = QLabel()
            mark.setPixmap(icons.pixmap(name, color, 16))
            mark.setAlignment(Qt.AlignmentFlag.AlignTop)
            text = label(t, None if kind != "info" else "dim", wrap=True, selectable=True)
            line = row(mark, text, spacing=theme.S2)
            line.setStretch(1, 1)
            self._lay.addLayout(line)
        self.setVisible(bool(texts))


class Columns(QWidget):
    """Two columns that become one when there is not enough width."""

    def __init__(self, left: QWidget, right: QWidget, break_at: int = 760, ratio: tuple[int, int] = (1, 1)):
        super().__init__()
        self._break_at = break_at
        self._box = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self._box.setContentsMargins(0, 0, 0, 0)
        self._box.setSpacing(theme.S6)
        for w, stretch in ((left, ratio[0]), (right, ratio[1])):
            w.setMinimumWidth(0)
            self._box.addWidget(w, stretch, Qt.AlignmentFlag.AlignTop)

    def resizeEvent(self, event: Any) -> None:
        wide = event.size().width() >= self._break_at
        d = QBoxLayout.Direction.LeftToRight if wide else QBoxLayout.Direction.TopToBottom
        if self._box.direction() != d:
            self._box.setDirection(d)
        super().resizeEvent(event)

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), 320), hint.height())


# ---- tables ------------------------------------------------------------------------------------
class Table(QTableView):
    """Lights the whole row under the pointer, not one cell."""

    def __init__(self) -> None:
        super().__init__()
        self._hover = -1

    def _set_hover(self, r: int) -> None:
        if r != self._hover:
            self._hover = r
            self.viewport().update()

    def mouseMoveEvent(self, event: Any) -> None:
        self._set_hover(self.rowAt(event.position().toPoint().y()))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._set_hover(-1)
        super().leaveEvent(event)

    def paintEvent(self, event: Any) -> None:
        if 0 <= self._hover < (self.model().rowCount() if self.model() else 0):
            p = QPainter(self.viewport())
            p.fillRect(0, self.rowViewportPosition(self._hover), self.viewport().width(), self.rowHeight(self._hover) - 1,
                       QColor(theme.ROW_HOVER))  # fmt: skip
            p.end()
        super().paintEvent(event)


def make_table(model: QAbstractTableModel | None = None, sortable: bool = True) -> QTableView:
    t = Table()
    t.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QTableView.SelectionMode.ExtendedSelection)
    t.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
    t.setVerticalScrollMode(QTableView.ScrollMode.ScrollPerPixel)
    t.setHorizontalScrollMode(QTableView.ScrollMode.ScrollPerPixel)
    t.setShowGrid(False)
    t.setWordWrap(False)
    t.setTabKeyNavigation(False)  # Tab leaves the table; arrow keys move inside it
    t.setMouseTracking(True)
    v = t.verticalHeader()
    v.hide()
    v.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
    v.setDefaultSectionSize(theme.ROW_H)
    h = t.horizontalHeader()
    h.setHighlightSections(False)
    h.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    h.setMinimumSectionSize(48)
    h.setResizeContentsPrecision(60)  # measure a sample of rows, not thousands
    t.setSortingEnabled(sortable)
    if model is not None:
        t.setModel(model)
    return t


class RecordsModel(QAbstractTableModel):
    """Shows a list of plain dictionaries, such as a run's result table."""

    def __init__(self, records: Sequence[dict[str, Any]], headers: dict[str, str] | None = None):
        super().__init__()
        self.records = list(records)
        self.keys: list[str] = []
        for r in self.records:
            self.keys += [k for k in r if k not in self.keys]
        self._headers = headers or {}
        self._numeric = {
            k for k in self.keys if any(isinstance(r.get(k), (int, float)) for r in self.records[:50])
        }

    def rowCount(self, parent: Index = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.records)

    def columnCount(self, parent: Index = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.keys)

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        # Qt asks for column 0 even where an empty table has no columns at all.
        if orientation is Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole and 0 <= section < len(self.keys):
            key = self.keys[section]
            return self._headers.get(key, key.replace("_", " ").capitalize())
        return None

    def data(self, index: Index, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not (0 <= index.row() < len(self.records) and 0 <= index.column() < len(self.keys)):
            return None
        key = self.keys[index.column()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            v = self.records[index.row()].get(key)
            text = ", ".join(fmt.number(x) for x in v) if isinstance(v, (list, tuple)) else "–" if fmt.missing(v) else fmt.number(v)
            return plain_tip(text) if role == Qt.ItemDataRole.ToolTipRole else text
        if role == Qt.ItemDataRole.TextAlignmentRole and key in self._numeric:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if not 0 <= column < len(self.keys):
            return
        key = self.keys[column]
        self.layoutAboutToBeChanged.emit()
        self.records = sort_missing_last(
            self.records, lambda r: r.get(key), order == Qt.SortOrder.DescendingOrder
        )
        self.layoutChanged.emit()


def sort_missing_last(items: Sequence[Any], key: Callable[[Any], Any], descending: bool) -> list[Any]:
    """Stable sort of mixed values. Missing values stay at the end in both directions."""
    present = [i for i in items if not fmt.missing(key(i))]
    absent = [i for i in items if fmt.missing(key(i))]

    def rank(i: Any) -> tuple[int, Any]:
        v = key(i)
        return (0, v) if isinstance(v, (int, float)) else (1, str(v).casefold())

    return sorted(present, key=rank, reverse=descending) + absent


# ---- dialogs -----------------------------------------------------------------------------------
class Dialog(QDialog):
    """Title, message, optional fields, then buttons with the safe choice first in tab order.

    ``danger`` is for what cannot be undone: the button says so with its colour, and Enter means Cancel.
    """

    def __init__(
        self,
        parent: QWidget | None,
        title: str,
        text: str,
        action: str,
        cancel: str | None = "Cancel",
        danger: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        self.fields = QVBoxLayout()
        self.fields.setSpacing(theme.S2)
        self.error = label(role="error", wrap=True)
        self.error.hide()
        self.ok = button(action, self.try_accept, "danger" if danger else "primary")
        self.buttons = row(None)
        safe = self.ok
        if cancel:
            stop = button(cancel, self.reject)
            stop.setAutoDefault(True)  # Enter presses the button that has the focus, never another one
            self.buttons.addWidget(stop)
            safe = stop if danger else self.ok
        self.ok.setAutoDefault(True)
        self.buttons.addWidget(self.ok)
        safe.setDefault(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(theme.S5, theme.S5, theme.S5, theme.S4)
        lay.setSpacing(theme.S3)
        lay.addWidget(label(title, "heading", wrap=True))
        if text:
            lay.addWidget(label(text, "dim", wrap=True, selectable=True))
        lay.addLayout(self.fields)
        lay.addWidget(self.error)
        lay.addSpacing(theme.S2)
        lay.addLayout(self.buttons)
        safe.setFocus()  # only counts once the button belongs to the window
        self.validate: Callable[[], str | None] = lambda: None

    def showEvent(self, event: Any) -> None:
        theme.tint_title_bar(self)
        super().showEvent(event)

    def try_accept(self) -> None:
        problem = self.validate()
        self.error.setText(problem or "")
        self.error.setVisible(bool(problem))
        if not problem:
            self.accept()


def confirm(parent: QWidget | None, title: str, text: str, action: str, danger: bool = False) -> bool:
    """Set ``danger`` when something is removed, replaced or stopped."""
    return Dialog(parent, title, text, action, danger=danger).exec() == QDialog.DialogCode.Accepted


def choose(parent: QWidget | None, title: str, text: str, *options: tuple[str, str]) -> str | None:
    """Several ways on. Each option is (key, button text), the recommended one first. None when closed."""
    d = Dialog(parent, title, text, options[0][1], cancel=None)
    picked: list[str] = []

    def take(key: str) -> None:
        picked.append(key)
        d.accept()

    d.ok.clicked.disconnect()
    d.ok.clicked.connect(lambda _checked=False: take(options[0][0]))
    for key, name in options[1:]:
        b = button(name, lambda k=key: take(k))
        b.setAutoDefault(True)
        d.buttons.insertWidget(1, b)
    return picked[0] if d.exec() == QDialog.DialogCode.Accepted and picked else None


def inform(parent: QWidget | None, title: str, text: str, details: str = "") -> None:
    d = Dialog(parent, title, text, "Close", cancel=None)
    if details:
        box = QPlainTextEdit(details)
        box.setReadOnly(True)
        box.setFont(theme.mono_font())
        box.setMinimumSize(520, 200)
        d.fields.addWidget(box)
    d.exec()


def ask_text(
    parent: QWidget | None,
    title: str,
    text: str,
    action: str,
    value: str = "",
    submit: Callable[[str], None] | None = None,
    required: str = "Please enter a name.",
) -> str | None:
    """Ask for one line. ``submit`` may raise JbvbsError, which is shown without closing the dialog."""
    from ..core.errors import JbvbsError

    d = Dialog(parent, title, text, action)
    field = QLineEdit(value)
    field.setAccessibleName(title)
    field.selectAll()
    d.fields.addWidget(field)

    def check() -> str | None:
        name = field.text().strip()
        if not name:
            return required
        try:
            if submit:
                submit(name)
        except JbvbsError as exc:
            return str(exc)
        return None

    d.validate = check
    field.setFocus()
    return field.text().strip() if d.exec() == QDialog.DialogCode.Accepted else None
