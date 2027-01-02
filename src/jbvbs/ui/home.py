"""Home screen: a greeting, one line that changes, and a tile for each big area of the application."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QCheckBox, QFrame, QLineEdit, QPushButton, QSizePolicy, QWidget

from . import greeting, icons, kit, sections, theme
from .context import AppContext
from .page import Page
from .place import LOOKUPS, UNKNOWN, TownField
from .registry import PageEntry
from .widgets import ElidedButton, button, column, label, row

NEXT_LINE_MS = 12_000
TILE_W, TILE_H = 236, 252  # the smallest width, and the height
LINKS_Y, LINK_H = 134, 27  # where the list of what is inside begins
MAX_COLUMNS = 4
PLACEHOLDER = "(placeholder)"


class Tile(QAbstractButton):
    """A large rounded button with an icon, a name and a line of text, and below them what is inside, each opening directly.
    Dimmed and without function while a placeholder."""

    def __init__(self, section: sections.Section, go: Callable[[sections.Link], Any] = lambda _link: None):
        super().__init__()
        self.links: list[QPushButton] = []
        self.inside: tuple[sections.Link, ...] = ()
        self.section, self._go = section, go
        self.set_links(section.inside if section.ready else ())
        self.setText(section.title)
        self.setAccessibleName(section.title if section.ready else f"{section.title} {PLACEHOLDER}")
        self.setAccessibleDescription(section.about)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setEnabled(section.ready)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus if section.ready else Qt.FocusPolicy.NoFocus)
        if section.ready:
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_links(self, links: Sequence[sections.Link]) -> None:
        if tuple(links) == self.inside:
            return
        for old in self.links:
            old.hide()
            old.deleteLater()
        self.links, self.inside = [], tuple(links)
        for x in links:
            b = ElidedButton(x.text)
            b.setProperty("kind", "tile-link")
            b.setIcon(icons.icon("chevron-right", theme.TEXT_DIM))
            b.setIconSize(QSize(18, 18))
            b.clicked.connect(lambda _checked=False, link=x: self._go(link))
            b.setAccessibleName(f"{self.section.title}: {x.text}")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setParent(self)
            b.setVisible(True)
            self.links.append(b)
        self._place_links()

    def sizeHint(self) -> QSize:
        return QSize(TILE_W, TILE_H)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._place_links()

    def _place_links(self) -> None:
        for i, b in enumerate(self.links):
            b.setGeometry(10, LINKS_Y + i * LINK_H, min(b.sizeHint().width(), self.width() - 20), LINK_H)

    def keyPressEvent(self, event: Any) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ready, lit = self.section.ready, self.isEnabled() and (self.underMouse() or self.hasFocus())
        if self.hasFocus():
            edge = QPen(QColor(theme.FOCUS), 3)
        elif lit:
            edge = QPen(QColor(theme.ACCENT), 2)
        else:
            edge = QPen(QColor(theme.LINE_STRONG if ready else theme.LINE), 1)
        p.setPen(edge)
        p.setBrush(QColor(theme.BG if not ready else theme.ACCENT_SOFT if self.isDown() else theme.RAISED if lit else theme.SURFACE))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), theme.corner(14), theme.corner(14))
        x, w = 18, self.width() - 36
        p.drawPixmap(x, 16, icons.pixmap(self.section.icon, theme.ACCENT_HOVER if ready else theme.DISABLED, 34, self.devicePixelRatioF()))
        font = theme.ui_font(17, QFont.Weight.DemiBold)
        p.setFont(font)
        p.setPen(QColor(theme.TEXT if ready else theme.TEXT_FAINT))
        title = QFontMetrics(font).elidedText(self.section.title, Qt.TextElideMode.ElideRight, w)
        p.drawText(QRectF(x, 58, w, 24), int(Qt.AlignmentFlag.AlignVCenter), title)
        y = 86
        if not ready:
            p.setFont(theme.ui_font(12))
            p.drawText(QRectF(x, 82, w, 18), int(Qt.AlignmentFlag.AlignVCenter), PLACEHOLDER)
            y = 104
        p.setFont(theme.ui_font(13))
        p.setPen(QColor(theme.TEXT_DIM if ready else theme.TEXT_FAINT))
        p.drawText(QRectF(x, y, w, self.height() - y - 10), int(Qt.TextFlag.TextWordWrap), self.section.about)


class TileGrid(QWidget):
    """As many columns as fit, all tiles the same size."""

    def __init__(self, tiles: list[Tile]):
        super().__init__()
        self.tiles, self.columns = tiles, 1
        for t in tiles:
            t.setParent(self)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        gap = theme.S4
        self.columns = max(1, min(MAX_COLUMNS, len(self.tiles), (self.width() + gap) // (TILE_W + gap)))
        if self.columns == 3 and len(self.tiles) == 4:
            self.columns = 2  # two and two, rather than one left over
        w = (self.width() - gap * (self.columns - 1)) // self.columns
        for i, t in enumerate(self.tiles):
            t.setGeometry(i % self.columns * (w + gap), i // self.columns * (TILE_H + gap), w, TILE_H)
        lines = -(-len(self.tiles) // self.columns)
        self.setFixedHeight(max(0, lines * (TILE_H + gap) - gap))


class HomePage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self._facts: list[str] = []
        self._turn = int(kit.recall("home.line", 0))
        self.hello = label(role="greeting", wrap=True)
        self.line = label(role="greeting-line", wrap=True)
        self.tiles = [Tile(s, self._go) for s in sections.shown()]
        for t in self.tiles:
            if t.section.ready:
                t.clicked.connect(lambda _checked=False, page=t.section.page: self.ctx.navigate(page))
        self.grid = TileGrid(self.tiles)
        self.find = button("Search everything this program can do    Ctrl+K", lambda: self.window().open_finder(), "find", "search")  # type: ignore[attr-defined]
        self.find.setAccessibleName("Search everything this program can do")
        self.body.addWidget(kit.reading_column(column(self.hello, self.line, spacing=theme.S1), self._build_question(), self._build_setup(), row(self.find, None), self.grid, max_width=kit.MAX_TILES_W))
        self._timer = QTimer(self, interval=NEXT_LINE_MS)
        self._timer.timeout.connect(self._next_line)
        self._show_name()

    def _go(self, link: sections.Link) -> None:
        self.ctx.navigate(link.page, **link.args)

    def _build_question(self) -> QWidget:
        """Asked once, on the first launch."""
        self.question = QFrame()
        self.question.setProperty("surface", "raised")
        self.name = QLineEdit()
        self.name.setMaxLength(greeting.MAX_NAME)
        self.name.setAccessibleName("Your name")
        self.name.setFixedWidth(240)
        self.name.returnPressed.connect(self._save_name)
        self.save = button("Save", self._save_name, "primary")
        self.skip = button("Skip", self._skip_name)
        self.question.setLayout(column(
            label("What should I call you?", "heading"),
            label("Kept only on this computer. You can change it in Settings.", "faint", wrap=True),
            row(self.name, self.save, self.skip, None),
            spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S4, theme.S4),
        ))  # fmt: skip
        return self.question

    def _build_setup(self) -> QWidget:
        """Asked once, after the name: without these two, half of the pages about the sky stay empty."""
        self.setup = QFrame()
        self.setup.setProperty("surface", "raised")
        self.town = TownField()
        self.town.returnPressed.connect(self._save_setup)
        self.online = QCheckBox("Look things up online")
        self.setup_problem = label(role="error", wrap=True)
        self.setup_problem.hide()
        self.setup_save = button("Save", self._save_setup, "primary")
        self.setup_skip = button("Not now", lambda: self._end_setup())
        self.setup.setLayout(column(
            label("Two things, so that no page stays empty", "heading"),
            label("Where do you observe from? This says what is up tonight. A town near you is enough, and it stays on this computer.", "dim", wrap=True),
            row(self.town, None),
            self.online,
            label(LOOKUPS.split("\n\n")[0] + " " + LOOKUPS.split("\n\n")[1], "faint", wrap=True),
            self.setup_problem,
            row(self.setup_save, self.setup_skip, label("Both can be changed in Settings.", "faint"), None),
            spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S4, theme.S4),
        ))  # fmt: skip
        return self.setup

    def _save_setup(self) -> None:
        s, text = self.ctx.settings, self.town.text().strip()
        at = self.town.place() if text else None
        if text and at is None:
            self.setup_problem.setText(UNKNOWN)
            self.setup_problem.show()
            return
        if at is not None:
            s.site_lat_deg, s.site_lon_deg = at
        s.online_enabled = s.online_enabled or self.online.isChecked()
        self._end_setup()

    def _end_setup(self) -> None:
        s = self.ctx.settings
        s.setup_asked = True
        with contextlib.suppress(OSError):
            s.save()
        self.ctx.settings_changed.emit()
        self._show_name()

    # ---- the name ------------------------------------------------------------------------------
    def _save_name(self) -> None:
        self._answer(greeting.clean_name(self.name.text()))

    def _skip_name(self) -> None:
        self._answer("")

    def _answer(self, name: str) -> None:
        s = self.ctx.settings
        s.user_name, s.name_asked = name, True
        with contextlib.suppress(OSError):  # it is still used until the application closes
            s.save()
        self.ctx.settings_changed.emit()
        self._show_name()
        self.tiles[0].setFocus()

    def _show_name(self) -> None:
        s = self.ctx.settings
        self.hello.setText(greeting.greeting(s.user_name, datetime.now().hour))
        self.question.setVisible(not s.name_asked)
        self.setup.setVisible(s.name_asked and not s.setup_asked and (s.site_lat_deg is None or not s.online_enabled))
        self.town.setVisible(s.site_lat_deg is None)

    # ---- the line below ------------------------------------------------------------------------
    def refresh(self) -> None:
        store = self.ctx.store
        self.latest.run(lambda _wanted: greeting.facts(store), self._have_facts)

    def _have_facts(self, found: list[str]) -> None:
        self._facts = found
        self._show_line()

    def _show_line(self) -> None:
        late = greeting.late_lines(datetime.now().hour)
        # Late at night the two kinds take turns, starting with a late one.
        lines = [t for i in range(max(len(late), len(self._facts))) for t in (*late[i : i + 1], *self._facts[i : i + 1])]
        self.line.setText(lines[self._turn % len(lines)] if lines else "")

    def _next_line(self) -> None:
        self._turn += 1
        self._show_name()
        self._show_line()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._show_name()
        self._show_line()
        self._timer.start()
        if not self.ctx.settings.name_asked:
            QTimer.singleShot(0, self.name, self.name.setFocus)

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self._timer.stop()
        self._turn = (self._turn + 1) % 1000  # another line next time
        kit.remember("home.line", self._turn)
