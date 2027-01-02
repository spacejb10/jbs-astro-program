"""The main window: navigation, dataset selector, the current page and the activity bar."""

from __future__ import annotations

import logging
import time
from contextlib import suppress
from typing import Any

from PySide6.QtCore import QByteArray, QSize, Qt, QUrl
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QShortcut,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME, __version__
from ..core import paths
from ..core.models import Status
from ..core.settings import Settings
from ..core.store import Store
from . import background, clouds, icons, kit, registry, theme
from .activity import ActivityBar
from .context import AppContext
from .finder import Finder
from .page import Page
from .warm import Warmer
from .widgets import ElidedLabel, EmptyState, button, confirm, hline, label, plain_tip, row, tool, vline

log = logging.getLogger("jbvbs.ui")


class NavButton(QToolButton):
    def __init__(self, entry: registry.PageEntry, shortcut: str):
        super().__init__()
        self.setProperty("nav", True)
        self.setCheckable(True)
        self.setText("  " + entry.title)
        self.setIcon(icons.icon(entry.icon))
        self.setIconSize(QSize(20, 20))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # the ring then shows only to people using the keyboard
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._title, self._keys, self._count = entry.title, shortcut, 0
        self.set_count(0)

    def set_count(self, n: int) -> None:
        """How many new things wait there: shown at the right, or only in the tooltip when the bar is narrow."""
        self._count = n
        note = f", {n:,} new" if n else ""
        self.setToolTip(f"{self._title}{note}" + (f" ({self._keys})" if self._keys else ""))
        self.setAccessibleName(f"{self._title}{note}")
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self._count and self.toolButtonStyle() != Qt.ToolButtonStyle.ToolButtonIconOnly:
            p = QPainter(self)
            p.setFont(theme.ui_font(12, tabular=True))
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(self.rect().adjusted(0, 0, -12, 0), int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                       f"{self._count:,}")  # fmt: skip


class MainWindow(QMainWindow):
    def __init__(self, store: Store, settings: Settings):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(icons.app_icon())
        self.setMinimumSize(*theme.MIN_WINDOW)
        self.ctx = AppContext(store, settings, self)
        self._history: list[str] = []
        self.opened_at = 0.0  # when a page was last opened, see warm.py
        self.warmer: Warmer | None = None
        self._build()
        self.ctx.navigate_requested.connect(lambda key, kwargs: self.navigate(key, **kwargs))
        self.ctx.dataset_changed.connect(self._dataset_changed)
        self.ctx.data_changed.connect(self._data_changed)
        self.ctx.updates.close_wanted.connect(self.close, Qt.ConnectionType.QueuedConnection)  # after the click is dealt with
        self.ctx.theme_requested.connect(self.set_theme, Qt.ConnectionType.QueuedConnection)
        QShortcut(QKeySequence("F5"), self, self._refresh_current)
        QShortcut(QKeySequence("Ctrl+K"), self, self.open_finder)
        for entry, keys in self._shortcuts():
            QShortcut(QKeySequence(keys), self, lambda k=entry.key: self.navigate(k))
        self.ctx.detect_hardware()
        self.navigate(registry.HOME)

    # ---- construction --------------------------------------------------------------------------
    @staticmethod
    def _entries() -> list[registry.PageEntry]:
        """All pages in the order of the navigation."""
        return sorted(registry.PAGES, key=lambda p: p.section == registry.BOTTOM)

    @classmethod
    def _shortcuts(cls) -> list[tuple[registry.PageEntry, str]]:
        return [(e, registry.KEYS[e.key]) for e in cls._entries() if e.key in registry.KEYS]

    def _build(self) -> None:
        """Everything inside the window. Called again when the theme changes, so that nothing keeps an old colour."""
        self.pages: dict[str, Page] = {}
        self._seen: dict[str, int | None] = {}  # dataset each page was last told about
        self._stale: set[str] = set()
        self.current_key: str | None = None
        self.stack = QStackedWidget()
        self._broken = EmptyState()
        self.stack.addWidget(self._broken)
        main = QVBoxLayout()
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        main.addWidget(self._build_header())
        main.addWidget(hline())
        news = kit.Banner()
        self.ctx.updates.attach(news)
        main.addWidget(news)
        main.addWidget(self._build_about())
        main.addWidget(self.stack, 1)
        self.activity = ActivityBar(self.ctx)
        main.addWidget(self.activity)
        root = QWidget()
        root.setProperty("surface", "bg")
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._build_nav())
        lay.addWidget(vline())
        lay.addLayout(main, 1)
        self.setCentralWidget(root)  # deletes the previous one
        self._fill_datasets()

    def set_theme(self, key: str) -> None:
        """Restyle the whole application at once and come back to the page that was open."""
        page = self.current_key or registry.HOME
        app = QApplication.instance()
        assert isinstance(app, QApplication)
        self.setUpdatesEnabled(False)
        try:
            theme.use(key)
            theme.apply(app)
            self._build()
            self._set_nav_wide(self._nav_fits(self.size()))
            self.navigate(page)
        finally:
            self.setUpdatesEnabled(True)
        if self.warmer is not None:
            self.warmer.start()
        theme.tint_title_bar(self)

    def _build_nav(self) -> QWidget:
        self.nav = QWidget()
        self.nav.setObjectName("nav")
        self.nav.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.nav.setAccessibleName("Pages")
        lay = QVBoxLayout(self.nav)
        lay.setContentsMargins(theme.S2, theme.S4, theme.S2, theme.S3)
        lay.setSpacing(2)
        mark = QLabel()
        mark.setPixmap(icons.app_icon().pixmap(QSize(24, 24), self.devicePixelRatioF()))
        mark.setToolTip(f"{APP_NAME}, version {__version__}")
        self._find = QToolButton()
        self._find.setProperty("find", True)
        self._find.setText("  Search")
        self._find.setIcon(icons.icon("search"))
        self._find.setIconSize(QSize(20, 20))
        self._find.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._find.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._find.setToolTip("Search everything the application can do (Ctrl+K)")
        self._find.setAccessibleName("Search everything the application can do")
        self._find.clicked.connect(lambda _checked=False: self.open_finder())
        self._mark = mark
        self._brand_row = brand = row(mark, self._find, spacing=theme.S2, margins=(theme.S2, 0, 0, theme.S3))
        lay.addLayout(brand)
        self._nav_group = QButtonGroup(self)
        self._nav_buttons: dict[str, NavButton] = {}
        self._nav_heads: dict[str, QPushButton] = {}
        self._folded = {g for g in kit.recall("nav.folded", []) if isinstance(g, str)}  # what the user closed
        section = None
        shortcuts = {e.key: keys for e, keys in self._shortcuts()}
        for entry in self._entries():
            if not entry.in_menu:
                continue
            if entry.section == registry.BOTTOM:
                if section != registry.BOTTOM:
                    lay.addStretch(1)
            elif entry.section != section and entry.section:
                heading = button(entry.section, lambda g=entry.section: self._fold(g), "group", tip="Show or hide these pages")
                heading.setIconSize(QSize(14, 14))
                self._nav_heads[entry.section] = heading
                lay.addWidget(heading)
            section = entry.section
            b = NavButton(entry, shortcuts.get(entry.key, ""))
            b.clicked.connect(lambda _checked=False, k=entry.key: self.navigate(k))
            self._nav_group.addButton(b)
            self._nav_buttons[entry.key] = b
            lay.addWidget(b)
        self._set_nav_wide(True)
        return self.nav

    @staticmethod
    def _nav_fits(size: QSize) -> bool:
        return size.width() >= theme.NAV_COLLAPSE_BELOW and size.height() >= theme.NAV_COLLAPSE_LOW

    def _set_nav_wide(self, wide: bool) -> None:
        self._nav_wide = wide
        self.nav.setFixedWidth(theme.NAV_WIDE if wide else theme.NAV_NARROW)
        # every page has to fit into the smallest window as well
        lay = self.nav.layout()
        lay.setContentsMargins(theme.S2, theme.S4 if wide else theme.S1, theme.S2, theme.S3 if wide else 0)
        lay.setSpacing(2 if wide else 0)
        self._brand_row.setContentsMargins(theme.S2 if wide else 0, 0, 0, theme.S2 if wide else 0)
        self._mark.setVisible(wide)
        for h in self._nav_heads.values():
            h.setVisible(wide)
        style = Qt.ToolButtonStyle.ToolButtonTextBesideIcon if wide else Qt.ToolButtonStyle.ToolButtonIconOnly
        for b in (*self._nav_buttons.values(), self._find):
            b.setToolButtonStyle(style)
        self._show_groups()

    def _fold(self, group: str) -> None:
        self._folded ^= {group}
        kit.remember("nav.folded", sorted(self._folded))
        self._show_groups()

    def _show_groups(self) -> None:
        """A closed group still shows the page that is open. The narrow bar has no headings, so it shows all."""
        for e in self._entries():
            b = self._nav_buttons.get(e.key)
            if b is not None:
                b.setVisible(not self._nav_wide or e.section not in self._folded or e.key == self.current_key)
        for group, h in self._nav_heads.items():
            closed = group in self._folded
            h.setIcon(icons.icon("chevron-right" if closed else "chevron-down", theme.TEXT_FAINT))
            h.setAccessibleName(f"{group}, {'closed' if closed else 'open'}")

    # ---- finding things ------------------------------------------------------------------------
    def open_finder(self) -> None:
        d = Finder(self)
        if d.exec() and d.chosen is not None:
            self.navigate(d.chosen.page, **d.chosen.args)
        d.deleteLater()

    def _build_about(self) -> QWidget:
        """One line below the title that says what the page is for, until the user closes it."""
        self.ctx.about_changed.connect(self._show_about)
        self._about = QWidget()
        self._about_text = ElidedLabel()
        self._about_text.setProperty("role", "dim")
        close = tool("close", "Hide this line on every page. The ? beside the title brings it back", self._toggle_about)
        line = row(self._about_text, close, spacing=theme.S2, margins=(theme.S5, 2, theme.S4, 2))
        line.setStretch(0, 1)
        self._about.setLayout(line)
        return self._about

    def _toggle_about(self) -> None:
        kit.remember("nav.about", not kit.recall("nav.about", True))
        self._show_about()

    def _show_about(self) -> None:
        e = registry.entry(self.current_key or "")
        text = e.about if e else ""
        self._about_text.setText(text)
        self._title.setToolTip(plain_tip(text))
        on = bool(kit.recall("nav.about", True))
        page = self.pages.get(self.current_key or "")
        done = page is not None and getattr(page, "explained", False)
        self._about.setVisible(bool(text) and on and not done and self.current_key != registry.HOME)  # Home explains itself
        self._what.setVisible(bool(text) and not on and self.current_key != registry.HOME)

    def _build_header(self) -> QWidget:
        header = QWidget()
        header.setFixedHeight(theme.HEADER_H)
        self._back = tool("back", "Back to the previous page", self.go_back, "Alt+Left")
        self._title = label(role="title")
        self._what = tool("help", "What this page is for", self._toggle_about)
        self._what.hide()
        self._tools = QStackedWidget()  # what the open page puts in this row
        self._tools.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._no_tools = QWidget()
        self._tools.addWidget(self._no_tools)
        self.dataset_box = QComboBox()
        self.dataset_box.setAccessibleName("Dataset")
        self.dataset_box.setToolTip("The dataset all pages show")
        self.dataset_box.setMinimumWidth(110)
        self.dataset_box.setMaximumWidth(240)
        self.dataset_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.dataset_box.activated.connect(lambda i: self.ctx.set_dataset(self.dataset_box.itemData(i)))
        header.setLayout(
            row(self._back, self._title, self._what, self._tools, self.dataset_box, spacing=theme.S3,
                margins=(theme.S5, 0, theme.S5, 0))
        )  # fmt: skip
        return header

    def _fit_dataset_box(self) -> None:
        """Room for the whole name where the window is wide enough; the tooltip always has it."""
        box, name = self.dataset_box, self.dataset_box.currentText()
        needs = box.fontMetrics().horizontalAdvance(name) + 42  # the padding and the arrow of the style
        box.setMinimumWidth(max(110, min(240, needs)) if self.width() >= 1280 else 110)
        box.setToolTip(plain_tip(f"{name}\nThe dataset all pages show" if name else "The dataset all pages show"))

    def _show_dataset_box(self) -> None:
        wanted = self.current_key is None or registry.uses_dataset(self.current_key)
        self.dataset_box.setVisible(wanted and self.dataset_box.count() > 0)

    # ---- datasets ------------------------------------------------------------------------------
    def _fill_datasets(self) -> None:
        datasets = self.ctx.store.datasets()
        self.dataset_box.blockSignals(True)
        self.dataset_box.clear()
        for d in datasets:
            self.dataset_box.addItem(d.name, d.id)
        i = self.dataset_box.findData(self.ctx.dataset_id)
        self.dataset_box.setCurrentIndex(i)
        self.dataset_box.blockSignals(False)
        self._fit_dataset_box()
        self._show_dataset_box()
        if self.ctx.dataset_id is not None and i < 0:  # the chosen dataset was removed
            self.ctx.set_dataset(datasets[0].id if datasets else None)
        self._count_new()

    def _count_new(self) -> None:
        ds, store, b = self.ctx.dataset_id, self.ctx.store, self._nav_buttons.get("candidates")
        if b is None:
            return
        if ds is None:
            b.set_count(0)
        else:
            background.run(b, lambda: len(store.candidates(ds, status=Status.NEW)), b.set_count)

    def _dataset_changed(self, dataset_id: int | None) -> None:
        self.dataset_box.setCurrentIndex(self.dataset_box.findData(dataset_id))
        self._fit_dataset_box()
        self._count_new()
        self._sync_current()

    def _data_changed(self) -> None:
        self._fill_datasets()
        self._stale = set(self.pages)
        self._sync_current()

    def _refresh_current(self) -> None:
        if self.current_key:
            self._stale.add(self.current_key)
            self._sync_current()

    def _sync_current(self) -> None:
        """Bring the visible page up to date; hidden pages wait until they are opened."""
        key = self.current_key
        page = self.pages.get(key) if key else None
        if key is None or page is None:
            return
        if self._seen.get(key, "never") != self.ctx.dataset_id:
            self._seen[key] = self.ctx.dataset_id
            self._stale.discard(key)
            page.on_dataset_changed(self.ctx.dataset_id)
        elif key in self._stale:
            self._stale.discard(key)
            page.refresh()

    # ---- navigation ----------------------------------------------------------------------------
    def make_page(self, entry: registry.PageEntry) -> Page:
        page = registry.load(entry)(self.ctx, entry)
        self.pages[entry.key] = page
        self.stack.addWidget(page)
        self._tools.addWidget(page.tools)
        return page

    def warm_up(self) -> None:
        """Get the other pages ready in quiet moments."""
        self.warmer = self.warmer or Warmer(self)
        self.warmer.start()

    def navigate(self, page_key: str, **kwargs: Any) -> None:
        entry = registry.entry(page_key)
        if entry is None:
            log.warning("no page called %s", page_key)
            return
        if self.current_key and self.current_key != page_key:
            self._history = [*self._history[-20:], self.current_key]
        self.current_key = page_key
        self._title.setText(entry.title)
        self._back.setEnabled(bool(self._history))
        self._nav_buttons[page_key if entry.in_menu else registry.HOME].setChecked(True)
        self._show_groups()
        self._show_about()
        self._show_dataset_box()
        page = self.pages.get(page_key)
        if page is None:
            try:
                page = self.make_page(entry)
            except Exception as exc:
                log.exception("page %s could not be built", page_key)
                self._broken.set(
                    "error", f"{entry.title} could not be opened", f"{exc}. The details are in the log file.",
                    ("Try again", lambda: self.navigate(page_key)),
                    ("Open the log folder", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.logs_dir())))),
                )  # fmt: skip
                self.stack.setCurrentWidget(self._broken)
                self._tools.setCurrentWidget(self._no_tools)
                return
        self.opened_at = time.monotonic()
        self.stack.setCurrentWidget(page)
        self._tools.setCurrentWidget(page.tools)
        self._sync_current()
        if kwargs:
            page.activate(**kwargs)

    def go_back(self) -> None:
        if self._history:
            key = self._history.pop()
            self.current_key = None
            self.navigate(key)

    # ---- window --------------------------------------------------------------------------------
    def resizeEvent(self, event: QResizeEvent) -> None:
        wide = self._nav_fits(event.size())
        if wide != self._nav_wide:
            self._set_nav_wide(wide)
        self._fit_dataset_box()
        super().resizeEvent(event)

    def bring_to_front(self) -> None:
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event: QCloseEvent) -> None:
        current = self.ctx.jobs.current
        if current and not confirm(
            self,
            "Stop and close?",
            f"“{current.label}” is still running. Closing stops it. Results from finished modules are kept.",
            "Stop and close",
            danger=True,
        ):
            event.ignore()
            return
        self._save_state()
        self.ctx.jobs.shutdown()
        self.ctx.updates.stop()
        background.shutdown()
        event.accept()

    def _save_state(self) -> None:
        s = self.ctx.settings
        s.window = bytes(self.saveGeometry().toBase64().data()).decode("ascii")
        with suppress(OSError):  # closing must not fail over a remembered window size
            s.save()

    def showEvent(self, event: QShowEvent) -> None:
        theme.tint_title_bar(self)
        super().showEvent(event)

    def show_sized(self) -> None:
        """Open as it was last time; the first time at a comfortable size, or maximised on a small screen."""
        area = self.screen().availableGeometry()
        saved = QByteArray.fromBase64(self.ctx.settings.window.encode("ascii", "ignore"))
        if not saved.isEmpty() and self.restoreGeometry(saved):  # Qt keeps the window on a screen that exists
            self.show()
        elif area.width() < 1500 or area.height() < 850:
            self.resize(min(1200, area.width()), min(700, area.height()))
            self.showMaximized()
        else:
            self.resize(min(1500, int(area.width() * 0.85)), min(950, int(area.height() * 0.88)))
            self.show()
        clouds.as_left(self)
        self.stack.setFocus()  # otherwise Qt focuses the first page button
