"""Base class of every page.

A page puts its main controls in ``self.tool_row``, in the window's top row beside the title, and everything else in
``self.body``. It is thrown away and built again when the theme changes, so it must keep nothing that matters only in
itself, and connect to signals of the context with bound methods, never with a lambda (that would outlive the page).

Life cycle, driven by the main window:
* The page is built the first time it is opened.
* ``on_dataset_changed(id)`` is called once before it is first shown and again whenever it is shown (or
  visible) and the chosen dataset is a different one. The default calls ``refresh()``.
* ``refresh()`` is called when stored data changed: at once if visible, otherwise when next shown.
* ``activate(**kwargs)`` is called last, when another page navigates here with arguments.
Slow queries belong in ``self.latest.run(...)`` (see background.py), never directly in ``refresh``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QStackedLayout, QVBoxLayout, QWidget

from . import registry, theme
from .background import Latest
from .context import AppContext
from .widgets import EmptyState, row


class _Tools(QWidget):
    """The page's part of the top row. Not an event filter: several pages have one of their own."""

    def __init__(self, page: Page):
        super().__init__()
        self._page = page

    def event(self, e: QEvent) -> bool:
        done = super().event(e)
        if e.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._page.fit_tools()
        return done


class Page(QWidget):
    def __init__(self, ctx: AppContext, entry: registry.PageEntry):
        super().__init__()
        self.ctx = ctx
        self.entry = entry
        self.key, self.title, self.section, self.icon = entry.key, entry.title, entry.section, entry.icon
        self.latest = Latest(self)
        self.setProperty("surface", "bg")
        self.tools = _Tools(self)  # shown in the window's top row while this page is open
        self.tool_row = row(spacing=theme.S2)
        self.tools.setLayout(self.tool_row)
        self._squeezing = False
        self._stack = QStackedLayout(self)
        self.content = QWidget()
        self.body = QVBoxLayout(self.content)  # put the page's widgets in here
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(0)
        self._empty = EmptyState()
        self._stack.addWidget(self.content)
        self._stack.addWidget(self._empty)

    # ---- override these ------------------------------------------------------------------------
    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self.refresh()

    def refresh(self) -> None:
        """Reload what is shown from the store."""

    def activate(self, **kwargs: Any) -> None:
        """Show the thing named by the arguments, for example ``candidate_id=12``."""

    @property
    def explained(self) -> bool:
        """Whether what is shown now needs no line about what the page is for. ``ctx.about_changed`` says that this changed."""
        return False

    # ---- the top row ---------------------------------------------------------------------------
    def fit_tools(self) -> None:
        """Called when the room in the top row may have changed. Override it with ``squeeze`` where buttons can be cut off."""

    def squeeze(self, *steps: Callable[[bool], Any]) -> None:
        """Take the steps one after the other until nothing in the top row is cut off. Each is called with True to
        save room and with False to undo that."""
        if self._squeezing:  # a button that appears resizes the row at once, which would start this again
            return
        self._squeezing = True
        try:
            for _ in range(3):  # the window can change its size meanwhile
                room = self._tool_room()
                for step in steps:
                    step(False)
                for step in steps:
                    self.tool_row.invalidate()
                    if self.tool_row.minimumSize().width() <= room:
                        break
                    step(True)
                if self._tool_room() == room:
                    break
            self.tool_row.invalidate()
            self.tool_row.activate()  # places the buttons anew even when the row itself keeps its size
        finally:
            self._squeezing = False

    def _tool_room(self) -> int:
        """The width left for the tools. Worked out from the rest of the row, never from the present size of the tools,
        which depends on what they show."""
        stack = self.tools.parentWidget()
        header = stack.parentWidget() if stack is not None else None
        lay = header.layout() if header is not None else None
        if header is None or lay is None:
            return 1_000_000
        m = lay.contentsMargins()
        room = header.width() - m.left() - m.right()
        for i in range(lay.count()):
            w = lay.itemAt(i).widget()
            if w is not None and w is not stack and not w.isHidden():
                room -= lay.itemAt(i).minimumSize().width() + lay.spacing()
        return room

    # ---- empty states --------------------------------------------------------------------------
    def show_empty(self, title: str, body: str, *actions: tuple[str, Callable[[], Any]]) -> None:
        """Replace the content with a message that says what to do next."""
        self._empty.set(self.icon, title, body, *actions)
        self._stack.setCurrentWidget(self._empty)

    def show_no_data(self) -> None:
        """The standard message when there is no dataset or it holds no exposures."""
        actions = (
            [("Import exposures", lambda: self.ctx.navigate("datasets", import_now=True))]
            if self.ctx.has_page("datasets")
            else []
        )
        self.show_empty(
            "No exposures yet",
            "Import a folder of exposures (FITS, XISF, or raw photos from a DSLR) to begin. The files are only read, never changed.",
            *actions,
        )

    def show_loading(self, what: str = "Loading") -> None:
        """Say that something is coming, rather than showing zeros or the previous dataset."""
        self._empty.set("clock", what, "")
        self._stack.setCurrentWidget(self._empty)

    def show_content(self) -> None:
        self._stack.setCurrentWidget(self.content)

    @property
    def is_empty(self) -> bool:
        return self._stack.currentWidget() is self._empty

    @property
    def empty_title(self) -> str:
        return self._empty.title_text if self.is_empty else ""
