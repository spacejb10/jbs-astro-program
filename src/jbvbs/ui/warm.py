"""Gets the pages ready while nobody is doing anything, so that the first click on one opens it at once.

What a page needs from other libraries is loaded in a worker. The pages themselves can only be built on the UI thread, so that
happens one small step at a time, and only while the mouse rests and no page was opened just now. Nothing is looked up, calculated
or asked from the internet here: a page does that when it is opened, as before.
"""

from __future__ import annotations

import logging
import time
from importlib import import_module
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication

from . import background, registry, sections

if TYPE_CHECKING:
    from .window import MainWindow

log = logging.getLogger("jbvbs.ui")

STEP_MS = 60
QUIET = 0.25  # seconds without mouse movement before a step
AFTER_OPENING = 1.0  # seconds that a page just opened has for itself
# the slow ones among what the pages import; none of them may use Qt, since they are loaded outside the UI thread
LIBRARIES = ("astropy.io.fits", "erfa", "jbvbs.ingest.reader", "jbvbs.catalogues.deepsky", "jbvbs.photometry.timing", "jbvbs.reporting.content",
             "jbvbs.planetary.views", "jbvbs.lunar.coming", "jbvbs.lunar.best", "jbvbs.solar.eclipses", "jbvbs.solar.station",
             "jbvbs.radio.meteors", "jbvbs.radio.jupiter", "jbvbs.radio.pulsars", "jbvbs.radio.callisto", "jbvbs.radio.detect")  # fmt: skip


def load_libraries() -> None:
    for name in LIBRARIES:
        import_module(name)
    from ..lunar import relief

    relief.first()  # the Moon can then be drawn at once


def order() -> list[str]:
    """What the home screen shows first, then the others."""
    first = [s.page for s in sections.shown() if s.ready]
    return first + [e.key for e in registry.PAGES if e.key not in first and e.key != registry.HOME]


class Warmer(QObject):
    def __init__(self, window: MainWindow):
        super().__init__(window)
        self.window = window
        self.todo: list[str] = []
        self.loaded: set[str] = set()  # pages whose code is there
        self._mouse, self._since = QCursor.pos(), time.monotonic()
        self._timer = QTimer(self, interval=STEP_MS)
        self._timer.timeout.connect(self._step)

    def start(self) -> None:
        """Also after a change of theme, which throws all pages away."""
        self.todo = order()
        background.run(self, load_libraries, lambda _none: self._timer.start(), lambda _exc: self._timer.start())

    def stop(self) -> None:
        self.todo = []
        self._timer.stop()

    def _quiet(self) -> bool:
        now, mouse = time.monotonic(), QCursor.pos()
        if mouse != self._mouse or QApplication.mouseButtons():
            self._mouse, self._since = mouse, now
        return now - self._since > QUIET and now - self.window.opened_at > AFTER_OPENING and QApplication.activeModalWidget() is None

    def _step(self) -> None:
        self.todo = [k for k in self.todo if k not in self.window.pages]
        if not self.todo:
            self._timer.stop()
        elif self._quiet():
            key = self.todo[0]
            entry = registry.entry(key)
            assert entry is not None
            try:
                if key not in self.loaded:
                    registry.load(entry)
                    self.loaded.add(key)
                else:
                    self.window.make_page(entry)
            except Exception:
                log.exception("page %s could not be made ready", key)
                self.todo.remove(key)  # opening it will say what is wrong
