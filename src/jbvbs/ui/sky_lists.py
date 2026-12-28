"""The lists of known stars and planets behind the predictions: read once, fetched on request, kept while pages change."""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import QCoreApplication, QObject, Signal

from ..catalogues import events as ev
from ..catalogues.client import Client
from ..core.errors import Cancelled
from . import background
from .context import AppContext


def now_jd() -> float:
    return time.time() / 86400 + 2440587.5


class SkyLists(QObject):
    changed = Signal()
    step = Signal(str)  # from the download, in another thread

    def __init__(self, ctx: AppContext):
        super().__init__(ctx)
        self._ctx = ctx
        self.lists: ev.Lists | None = None
        self.ready = False  # the stored lists were looked for
        self.busy = False
        self.text = ""
        self.problem = ""
        self._reading = self._stop = False
        self._client: Client | None = None
        self.step.connect(self._stepped)
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.stop)

    @staticmethod
    def of(ctx: AppContext) -> SkyLists:
        """One for the whole application: a page is thrown away when the theme changes, a download is not."""
        return ctx.findChild(SkyLists) or SkyLists(ctx)

    def stop(self) -> None:
        self._stop = True

    @property
    def online(self) -> bool:
        return self._ctx.settings.online_enabled

    def _check(self) -> None:
        if self._stop:
            raise Cancelled

    def client(self) -> Client:
        """For small questions. Kept, because it remembers which server did not answer."""
        if self._client is None:
            self._client = Client(self._ctx.store, self._ctx.settings, self._check)
        return self._client

    def forget_client(self) -> None:
        self._client = None

    def read(self) -> None:
        if not self.ready and not self._reading:
            self._reading = True
            background.run(self, ev.load, self._have)

    def fetch(self) -> None:
        if self.busy:
            return
        self.busy, self.problem, self.text = True, "", "Connecting"
        settings, store = self._ctx.settings, self._ctx.store

        def work() -> ev.Lists:
            lists = ev.download(Client(store, settings, self._check), now_jd(), self.step.emit)
            ev.save(lists)
            return lists

        background.run(self, work, self._have, self._failed)
        self.changed.emit()

    def _stepped(self, text: str) -> None:
        self.text = text
        self.changed.emit()

    def _have(self, lists: ev.Lists | None) -> None:
        self.busy = self._reading = False
        self.ready, self.problem = True, ""
        self.lists = lists or self.lists
        self.changed.emit()

    def _failed(self, exc: Any) -> None:
        self.busy = False
        self.problem = str(exc) or type(exc).__name__
        self.changed.emit()
