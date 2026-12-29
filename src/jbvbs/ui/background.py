"""Run a function off the UI thread and deliver its result back on it."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QThreadPool, Signal, Slot
from shiboken6 import isValid

from ..core.errors import JbvbsError

log = logging.getLogger("jbvbs.ui")


class _Bridge(QObject):
    """Lives in the UI thread; the queued signal is what moves a result across threads."""

    ready = Signal(object, object, object)

    def __init__(self) -> None:
        super().__init__()
        self.ready.connect(self._deliver)

    @Slot(object, object, object)
    def _deliver(self, owner: QObject, callback: Callable[[Any], None] | None, value: Any) -> None:
        if callback is not None and isValid(owner):
            callback(value)


_bridge: _Bridge | None = None
_pool: QThreadPool | None = None
_slow: QThreadPool | None = None  # for downloads, so that they never hold up the pages


def pool() -> QThreadPool:
    global _bridge, _pool, _slow
    if _pool is None or not isValid(_pool):
        _bridge = _Bridge()
        _pool = QThreadPool()
        _pool.setMaxThreadCount(2)  # one slow image read must not block a quick query
        _slow = QThreadPool()
        _slow.setMaxThreadCount(1)
    return _pool


def run(
    owner: QObject,
    fn: Callable[[], Any],
    done: Callable[[Any], None],
    error: Callable[[Exception], None] | None = None,
    slow: bool = False,
) -> None:
    """Call from the UI thread. ``done``/``error`` run there too, unless ``owner`` is gone by then."""
    threads = pool()
    if slow and _slow is not None:
        threads = _slow
    bridge = _bridge
    assert bridge is not None

    def work() -> None:
        try:
            value = fn()
        except Exception as exc:
            if isinstance(exc, JbvbsError):  # an expected problem that explains itself
                log.warning("%s", exc)
            else:
                log.exception("background task failed")
            bridge.ready.emit(owner, error, exc)
        else:
            bridge.ready.emit(owner, done, value)

    threads.start(work)


class Latest:
    """Runs tasks where only the newest result matters, such as reloading after quick clicks."""

    def __init__(self, owner: QObject):
        self._owner = owner
        self._token = 0

    def cancel(self) -> None:
        self._token += 1

    def run(
        self,
        fn: Callable[[Callable[[], bool]], Any],
        done: Callable[[Any], None],
        error: Callable[[Exception], None] | None = None,
    ) -> None:
        """``fn`` gets a function that tells it whether its result is still wanted."""
        self._token += 1
        token = self._token

        def wanted() -> bool:
            return token == self._token

        run(
            self._owner,
            lambda: fn(wanted) if wanted() else None,
            lambda value: done(value) if wanted() else None,
            lambda exc: error(exc) if error and wanted() else None,
        )


def shutdown() -> None:
    if _pool is not None and isValid(_pool):
        _pool.clear()
        if _slow is not None:
            _slow.clear()
        _pool.waitForDone(5000)  # the longest, the next good time of each planet, takes about 4 s
