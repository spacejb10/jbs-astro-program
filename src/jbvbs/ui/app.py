"""Starts the interface: logging, error dialog, single instance, main window."""

from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import shutil
import sqlite3
import sys
import traceback
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import TracebackType

from PySide6.QtCore import QLockFile, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

from .. import APP_NAME, __version__
from ..core import paths, privacy, settings
from ..core.errors import JbvbsError
from ..core.models import RunStatus
from ..core.store import Store
from . import icons, theme
from .widgets import choose, inform

log = logging.getLogger("jbvbs.ui")
APP_ID = "JB.VibecodedBS"


def start_logging() -> None:
    handler = logging.handlers.RotatingFileHandler(
        paths.logs_dir() / "interface.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(privacy.LogFormatter(privacy.LOG_FORMAT))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    logging.captureWarnings(True)
    # A crash inside Qt or a C library leaves no Python traceback, so ask for one.
    crash = open(paths.logs_dir() / "crash.log", "a", encoding="utf-8")  # noqa: SIM115 - must stay open
    faulthandler.enable(crash)


class ErrorReporter:
    """Shows unexpected errors in words and keeps the application running."""

    def __init__(self) -> None:
        self._showing = False
        self._seen: set[str] = set()

    def __call__(self, kind: type[BaseException], value: BaseException, tb: TracebackType | None) -> None:
        if issubclass(kind, KeyboardInterrupt):
            QApplication.quit()
            return
        details = privacy.clean("".join(traceback.format_exception(kind, value, tb)))  # it can be copied from the message
        log.error("unexpected error\n%s", details)
        expected = isinstance(value, JbvbsError)
        if self._showing or (not expected and details in self._seen) or QApplication.instance() is None:
            return  # a repeating fault (in a paint event, say) must not open a dialog each time
        self._seen.add(details)
        self._showing = True

        def show() -> None:
            try:
                if expected:
                    inform(QApplication.activeWindow(), "That did not work", str(value))
                else:
                    inform(
                        QApplication.activeWindow(),
                        "Something went wrong",
                        "The application is still running and your data is safe, but the last action may not have finished. "
                        f"Try it again. If it keeps happening, the log is in {paths.logs_dir()}.",
                        details,
                    )
            finally:
                self._showing = False

        QTimer.singleShot(0, show)  # never open a dialog from inside a paint or model call


def _windows_identity() -> None:
    """Gives the taskbar its own group and icon instead of Python's."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)


def _server_name() -> str:
    import hashlib

    return "jbvbs-" + hashlib.sha256(str(paths.home()).casefold().encode()).hexdigest()[:16]


def _wake_other_instance() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.AllowSetForegroundWindow(-1)
    socket = QLocalSocket()
    socket.connectToServer(_server_name())
    socket.waitForConnected(1500)
    socket.disconnectFromServer()


def usable(database: Path) -> bool:
    """Whether a backup is whole and really is an investigation database."""
    try:
        with closing(sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)) as db:
            db.execute("SELECT COUNT(*) FROM candidates").fetchone()
            return db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    except sqlite3.Error:
        return False


def database_agreed() -> bool:
    """Never start quietly with an empty database where there used to be one. False means the user chose to leave."""
    while (backups := paths.lost_database()) is not None:
        good = next((b for b in backups if usable(b)), None)
        log.warning("the database is missing from %s; backup: %s", paths.home(), good)
        text = (
            f"The folder {paths.home()} was used before, but the file {paths.database().name} is gone from it. "
            "It may have been moved, renamed or deleted.\n\nYour exposures are not affected."
        )
        options = [("open", "Open the folder"), ("new", "Start with an empty one"), ("quit", "Quit")]
        if good:
            made = datetime.fromtimestamp(good.stat().st_mtime)
            text += f"\n\nThe newest backup is from {made:%d %B %Y, %H:%M}. Restoring it makes a copy; the backup stays."
            options.insert(0, ("restore", "Restore the newest backup"))
        answer = choose(None, "Your investigation database is missing", text, *options)
        if answer == "restore" and good:
            shutil.copy2(good, paths.database())
            log.info("restored %s", good)
        elif answer == "new":
            log.info("the user chose to start with an empty database")
            return True
        elif answer == "open":
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.home())))
        else:
            return False
    return True


def run(argv: list[str]) -> int:
    start_logging()
    _windows_identity()
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setWindowIcon(icons.app_icon())
    prefs = settings.load()
    theme.use(prefs.theme)
    theme.apply(app)
    sys.excepthook = ErrorReporter()
    log.info("starting version %s", __version__)

    # Two copies would mark each other's runs as crashed, so the second one just raises the first.
    lock = QLockFile(str(paths.home() / "running.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(200):
        _wake_other_instance()
        return 0
    if not database_agreed():
        return 0
    try:
        store = Store()
        stale = store.close_unfinished_runs(
            RunStatus.INTERRUPTED, "The application or the computer stopped before this run finished."
        )
        if stale:
            log.info("marked %d unfinished runs as interrupted", stale)
    except Exception as exc:
        log.exception("the database could not be opened")
        inform(
            None,
            "The investigation database could not be opened",
            f"{exc}\n\nFile: {paths.database()}\n\nClose other programs that may be using it, then start again.",
        )
        return 1

    from .window import MainWindow

    window = MainWindow(store, prefs)
    server = QLocalServer()
    QLocalServer.removeServer(_server_name())
    if server.listen(_server_name()):
        server.newConnection.connect(
            lambda: (server.nextPendingConnection().close(), window.bring_to_front())
        )
    window.show_sized()
    QTimer.singleShot(300, window, window.warm_up)  # once the home screen stands
    QTimer.singleShot(1500, window, window.ctx.updates.begin)
    code = app.exec()
    server.close()
    store.close()
    lock.unlock()
    log.info("closed")
    return code
