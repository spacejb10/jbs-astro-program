"""Tells the user about a newer version and installs it when asked. The work itself is in ``core/updates.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtGui import QDesktopServices

from .. import __version__
from ..core import updates
from . import background

if TYPE_CHECKING:
    from .context import AppContext
    from .kit import Banner

ASK = (
    "Shall this program look for a new version each time it starts? It asks GitHub one question that is the same for everybody. "
    "Nothing about you or your exposures is sent. You can change this in Settings."
)


class Updates(QObject):
    """One for the whole application. ``changed`` says that ``status`` is new; ``close_wanted`` that the installer waits."""

    changed = Signal()
    close_wanted = Signal()
    _progress = Signal(int)

    def __init__(self, ctx: AppContext):
        super().__init__(ctx)
        self.ctx = ctx
        self.status = ""  # one sentence, for Settings
        self.release: updates.Release | None = None  # a newer one
        self.busy = False
        self._percent: int | None = None  # of a download
        self._stop = False
        self._message: tuple[str, str, tuple, bool] | None = None
        self._banner: Banner | None = None
        self._progress.connect(self._show_progress)
        ctx.settings_changed.connect(self._answered)

    # ---- the message at the top ----------------------------------------------------------------
    def attach(self, banner: Banner) -> None:
        """The window builds a new banner when the theme changes."""
        self._banner = banner
        banner.dismissed.connect(self._dismissed)
        self._show(self._message)

    def _say(self, kind: str, text: str, *actions: tuple[str, Any], closable: bool = True) -> None:
        self._show((kind, text, actions, closable))

    def _show(self, message: tuple[str, str, tuple, bool] | None) -> None:
        self._message = message
        if self._banner is None:
            return
        if message is None:
            self._banner.hide()
        else:
            kind, text, actions, closable = message
            self._banner.show_message(kind, text, *actions, closable=closable)

    def _dismissed(self) -> None:
        self._message = None  # until the next start

    # ---- asking once ---------------------------------------------------------------------------
    def begin(self) -> None:
        """Called once the window stands."""
        cfg = self.ctx.settings
        background.run(self, updates.tidy, lambda _none: None)
        if cfg.update_checks:
            self.check()
        elif not cfg.update_asked and cfg.name_asked:  # on the very first start Home asks for a name; one question is enough
            self._say("info", ASK, ("Yes, look", lambda: self.allow(True)), ("No", lambda: self.allow(False)), closable=False)

    def _answered(self) -> None:
        """The question may also have been answered in Settings."""
        if self.ctx.settings.update_asked and self._message is not None and self._message[1] == ASK:
            self._show(None)

    def allow(self, on: bool) -> None:
        cfg = self.ctx.settings
        cfg.update_checks, cfg.update_asked = on, True
        self._show(None)
        try:
            cfg.save()
        except OSError:
            self._say("warn", "Your answer could not be saved, so it holds only until you close the program.")
        self.ctx.settings_changed.emit()
        if on:
            self.check()

    # ---- looking -------------------------------------------------------------------------------
    def check(self) -> None:
        """A failure is only shown in Settings: being offline is not worth a message at every start."""
        if self.busy:
            return
        self.busy = True
        self._set_status("Asking GitHub...")

        def done(found: updates.Release) -> None:
            self.busy = False
            if updates.newer(found):
                self.release = found
                self._set_status(f"Version {found.version} is available. You have {__version__}.")
                self._offer()
            else:
                self.release = None
                self._set_status(f"You have the newest version, {__version__}.")

        def failed(exc: Exception) -> None:
            self.busy = False
            self._set_status(str(exc) if isinstance(exc, updates.UpdateError) else "The check did not work.")

        background.run(self, updates.latest, done, failed, slow=True)

    def _set_status(self, text: str) -> None:
        self.status = text
        self.changed.emit()

    def _offer(self) -> None:
        r = self.release
        assert r is not None
        text = f"Version {r.version} is available. You have {__version__}."
        news = ("What's new", self.open_page)
        if updates.is_installed() and r.url:
            text += f" The download is {r.size / 1e6:.0f} MB. Your datasets, results and settings are kept."
            self._say("info", text, ("Update", self.update), news)
        else:  # not from the installer, so it cannot replace itself
            self._say("info", text, ("Open the download page", self.open_page))

    def open_page(self) -> None:
        if self.release is not None:
            QDesktopServices.openUrl(QUrl(self.release.page))

    # ---- installing ----------------------------------------------------------------------------
    def update(self) -> None:
        r = self.release
        if r is None or self.busy:
            return
        self.busy, self._stop, self._percent = True, False, None
        self._show_progress(0)

        def report(share: float) -> None:
            self._progress.emit(int(100 * share))

        def done(installer: Any) -> None:
            self.busy, self._percent = False, None
            self._ready(installer)

        def failed(exc: Exception) -> None:
            self.busy, self._percent = False, None
            if isinstance(exc, updates.Stopped):
                self._offer()
            else:
                self._failed(exc)

        background.run(self, lambda: updates.download(r, report, lambda: self._stop), done, failed, slow=True)

    def _show_progress(self, percent: int) -> None:
        if self.busy and not self._stop and percent != self._percent and self.release is not None:
            self._percent = percent
            self._say("info", f"Downloading version {self.release.version}: {percent} %. You can go on working.",
                      ("Stop", self.stop), closable=False)  # fmt: skip

    def stop(self) -> None:
        self._stop = True
        if self._percent is not None and self.busy:
            self._say("info", "Stopping the download.", closable=False)

    def _ready(self, installer: Any) -> None:
        assert self.release is not None
        self._say(
            "good",
            f"Version {self.release.version} is ready. The program closes and the installer opens: follow its steps, and it starts "
            "the new version at the end.",
            ("Close and install", lambda: self._install(installer)),
        )

    def _install(self, installer: Any) -> None:
        assert self.release is not None
        if self.ctx.jobs.current is not None:
            self._say("warn", f"“{self.ctx.jobs.current.label}” is still running. Install the update when it has finished.",
                      ("Close and install", lambda: self._install(installer)))  # fmt: skip
            return
        try:
            updates.start(installer, self.release)
        except updates.UpdateError as exc:
            self._failed(exc)
            return
        self.close_wanted.emit()

    def _failed(self, exc: Exception) -> None:
        text = str(exc) if isinstance(exc, updates.UpdateError) else "The update did not work."
        self._say("error", text, ("Try again", self.update), ("Open the download page", self.open_page))
