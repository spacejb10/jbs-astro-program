"""What the Deep Sky page is working on. It outlives the page, which is built again when the theme changes.

The picture is held here only. It is never added to a dataset, so no analysis can reach it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QCoreApplication, QObject, Signal

from ..catalogues import deepsky as ds
from ..catalogues.client import Client, OfflineMiss
from ..core.errors import Cancelled, JbvbsError
from . import background, kit
from .context import AppContext

log = logging.getLogger("jbvbs.deepsky")

RECENT = "deepsky.recent"
MAX_SIDE = 2048


@dataclass(slots=True)
class Opened:
    picture: Any  # ingest.pictures.Picture
    display: Any  # imaging.display.DisplayImage
    lights: Any = None  # imaging.visible.Lights
    found: ds.Found = field(default_factory=ds.Found)


def shown(p: Any) -> Any:
    """The picture for the screen: a processed one as its maker left it, any other one brightened."""
    from ..imaging.display import stretch_to_u8

    if p.white is not None:
        return stretch_to_u8(p.raw, p.bayer, MAX_SIDE, "linear", 0.0, p.white)
    return stretch_to_u8(p.raw, p.bayer, MAX_SIDE)


def locate(o: Opened, found: ds.Found) -> ds.Found:
    """Keep what lies in the picture, with its place there and whether it can be seen."""
    from ..imaging import visible

    p = o.picture
    x, y = p.to_pixels([t.ra for t in found.things], [t.dec for t in found.things])
    for t, a, b in zip(found.things, x, y, strict=True):
        t.x, t.y = float(a), float(b)
    found.things = [t for t in found.things if t.x == t.x]
    scale = p.scale

    def place(t: ds.Thing) -> Any:
        return visible.Place(t.x, t.y, (t.size or 0) * 60 / scale, t.star_like)

    if o.lights is not None:
        points = [place(t) for t in found.things if t.gaia]
        clouds = [place(t) for t in found.things if t.hides]
        far = [t for t in found.things if t.kind in (ds.GALAXY, ds.QUASAR)]
        for t, seen in zip(far, visible.judge(o.lights, [place(t) for t in far], scale, points, clouds), strict=True):
            # Every quasar looks like a star, so the entry in the star list is usually the quasar itself.
            t.seen = visible.SEEN if t.kind == ds.QUASAR and seen == visible.UNSURE and not clouds else seen
    return found


class DeepSky(QObject):
    opened = Signal()  # another picture, or none
    changed = Signal()  # objects, progress or a problem
    step = Signal(int, str)
    part = Signal(int, object)

    def __init__(self, ctx: AppContext):
        super().__init__(ctx)
        self._ctx = ctx
        self.now: Opened | None = None
        self.name = ""
        self.chosen: ds.Thing | None = None
        self.busy = ""  # what is being done, in words
        self.problem = ""  # why a picture could not be opened
        self.solve_problem = ""
        self.lookup_problem = ""
        self.looked_up = False
        self._token = 0
        self._stop = False
        self._lock = threading.Lock()  # one picture in memory at a time
        self.step.connect(self._stepped)
        self.part.connect(self._part)
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.stop)

    @staticmethod
    def of(ctx: AppContext) -> DeepSky:
        return ctx.findChild(DeepSky) or DeepSky(ctx)

    def stop(self) -> None:
        self._stop = True

    @property
    def online(self) -> bool:
        return self._ctx.settings.online_enabled

    def client(self, check: Callable[[], None] = lambda: None) -> Client:
        from ..catalogues.answers import Answers

        return Client(Answers(), self._ctx.settings, check)  # type: ignore[arg-type]

    def _checker(self, token: int) -> Callable[[], None]:
        def check() -> None:
            if self._stop or token != self._token:
                raise Cancelled

        return check

    # ---- opening -------------------------------------------------------------------------------
    def open(self, path: str | Path) -> None:
        path = Path(path)
        self._token += 1
        token, check = self._token, self._checker(self._token)
        self.now, self.chosen, self.name = None, None, path.name
        self.problem = self.solve_problem = self.lookup_problem = ""
        self.looked_up = False
        self.busy = f"Opening {path.name}"
        self.opened.emit()

        def work() -> Opened:
            from ..ingest.pictures import open_picture

            with self._lock:
                check()
                p = open_picture(path)
                check()
                return Opened(p, shown(p))

        def done(o: Opened) -> None:
            if token != self._token:
                return
            self.now, self.busy = o, ""
            known = [str(path), *(r for r in kit.recall(RECENT, []) if r != str(path))]
            kit.remember(RECENT, known[:8])
            self.opened.emit()
            if o.picture.wcs is not None:
                self.check_position()

        background.run(self, work, done, lambda exc: self._failed(token, exc, "problem"))

    def _failed(self, token: int, exc: Exception, where: str) -> None:
        if token != self._token or isinstance(exc, Cancelled):
            return
        self.busy = ""
        if isinstance(exc, MemoryError):
            text = "There is not enough free memory for this picture. Close other programs and try again."
        elif isinstance(exc, JbvbsError):
            text = str(exc)
        else:
            text = f"Something unexpected went wrong ({type(exc).__name__}). The log file has the details."
        setattr(self, where, text)
        (self.opened if where == "problem" else self.changed).emit()

    # ---- position ------------------------------------------------------------------------------
    def check_position(self) -> None:
        """Files can carry the position of another target. The stars show it, and mostly also the right one."""
        o = self.now
        if o is None or self.busy or o.picture.wcs is None:
            return
        token, check = self._token, self._checker(self._token)
        self.busy = "Checking the position with the stars"
        self.changed.emit()

        def work() -> Opened:
            from ..catalogues import solver
            from ..ingest.pictures import check_position

            client = self.client(check)
            say = lambda: self.step.emit(token, "The position in this file does not fit its stars. Searching for the right one, which can take some minutes")  # noqa: E731
            p = check_position(o.picture, lambda e, at, m: solver.correct(e, at, m, client, check, say))
            return o if p is o.picture else Opened(p, shown(p) if p.flipped != o.picture.flipped else o.display)

        def done(new: Opened) -> None:
            if token == self._token:
                self.now, self.busy = new, ""
                if new is not o:
                    self.opened.emit()
                self.look_up()

        def failed(exc: Exception) -> None:  # the position is then used as it was, unchecked
            if token == self._token and not isinstance(exc, Cancelled):
                log.warning("The position could not be checked", exc_info=exc)
                self.busy = ""
                self.look_up()

        background.run(self, work, done, failed)

    def solve(self) -> None:
        o = self.now
        if o is None or self.busy or o.picture.wcs is not None:
            return
        token = self._token
        self.busy, self.solve_problem = "Finding the position from the stars. This can take some minutes", ""
        self.changed.emit()

        def work() -> Opened:
            from ..catalogues import solver
            from ..ingest.pictures import solve

            check = self._checker(token)
            client = self.client(check)
            p = solve(o.picture, self._ctx.settings, lambda: self._stop or token != self._token, lambda e, at: solver.solve_anywhere(e, at, client, check))
            return Opened(p, shown(p))

        def done(new: Opened) -> None:
            if token == self._token:
                self.now, self.busy = new, ""
                self.opened.emit()
                self.look_up()

        background.run(self, work, done, lambda exc: self._failed(token, exc, "solve_problem"))

    # ---- catalogues ----------------------------------------------------------------------------
    def look_up(self) -> None:
        """Ask the catalogues, or read their stored answers when lookups are off."""
        o = self.now
        if o is None or o.picture.wcs is None or self.busy:
            return
        token, check = self._token, self._checker(self._token)
        self.busy, self.lookup_problem = "Looking for everything that stands out from the sky", ""
        self.changed.emit()

        def work() -> ds.Found:
            from ..imaging import visible
            from ..ingest.pictures import green

            if o.lights is None:
                o.lights = visible.detect(green(o.picture), 2 if o.picture.bayer else 1)
            check()
            survey = ds.Survey(self.client(check), *o.picture.field())
            found = survey.ask(
                lambda name, i, n: self.step.emit(token, f"Asking {name}, {i + 1} of {n}"),
                lambda f: self.part.emit(token, locate(o, f)),
            )
            return locate(o, found)

        def done(found: ds.Found) -> None:
            if token == self._token:
                self.busy, self.looked_up = "", True
                self._take(found)

        background.run(self, work, done, lambda exc: self._failed(token, exc, "lookup_problem"))

    def _stepped(self, token: int, text: str) -> None:
        if token == self._token:
            self.busy = text
            self.changed.emit()

    def _part(self, token: int, found: ds.Found) -> None:
        if token == self._token:
            self._take(found)

    def _take(self, found: ds.Found) -> None:
        assert self.now is not None
        self.now.found = found
        if self.chosen is not None:  # the same object in the new list, or the one that was looked up by itself
            old = self.chosen
            self.chosen = next((t for t in found.things if t.name == old.name or (t.gaia and t.gaia == old.gaia)), old)
            if self.chosen is not old and self.chosen.distance is None:
                self.chosen.distance, self.chosen.width_ly = old.distance, old.width_ly
        self.changed.emit()

    # ---- one object ----------------------------------------------------------------------------
    def choose(self, t: ds.Thing | None, done: Callable[[str], None] = lambda _problem: None) -> None:
        """Select it, and ask for what is only known star by star. ``done`` gets the reason if that failed."""
        self.chosen = t
        if t is None or not t.gaia:
            done("")
            return
        token = self._token
        background.run(
            self, lambda: ds.details_of_star(self.client(self._checker(token)), t),
            lambda _t: done(""), lambda exc: done(self._why(exc)),
        )  # fmt: skip

    def look_at(self, x: float, y: float, reach_px: float, done: Callable[[ds.Thing | None, str], None]) -> None:
        """Ask the whole star catalogue about a place where nothing is known yet."""
        assert self.now is not None
        p, token = self.now.picture, self._token
        ra, dec = p.to_sky(x, y)

        def work() -> ds.Thing | None:
            t = ds.star_at(self.client(self._checker(token)), ra, dec, min(30.0, reach_px * p.scale))
            if t is not None:
                a, b = p.to_pixels(t.ra, t.dec)
                t.x, t.y = float(a[0]), float(b[0])
            return t if t is not None and t.x == t.x else None

        background.run(self, work, lambda t: token == self._token and done(t, ""),
                       lambda exc: token == self._token and done(None, self._why(exc)))  # fmt: skip

    def _why(self, exc: Exception) -> str:
        if isinstance(exc, OfflineMiss):
            return "It was not looked up before, and online lookups are off."
        return "" if isinstance(exc, Cancelled) else "The star catalogue did not answer. Try again later."
