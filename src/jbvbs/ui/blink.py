"""Blink page: flick through the exposures of a dataset to spot bad ones, and leave those out of the analysis.

Two rules hold everywhere here. A picture is only ever drawn together with the name of its own exposure: until it is ready
the previous one stays with its own name during playback, or nothing is shown after a jump. And the exposures are only read.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QPainter, QShortcut, QTransform
from PySide6.QtWidgets import QAbstractButton, QApplication, QComboBox, QLineEdit, QPlainTextEdit, QTextEdit

from ..core import hardware, paths
from ..core.errors import JbvbsError
from ..core.models import Exposure
from . import blink_run as br
from . import exposure_model as em
from . import format as fmt
from . import kit, run_facts
from .background import Latest
from .blink_parts import (
    BlinkCanvas,
    ListPanel,
    OptionsPanel,
    Transport,
    clock,
    differ_text,
    quiet_focus,
    show_keys,
    size_text,
)
from .context import AppContext
from .fit_row import FitRow
from .page import Page
from .registry import PageEntry
from .widgets import button, column, tool

SHARP_AFTER_MS = 250  # a picture is looked at, not just passed, before its file is read at full size
REASON_MS = 10_000  # how long the reasons stay on the picture during playback
FOLLOW_S = 0.18  # the list moves along at most this often: painting it takes as long as painting the picture
GB = 1024**3


@dataclass(slots=True)
class Picture:
    data: np.ndarray
    scale: float
    offset: float
    raw_shape: tuple[int, int]


@dataclass(slots=True)
class Reference:
    """What one kind of exposure is shown like."""

    exposure_id: int | None  # None: none of them could be read
    levels: Any = None  # imaging.display.Levels


@dataclass(slots=True)
class Prepared:
    """What came back from the worker. It carries its own exposure, so it can never be taken for another one."""

    exposure_id: int | None = None
    picture: Picture | None = None
    setup: tuple | None = None
    reference: Reference | None = None
    problems: dict[int, str] | None = None


class BlinkPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.everything: list[Exposure] = []
        self.choice = br.Choice()
        self.run = br.Run()
        self.index = 0
        self.playing = False
        self.waiting = False  # playback has to wait for the next picture
        self.direction = 1
        self.shelf = br.Shelf()
        self.references: dict[tuple, Reference] = {}
        self.problems: dict[int, str] = {}  # exposure id -> why it cannot be shown
        self.prepared: set[int] = set()  # on disk or in memory
        self.changes = br.Changes()
        self.shown_id: int | None = None  # exposure whose picture is on the screen
        self.aligned: dict[int, np.ndarray] | None = None
        self._extra = em.Extra()
        self._names: dict[int, str] = {}  # sessions
        self._analysed = False
        self._active = False  # on the screen: nothing is prepared or played otherwise
        self._loaded = False
        self._own_change = False
        self._goto: int | None = None
        self._closed_notes: set[str] = set()
        self._due = 0.0
        self._followed = 0.0  # when the list last moved along
        self._library: Any = None  # imaging.blink.PictureLibrary, made in the worker
        self._library_lock = threading.Lock()
        self._busy = False
        self._work, self._sharp, self._align = Latest(self), Latest(self), Latest(self)

        self.canvas = BlinkCanvas()
        self.scene = self.canvas.scene
        self.banner = kit.Banner()
        self.transport = Transport()
        self.listing, self.options = ListPanel(), OptionsPanel()
        self.panel = kit.SidePanel(memory="blink", width=450)
        self.panel.add("list", "Exposures", self.listing)
        self.panel.add("options", "Brightness and playback", self.options)
        lay = self.listing.parentWidget().layout()  # the table takes the whole height, not only what it needs
        lay.takeAt(1)
        self.host = kit.PanelHost(self.canvas, self.panel, replace_below=680)
        self.body.addLayout(column(self.banner, self.host, self.transport, spacing=0))
        self.body.itemAt(0).layout().setStretch(1, 1)
        self._build_tools()
        self._timer = QTimer(self, singleShot=True, timerType=Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self._sharp_soon = QTimer(self, singleShot=True, interval=SHARP_AFTER_MS)
        self._sharp_soon.timeout.connect(self._sharpen)
        self._reason_gone = QTimer(self, singleShot=True, interval=REASON_MS)
        self._reason_gone.timeout.connect(self.canvas.hide_reasons)
        self._connect()
        self._add_keys()
        self.panel.restore("list")

    # ---- construction --------------------------------------------------------------------------
    def _build_tools(self) -> None:
        self.exclude_button = button("Exclude", self.toggle_excluded, "quiet", "close", "Leave this exposure out of every analysis (X)")
        self.undo_button = button("Undo", self.undo, "quiet", "back", "Undo the last change made on this visit (Ctrl+Z)")
        self.view_button = button("Open in Image viewer", self._open_viewer, "quiet", "viewer", "Open this exposure in Image viewer")
        self.list_button = button("Exposures", None, "quiet", "panel", "The list of exposures")
        self.options_button = button("Options", None, "quiet", "adjust", "Brightness, order of playback, and lining up stars")
        self.keys_button = tool("help", "Keys on this page", lambda: show_keys(self))
        self.panel.attach("list", self.list_button)
        self.panel.attach("options", self.options_button)
        self.view_button.setVisible(self.ctx.has_page("viewer"))
        self._texts = {b: b.text() for b in (self.undo_button, self.view_button, self.list_button, self.options_button)}
        for b, text in self._texts.items():
            b.setAccessibleName(text)
        quiet_focus(self.exclude_button, self.keys_button, *self._texts)
        self._short = 0
        self.bar = FitRow(
            self.exclude_button, self.undo_button, None, self.view_button, self.list_button, self.options_button, self.keys_button,
            steps=[lambda n=n: self._shrink(n) for n in range(4)],
        )  # fmt: skip
        self.tool_row.addWidget(self.bar, 1)

    def _shrink(self, step: int) -> None:
        self._short = step
        for b, text in self._texts.items():
            first = b in (self.undo_button, self.view_button)
            b.setText("" if step >= (1 if first else 2) else text)
        self._name_exclude()

    def _name_exclude(self) -> None:
        e = self.current
        out = e is not None and e.excluded
        self.exclude_button.setText("" if self._short >= 3 else "Restore" if out else "Exclude")
        self.exclude_button.setAccessibleName("Restore this exposure" if out else "Exclude this exposure")
        self.exclude_button.setToolTip("Use this exposure in analysis again (X)" if out else "Leave this exposure out of every analysis (X)")

    def _connect(self) -> None:
        self.transport.stepped.connect(self.step)
        self.transport.toggled.connect(self.toggle_play)
        self.transport.scrubbed.connect(self._jump)
        self.transport.speed_changed.connect(self._speed_changed)
        self.listing.picked.connect(self._jump)
        self.listing.filtered.connect(self._filtered)
        self.listing.change.connect(self._change_ids)
        self.listing.model.ticked.connect(lambda i, used: self._change_ids([i], not used, None))
        self.options.mode_changed.connect(self._restretch)
        self.options.use_as_reference.connect(self._use_as_reference)
        self.options.order_changed.connect(self._order_changed)
        self.options.kinds_changed.connect(self._kinds_changed)
        self.options.line_up_changed.connect(self._line_up_changed)
        self.canvas.reason_chosen.connect(lambda ids, r: self._change_ids(ids, True, r))
        self.panel.changed.connect(self._panel_changed)
        self.banner.dismissed.connect(self._note_closed)
        self.scene.zoomed.connect(self._zoomed)
        self.scene.set_color(self.ctx.settings.color_close_ups)
        self.ctx.color_changed.connect(self.scene.set_color)

    def _add_keys(self) -> None:
        for keys, action, repeats in (
            ("Space", self.toggle_play, False), ("Left", lambda: self.step(-1), True), ("Right", lambda: self.step(1), True),
            ("Home", lambda: self._end(-1), False), ("End", lambda: self._end(1), False),
            ("Up", lambda: self.transport.faster(1), True), ("Down", lambda: self.transport.faster(-1), True),
            ("X", self.toggle_excluded, False), ("Ctrl+Z", self.undo, False),
            ("F", self.scene.fit, False), ("1", lambda: self.scene.set_zoom(1), False),
        ):  # fmt: skip
            s = QShortcut(QKeySequence(keys), self, lambda a=action, k=keys: self._key(k, a))
            s.setAutoRepeat(repeats)

    def _key(self, keys: str, action: Callable[[], Any]) -> None:
        at = QApplication.focusWidget()
        if self.is_empty or isinstance(at, (QLineEdit, QPlainTextEdit, QTextEdit)):
            return
        if keys == "Space" and isinstance(at, QAbstractButton):  # reached with Tab: there Space presses it, as everywhere
            at.click()
        elif keys == "Space" and isinstance(at, QComboBox):
            at.showPopup()
        else:
            action()

    # ---- loading -------------------------------------------------------------------------------
    @property
    def current(self) -> Exposure | None:
        return self.run.exposures[self.index] if 0 <= self.index < len(self.run.exposures) else None

    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self.pause()
        self._stop_work()
        self.latest.cancel()
        self._loaded = False
        self.everything, self.choice, self.run, self.index = [], br.Choice(), br.Run(), 0
        self.references, self.problems, self.prepared = {}, {}, set()
        self._closed_notes.clear()
        self._goto = None
        self.changes.clear()
        self.shelf.clear()
        self._forget_alignment()
        self.canvas.hide_reasons()
        self.shown_id = None
        self.scene.clear_image()
        self.scene.fitted = True
        self.banner.hide()
        self.refresh()

    def refresh(self) -> None:
        store, ds = self.ctx.store, self.ctx.dataset_id
        if ds is None:
            self.pause()
            self.show_no_data()
            return
        if not self._loaded:
            self.show_loading("Reading the exposures")
        if not self._own_change:  # read again on request, or after an import: the files may be back
            self.problems = {}
            self._forget_alignment()

        def load(_wanted: Any) -> tuple[list[Exposure], dict[int, str], em.Extra, bool]:
            exposures = store.exposures(ds)
            for e in exposures:
                e.header = {}  # large, and the worker reads the one it needs
            runs = store.runs(ds)
            extra = em.Extra()
            em.measured_by(runs, extra)
            return exposures, {s.id: run_facts.session_name(s) for s in store.sessions(ds)}, extra, any(r.status == "completed" for r in runs)

        self.latest.run(load, lambda r: self._listed(*r), self._not_listed)

    def _not_listed(self, exc: Exception) -> None:
        self.show_empty("The exposures could not be listed", f"{exc}. The details are in the log.", ("Try again", self.refresh))

    def show_empty(self, title: str, body: str, *actions: tuple[str, Callable[[], Any]]) -> None:
        self.pause()
        self.bar.hide()
        super().show_empty(title, body, *actions)

    def _listed(self, exposures: list[Exposure], names: dict[int, str], extra: em.Extra, analysed: bool) -> None:
        self._loaded = True
        self.everything, self._names, self._extra, self._analysed = exposures, names, extra, analysed
        self._rebuild()

    def _rebuild(self) -> None:
        """Work out the run again. What is on the screen stays when it is still part of it."""
        if not self._loaded:
            return
        before = self.current.id if self.current else None
        old = [e.id for e in self.run.exposures]
        if self.choice.ids is not None and not any(e.id in self.choice.ids for e in self.everything):
            self.choice = br.Choice()  # they are gone
        self.run = br.make_run(self.everything, self.choice)
        if not self.everything:
            self.show_no_data()
            return
        if not self.run.sessions:
            self.show_empty("No light exposures", "This dataset only holds darks, flats, bias or stacked images. They are left out here "
                            "unless you ask for them.", ("Show them", lambda: self.options.others.setChecked(True)))  # fmt: skip
            return
        self.bar.show()
        self.show_content()
        ids = [e.id for e in self.run.exposures]
        self._extra.number = {i: n for n, i in enumerate(ids, 1) if i is not None}
        self._extra.note = self.problems
        self.listing.model.show(self.run.exposures, self._extra)
        self.listing.fill(self.run, self.choice, self._names)
        self.listing.show_notes()
        self.bar.refit(again=True)
        wanted = self._goto if self._goto in ids else before
        found = wanted in ids
        jumped, self._goto = self._goto is not None, None
        if ids != old or jumped or self.shown_id is None:
            if ids != old:
                self.pause()
            self._go(ids.index(wanted) if found else self._first(), by_hand=False)
        else:
            self._describe()
            self._kick()
        self._notes()

    def _first(self) -> int:
        return next((n for n, ok in enumerate(self._playable()) if ok), 0)

    def activate(self, exposure_ids: list[int] | None = None, exposure_id: int | None = None, **_: Any) -> None:
        """Show only the exposures chosen on another page, or start at one of them."""
        if exposure_ids:
            self.choice = br.Choice(ids=frozenset(exposure_ids))
            self._closed_notes.clear()
        self._goto = exposure_id
        if exposure_ids or exposure_id is not None:
            self._rebuild()

    def _filtered(self) -> None:
        p, c = self.listing, self.choice
        self.choice = br.Choice(c.ids, p.chosen(p.session, br.EVERY), p.chosen(p.filter, br.EVERY), p.chosen(p.sizes, None), c.everything)
        self._rebuild()
        if not self.run.exposures:  # a session without that filter: give up the filter, not the page
            self.choice = br.Choice(c.ids, self.choice.session, br.EVERY, None, c.everything)
            self._rebuild()

    def _choose_size(self, size: br.Size) -> None:
        c = self.choice
        self.choice = br.Choice(c.ids, c.session, c.filter, size, c.everything)
        self._rebuild()

    def _kinds_changed(self) -> None:
        self.choice = br.Choice(self.choice.ids, everything=self.options.others.isChecked())
        self._rebuild()

    def _show_all(self) -> None:
        self.choice = br.Choice(everything=self.options.others.isChecked())
        self._rebuild()

    # ---- one message at a time -------------------------------------------------------------------
    def _notes(self) -> None:
        """What the user should know about this run, the most important first."""
        run, items = self.run, []
        if len(self.changes) and self._analysed and not self.playing:
            items.append(("again", "Analyses that already ran used the exposures as they were then. Run them again for your changes to count.",
                          [("Open Analysis", lambda: self.ctx.navigate("analysis"))] if self.ctx.has_page("analysis") else []))  # fmt: skip
        if self.choice.ids is not None:
            items.append(("chosen", f"Only the {fmt.count(sum(n for _, n in run.sessions), 'exposure')} you chose in Datasets.", [("Show all", self._show_all)]))
        others = [s for s in run.sizes if s[0] != run.size]
        if others and run.size:
            items.append(("sizes", f"These exposures have different image sizes, which cannot be flicked through together. Shown now: {size_text(run.size)}.",
                          [(f"Show {size_text(s)} ({n:,})", lambda s=s: self._choose_size(s)) for s, n in others[:2]]))  # fmt: skip
        if self.options.same and (differs := differ_text(br.what_differs(run.exposures))):
            items.append(("differ", differs, []))
        for key, text, actions in items:
            if key not in self._closed_notes:
                self._note_key = key
                self.banner.show_message("info", text, *actions)
                return
        self.banner.hide()

    def _note_closed(self) -> None:
        self._closed_notes.add(self._note_key)
        self._notes()

    # ---- moving --------------------------------------------------------------------------------
    def _playable(self) -> list[bool]:
        skip = self.options.skip.isChecked()
        return [e.id not in self.problems and not (skip and e.excluded) for e in self.run.exposures]

    def step(self, by: int) -> None:
        self.pause()
        at = br.neighbour(self.index, by, self._playable())
        if at is not None:
            self.direction = by
            self._go(at)

    def _end(self, side: int) -> None:
        self.pause()
        ok = [n for n, good in enumerate(self._playable()) if good]
        if ok:
            self.direction = -side  # from there the pictures are needed inwards
            self._go(ok[0] if side < 0 else ok[-1])

    def _jump(self, at: int) -> None:
        self.pause()
        if 0 <= at < len(self.run.exposures):
            self.direction = 1 if at >= self.index else -1
            self._go(at)

    def _go(self, at: int, by_hand: bool = True) -> None:
        """Make another exposure the present one: its name, its mark and its picture change together."""
        self.index = at
        self._sharp.cancel()
        self._sharp_soon.stop()
        e = self.current
        if e is None:
            return
        if by_hand:
            self.canvas.hide_reasons()
        self._draw()
        self._describe()
        self._kick()

    def _draw(self) -> None:
        """The picture of the present exposure, or nothing. Never that of another one."""
        e = self.current
        if e is None or e.id is None:
            return
        if e.id in self.problems:
            self.shown_id = None
            self.scene.blank()
            self.canvas.set_loading("")
            self.canvas.show_problem(f"{e.name} cannot be shown", f"{self.problems[e.id]} It is skipped during playback.")
            return
        self.canvas.clear_problem()
        picture = self.shelf.get(e.id)
        self._place(e.id)
        if picture is None:
            self.shown_id = None
            self.scene.blank()
            choosing = self.options.same and br.setup(e) not in self.references
            self.canvas.set_loading("Comparing a few exposures to choose the reference" if choosing else "Preparing the picture")
            return
        self.scene.set_picture(picture.data, picture.scale, picture.offset, picture.raw_shape)
        self.shown_id = e.id
        self.canvas.set_loading("")
        self._smooth()
        if not self.playing:
            self._sharp_soon.start()

    def _describe(self) -> None:
        e = self.current
        if e is None:
            return
        self.transport.set_position(self.index, len(self.run.exposures))
        when = f"{fmt.date_time(e.date_obs)} UTC" if e.date_obs else "Time not recorded"
        self.canvas.set_caption(e.name, when + ("   (reference)" if self._is_reference(e) else ""), clock(e, False))
        reason = f": {e.exclude_reason}" if e.exclude_reason else ""
        self.canvas.set_excluded("" if e.excluded else None, f"Excluded from analysis{reason}")
        self.canvas.setAccessibleName(f"Exposure {self.index + 1}, {e.name}" + (", excluded from analysis" if e.excluded else ""))
        now = time.monotonic()
        if not self.playing or now - self._followed > FOLLOW_S:
            self._followed = now
            self.listing.follow(e.id, select=not self.playing)
        if e.excluded and not self.playing and self.canvas.why.isHidden() and e.id is not None:
            self.canvas.ask_reason([e.id], f"Exposure {self.index + 1:,} is excluded. Reason, if you like:", e.exclude_reason)
        self._name_exclude()
        self.undo_button.setEnabled(bool(len(self.changes)))
        self._describe_reference()
        self._show_progress()

    def _show_progress(self) -> None:
        total = len(self.run.exposures)
        done = sum(e.id in self.prepared or e.id in self.problems for e in self.run.exposures)
        text = f"Preparing {done:,} of {total:,}" if done < total else ""
        if self.waiting:
            text = f"Waiting, {text[:1].lower()}{text[1:]}" if text else "Waiting for the next picture"
        self.transport.progress.setText(text)
        self.transport.progress.setVisible(bool(text))

    # ---- playback ------------------------------------------------------------------------------
    def toggle_play(self) -> None:
        self.pause() if self.playing else self.play()

    def play(self) -> None:
        if self.playing or not self._active or self.is_empty:
            return
        if br.advance(self.index, 1, self._playable(), self.options.order.currentData()) is None:
            return  # nothing else to show
        self.playing, self.direction = True, 1
        self._sharp.cancel()
        self._sharp_soon.stop()
        self.canvas.hide_reasons()
        self.transport.show_playing(True)
        if self.shown_id is not None and self.current is not None:
            self._draw()  # back to the reduced picture, which frees the large one
        self._due = time.monotonic()
        self._wait_a_turn()
        self._notes()
        self._kick()

    def pause(self) -> None:
        if not self.playing:
            return
        self.playing = self.waiting = False
        self._timer.stop()
        self.transport.show_playing(False)
        self.listing.follow(self.current.id if self.current else None, select=True)
        self._show_progress()
        self._sharp_soon.start()
        self._notes()

    def _wait_a_turn(self) -> None:
        """Until the next exposure is due. Time lost by waiting for a picture is not made up by rushing."""
        now, turn = time.monotonic(), 1 / self.transport.per_second
        self._due = max(self._due + turn, now)
        self._timer.start(round(1000 * (self._due - now)))

    def _speed_changed(self) -> None:
        if self.playing and not self.waiting:
            self._due = time.monotonic()
            self._wait_a_turn()

    def _tick(self) -> None:
        if not self.playing:
            return
        found = br.advance(self.index, self.direction, self._playable(), self.options.order.currentData())
        if found is None:
            self.pause()
            return
        at, self.direction = found
        if self.run.exposures[at].id not in self.shelf:
            if not self.waiting:
                self.waiting = True
                self._show_progress()
            self._kick()
            return
        if self.waiting:
            self.waiting, self._due = False, time.monotonic()
        self._go(at, by_hand=False)
        self._wait_a_turn()

    def _order_changed(self) -> None:
        self.direction = 1
        if self.waiting:
            self._tick()
        self._kick()

    # ---- preparing pictures ----------------------------------------------------------------------
    def _order(self) -> list[int]:
        """Exposure ids, soonest needed first."""
        order = br.ranking(self.index, self.direction, self._playable(), self.options.order.currentData())
        return [i for n in order if (i := self.run.exposures[n].id) is not None]

    def _budget(self) -> int:
        free, floor = hardware.available_ram_gb() * GB, self.ctx.settings.min_free_ram_gb * GB
        return br.memory_budget(free, self.shelf.size, floor)

    def _stop_work(self) -> None:
        self._work.cancel()
        self._sharp.cancel()
        self._sharp_soon.stop()
        self._busy = False

    def _kick(self) -> None:
        """Give the worker the next thing to do, one at a time: a file being read is enough for disk and memory."""
        if self._busy or not self._active or not self.run.exposures:
            return
        order, budget = self._order(), self._budget()
        self.shelf.trim(budget, order)
        bad = self.problems.__contains__
        i = self.shelf.next_missing(budget, order, bad)
        by_id = {e.id: e for e in self.run.exposures}
        keep = i is not None
        if i is None:  # memory is full: get the rest ready on disk
            i = next((k for k in order if k not in self.prepared and not bad(k)), None)
        if i is None:
            return
        e, levels = by_id[i], None
        if keep and self.options.same:
            known = self.references.get(br.setup(e))
            if known is None or (known.levels is None and known.exposure_id is not None):
                self._find_reference(br.setup(e), known.exposure_id if known else None)
                return
            levels = known.levels
        store = self.ctx.store

        def work(library: Any, wanted: Callable[[], bool]) -> Prepared | None:
            try:
                full = store.exposure(i) or e
                if not keep and library.has(full):
                    return Prepared(i)
                r = library.get(full, wanted)
            except (JbvbsError, OSError, ValueError, MemoryError) as exc:
                return Prepared(i, problems={i: _why(exc)})
            if r is None:
                return None
            return Prepared(i, Picture(r.picture(levels), r.scale, r.offset, r.raw_shape) if keep else None)

        self._start(work)

    def _find_reference(self, setup: tuple, chosen: int | None) -> None:
        """Read the levels of the reference of one kind; choose it first unless the user has."""
        same = [e for e in self.run.exposures if br.setup(e) == setup and e.id not in self.problems]
        if chosen is None:
            chosen, sample = br.reference_sample(same, self._extra.sky)
        else:
            sample = []
        rest = [e for e in same if e not in sample]
        store = self.ctx.store

        def work(library: Any, wanted: Callable[[], bool]) -> Prepared | None:
            found: dict[int, Any] = {}
            problems: dict[int, str] = {}
            first = [e for e in same if e.id == chosen] if chosen is not None else sample
            for e in [*first, *(x for x in rest if x not in first)]:
                if found and e not in first:  # the others are only needed when none of the first could be read
                    break
                assert e.id is not None
                try:
                    r = library.get(store.exposure(e.id) or e, wanted)
                except (JbvbsError, OSError, ValueError, MemoryError) as exc:
                    problems[e.id] = _why(exc)
                    continue
                if r is None or not wanted():
                    return None
                found[e.id] = r
            best = br.middle({k: r.sky for k, r in found.items()})
            return Prepared(setup=setup, reference=Reference(best, found[best].levels if best is not None else None), problems=problems)

        self._start(work)

    def _start(self, work: Callable[[Any, Callable[[], bool]], Prepared | None]) -> None:
        self._busy = True
        lock, limit = self._library_lock, self.ctx.settings.cache_limit_gb

        def task(wanted: Callable[[], bool]) -> Prepared | None:
            from ..imaging.blink import PictureLibrary

            with lock:  # what was cancelled may still be reading its file
                if not wanted():
                    return None
                if self._library is None:
                    self._library = PictureLibrary(paths.cache_dir(), limit)
                return work(self._library, wanted)

        self._work.run(task, self._arrived, self._work_failed)

    def _work_failed(self, exc: Exception) -> None:
        self._busy = False
        self.pause()
        self.canvas.set_loading("")
        self.canvas.show_problem("The pictures could not be prepared", f"{exc}. The details are in the log. Press F5 to try again.")

    def _arrived(self, got: Prepared | None) -> None:
        self._busy = False
        if got is None:
            self._kick()
            return
        if got.setup is not None and got.reference is not None:
            self.references[got.setup] = got.reference
        if got.problems:
            self.problems.update(got.problems)
            self.listing.model.touch()
            self.listing.show_notes()
        i, now = got.exposure_id, self.current
        if i is not None and i not in self.problems:
            self.prepared.add(i)
        if i is not None and got.picture is not None:
            self.shelf.put(i, got.picture, got.picture.data.nbytes)
            self.shelf.trim(self._budget(), self._order())
        if now is not None and (now.id == i or now.id in (got.problems or {})) and self.shown_id != now.id:
            self._draw()
        if got.reference is not None or got.problems:
            if self.shown_id is None:
                self._draw()  # says what is being waited for now
            self._describe()
        self._show_progress()
        if self.waiting:
            self._tick()
        self._kick()

    # ---- brightness ----------------------------------------------------------------------------
    def _is_reference(self, e: Exposure) -> bool:
        r = self.references.get(br.setup(e)) if self.options.same else None
        return r is not None and r.exposure_id == e.id

    def _describe_reference(self) -> None:
        e = self.current
        r = self.references.get(br.setup(e)) if e else None
        text = "The reference is being chosen."
        if r is not None and r.exposure_id is None:
            text = "No exposure of this kind can be read, so there is no reference."
        elif r is not None:
            at = self._extra.number.get(r.exposure_id or 0)
            ref = next((x for x in self.everything if x.id == r.exposure_id), None)
            if ref is not None:
                where = f"exposure {at:,}, " if at else ""
                text = f"Reference: {where}{clock(ref, self.listing.model.dated)}" + (" UTC" if ref.date_obs else "") + f". {ref.name}"
        can = e is not None and e.id not in self.problems and not self._is_reference(e)
        self.options.set_reference(text, can, br.what_differs(self.run.exposures))

    def _use_as_reference(self) -> None:
        e = self.current
        if e is not None and e.id is not None:
            self.references[br.setup(e)] = Reference(e.id)
            self._restretch()

    def _restretch(self) -> None:
        """Other levels for the same pictures. They come from the disk cache, so no exposure is read again."""
        self._stop_work()
        self.shelf.clear()
        self.shown_id = None  # drawn again as soon as it is there; until then nothing with the old brightness
        self._draw()
        self._describe()
        self._notes()
        self._kick()

    # ---- full detail ---------------------------------------------------------------------------
    def _zoomed(self, _zoom: float) -> None:
        self._smooth()
        if not self.playing and self.shown_id is not None:
            self._sharp_soon.start()

    def _smooth(self) -> None:
        """A picture shown smaller than it is loses whole stars unless neighbouring pixels are mixed."""
        p = self.shelf.get(self.shown_id)
        if p is not None:
            self.scene.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scene.zoom() * p.scale < 1)

    def _sharpen(self) -> None:
        """Paused and zoomed in: read the stored pixels of this one exposure, as Image viewer does."""
        e = self.current
        p = self.shelf.get(e.id) if e else None
        if e is None or p is None or self.playing or not self._active or self.shown_id != e.id:
            return
        if self.scene.has_stored_pixels or p.scale <= 1 or self.scene.zoom() * p.scale <= 1:
            return
        r = self.references.get(br.setup(e)) if self.options.same else None
        levels, store, i = r.levels if r else None, self.ctx.store, e.id

        def load(wanted: Callable[[], bool]) -> tuple[Any, Any, Any] | None:
            from ..imaging.blink import MAX_SIDE
            from ..imaging.display import stretch_to_u8
            from ..ingest.reader import read_raw

            full = store.exposure(i or 0) or e
            raw = read_raw(full)
            return (raw, full.bayer_pattern, stretch_to_u8(raw, full.bayer_pattern, MAX_SIDE, levels=levels)) if wanted() else None

        def done(got: tuple[Any, Any, Any] | None) -> None:
            if got is not None and self.shown_id == i:
                self.scene.set_image(*got, keep_view=True)

        self._sharp.run(load, done, lambda _exc: None)  # the reduced picture stays, and the log has the reason

    # ---- lining up stars -------------------------------------------------------------------------
    def _panel_changed(self, key: str | None) -> None:
        if key == "options":
            self._look_for_alignment()
        elif key == "list" and self.current is not None:
            QTimer.singleShot(0, self, lambda: self.listing.follow(self.current.id if self.current else None, select=not self.playing))

    def _forget_alignment(self) -> None:
        self._align.cancel()
        self.aligned = None
        self.options.set_alignment(None)
        if self.options.line_up.isChecked():
            self.options.line_up.setChecked(False)

    def _look_for_alignment(self) -> None:
        if self.aligned is not None or not self._active or not self._loaded:
            return
        exposures, limit = self.everything, self.ctx.settings.cache_limit_gb

        def load(_wanted: Any) -> dict[int, np.ndarray]:
            from ..imaging.products import saved_alignment

            return saved_alignment(paths.cache_dir(), limit, exposures, {e.id for e in exposures if e.id is not None})

        def done(found: dict[int, np.ndarray]) -> None:
            self.aligned = found
            self.options.set_alignment(sum(e.id in found for e in self.run.exposures), len(self.run.exposures))

        self._align.run(load, done, lambda _exc: self.options.set_alignment(0))

    def _place(self, exposure_id: int) -> None:
        on = self.options.line_up.isChecked() and self.aligned is not None
        T = self.aligned.get(exposure_id) if on and self.aligned is not None else None
        self.scene.place(None if T is None else QTransform(T[0, 0], T[1, 0], T[0, 1], T[1, 1], T[0, 2], T[1, 2]))
        self.canvas.not_lined.setVisible(on and T is None)

    def _line_up_changed(self) -> None:
        self._sharp.cancel()
        self._draw()
        self.canvas.arrange()

    # ---- leaving out ---------------------------------------------------------------------------
    def toggle_excluded(self) -> None:
        e = self.current
        if e is not None and e.id is not None:
            self.pause()  # the question for the reason is about the picture in sight
            self._change_ids([e.id], not e.excluded, None)

    def _change_ids(self, ids: list[int], excluded: bool, reason: str | None) -> None:
        known = {e.id: e for e in self.everything}
        exposures = [known[i] for i in ids if i in known]
        if not exposures:
            return
        self.changes.record(exposures)
        if not self._save([(br.State(excluded, reason if excluded else None), [e.id for e in exposures if e.id is not None])]):
            self.changes.undo()
            return
        if excluded:
            n = self._extra.number.get(exposures[0].id or 0)
            which = f"Exposure {n:,} is" if len(exposures) == 1 and n else f"{fmt.count(len(exposures), 'exposure')} {'is' if len(exposures) == 1 else 'are'}"
            self.canvas.ask_reason([e.id for e in exposures if e.id is not None], f"{which} excluded. Reason, if you like:", reason)
            self._reason_gone.start() if self.playing else self._reason_gone.stop()
        else:
            self.canvas.hide_reasons()
        self._describe()

    def undo(self) -> None:
        states = self.changes.undo()
        if states:
            self.canvas.hide_reasons()
            self._save(br.by_state(states))
            self._describe()

    def _save(self, changes: list[tuple[br.State, list[int]]]) -> bool:
        """At once, and through the store, so that every page and every analysis sees the same."""
        known = {e.id: e for e in self.everything}
        try:
            for state, ids in changes:
                self.ctx.store.set_excluded(ids, state.excluded, state.reason)
                for i in ids:
                    known[i].excluded, known[i].exclude_reason = state.excluded, state.reason
        except (JbvbsError, sqlite3.Error) as exc:
            self._note_key = "failed"
            self.banner.show_message("error", f"The change could not be saved: {exc}")
            return False
        self.listing.model.touch()
        self.listing.show_notes()
        self._own_change = True  # nothing about the files changed: keep pictures and playback as they are
        try:
            self.ctx.data_changed.emit()
        finally:
            self._own_change = False
        self._notes()
        return True

    def _open_viewer(self) -> None:
        if self.current is not None:
            self.ctx.navigate("viewer", exposure_id=self.current.id)

    # ---- on and off the screen -------------------------------------------------------------------
    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._active = True
        if self.run.exposures and self.ctx.dataset_id is not None:
            if self.shown_id is None:
                self._go(self.index, by_hand=False)
            self._kick()
        if self.panel.open_key == "options":
            self._look_for_alignment()
        self.scene.setFocus(Qt.FocusReason.OtherFocusReason)

    def hideEvent(self, event: Any) -> None:
        """Nothing goes on unseen. Leaving the page also gives the memory back and ends the visit."""
        self.pause()
        self._active = False
        self._stop_work()
        self._align.cancel()
        if not event.spontaneous():
            self.shelf.clear()
            self.shown_id = None
            self.scene.blank()
            self.changes.clear()
            self.canvas.hide_reasons()
        super().hideEvent(event)


def _why(exc: Exception) -> str:
    return "There was not enough memory to open it." if isinstance(exc, MemoryError) else str(exc).strip() or type(exc).__name__
