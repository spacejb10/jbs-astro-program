"""Image viewer page: one exposure at a time, true stored values under the pointer, possible findings marked on it."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QWidget

from ..core.models import Candidate, Exposure
from . import format as fmt
from . import kit, names, theme
from .background import Latest
from .context import AppContext
from .fit_row import FitRow
from .page import Page
from .registry import PageEntry
from .viewer_canvas import HINT, Canvas, FullView, absent_text
from .viewer_panels import AdjustPanel, ExposurePicker, InfoPanel, MarksPanel
from .viewer_scene import Mark, extent, pixel_at
from .widgets import plain_tip, tool

MAX_SIDE = 2048  # overview size; stored pixels are drawn one for one when zoomed in
DIM_AFTER_MS = 120  # quick answers should not flicker
CLOSE_UP = 160  # raw pixels shown around a finding that is opened from another page
COLOURS = {"R": "red pixel", "G": "green pixel", "B": "blue pixel"}
STEP_KEYS = (("PgUp", -1), ("PgDown", 1), ("Ctrl+Left", -1), ("Ctrl+Right", 1))


@dataclass(slots=True)
class Loaded:
    exposure: Exposure
    raw: np.ndarray
    display: Any  # DisplayImage
    sky: Callable[[float, float], tuple[float, float]] | None  # raw pixel -> RA, Dec in degrees


def sky_function(e: Exposure) -> Callable[[float, float], tuple[float, float]] | None:
    """RA/Dec from the same plate solution the analysis uses, or None if there is none that can be used."""
    from ..ingest.platesolve import plate_solution

    found = plate_solution(e)
    if found is None:
        return None
    wcs = found[0]

    def at(x: float, y: float) -> tuple[float, float]:
        ra, dec = wcs.all_pix2world(x, y, 0)  # origin 0: the application's 0-based pixel centres
        return float(ra), float(dec)

    return at


class ViewerPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.exposures: list[Exposure] = []
        self.current: Exposure | None = None
        self.loaded: Loaded | None = None
        self._read_lock = threading.Lock()  # one image in memory at a time, however fast the user clicks
        self._image_task = Latest(self)
        self._marks_task = Latest(self)
        self._marks: dict[int, list[Mark]] = {}
        self._found: dict[int, Candidate] = {}
        self._goto: tuple[int, float | None, float | None, int | None] | None = None
        # What the user is following: a finding, a position, or both. It outlives the step to another exposure.
        self.finding_id: int | None = None
        self._origin: tuple[int, float, float] | None = None  # exposure and position where it was last seen
        self._centre_soon = False  # the position has to come into view once picture and marks are there
        self._aim: tuple[float, float] | None = None  # the position the view was last lined up with
        self.full: FullView | None = None

        self._dim_soon = QTimer(self, singleShot=True, interval=DIM_AFTER_MS)
        self._dim_soon.timeout.connect(self._dim)
        self.canvas = Canvas(ctx.has_page("candidates"))
        self.scene, self.readout, self.card = self.canvas.scene, self.canvas.readout, self.canvas.card
        self.adjust, self.marks, self.info = AdjustPanel(), MarksPanel(), InfoPanel()
        self.panel = kit.SidePanel(memory="viewer")
        self.panel.add("adjust", "Brightness on screen", self.adjust)
        self.panel.add("marks", "Marks", self.marks)
        self.panel.add("info", "This exposure", self.info)
        self.host = kit.PanelHost(self.canvas, self.panel)
        self.body.addWidget(self.host, 1)
        self._build_tools()
        self._connect()
        self._add_keys(self)
        self.panel.restore()

    # ---- construction --------------------------------------------------------------------------
    def _build_tools(self) -> None:
        self.picker = ExposurePicker()
        self.picker.activated.connect(lambda i: self.show_exposure(self.exposures[i]))
        self.stepper = self._stepper(self.picker)
        self.zoom_out = tool("zoom-out", "Zoom out (−)", lambda: self.scene.zoom_by(0.8))
        self.zoom_in = tool("zoom-in", "Zoom in (+)", lambda: self.scene.zoom_by(1.25))
        self.zoom_button = self._zoom_menu()
        self.marks_button = kit.button("Marks", None, "quiet", "marks", "Which findings are marked on the picture")
        self.adjust_button = kit.button("Adjust", None, "quiet", "adjust", "Brightness and colour on the screen")
        self.info_button = kit.button("Info", None, "quiet", "info", "What the file says about this exposure")
        self._texts = {b: b.text() for b in (self.marks_button, self.adjust_button, self.info_button)}
        for key, b in (("marks", self.marks_button), ("adjust", self.adjust_button), ("info", self.info_button)):
            self.panel.attach(key, b)
            b.setAccessibleName(self._texts[b])
        self.full_button = tool("fullscreen", "Full view (F11)", self.toggle_full)
        self.bar = FitRow(
            self.stepper, None, self.zoom_out, self.zoom_button, self.zoom_in, self.marks_button, self.adjust_button,
            self.info_button, self.full_button,
            steps=[lambda n=n: self._shrink(n) for n in range(5)],
        )  # fmt: skip
        self.tool_row.addWidget(self.bar, 1)

    def _stepper(self, middle: QWidget | None = None) -> kit.Stepper:
        s = kit.Stepper("exposure")
        s.previous.setToolTip("Previous exposure (Page Up)")
        s.next.setToolTip("Next exposure (Page Down)")
        s.stepped.connect(self.step)
        if middle is not None:  # the picker says the position, so the plain text is not needed
            s.text.hide()
            s.layout().insertWidget(1, middle)  # type: ignore[union-attr]
        return s

    def _zoom_menu(self) -> Any:
        b = kit.menu_button("100 %", [
            ("Fit to the window\t0", self.scene.fit),
            ("1:1, one stored pixel per screen pixel\t1", lambda: self.scene.set_zoom(1)),
            ("2:1\t2", lambda: self.scene.set_zoom(2)),
            ("4:1\t4", lambda: self.scene.set_zoom(4)),
            None,
            ("Zoom in\t+", lambda: self.scene.zoom_by(1.25)),
            ("Zoom out\t−", lambda: self.scene.zoom_by(0.8)),
        ], kind="quiet", tip="Enlargement: screen pixels per stored pixel. The mouse wheel zooms, a double click fits.")  # fmt: skip
        b.setFont(theme.ui_font(13, tabular=True))
        b.setFixedWidth(88)
        b.setAccessibleName("Enlargement")
        return b

    def _shrink(self, step: int) -> None:
        for b, text in self._texts.items():
            b.setText("" if step >= 1 else text)
        for b in (self.zoom_in, self.zoom_out):
            b.setVisible(step < 2)
        self.picker.set_short(max(0, step - 2))

    def _connect(self) -> None:
        self.scene.hovered.connect(self._show_readout)
        self.scene.picked.connect(self._pick)
        self.scene.detail_changed.connect(self._describe_view)
        self.scene.zoomed.connect(self._show_zoom)
        self.card.closed.connect(self.forget_finding)
        self.card.open_candidate.connect(self._open_candidate)
        self.card.go_back.connect(self._go_back)
        self.adjust.changed.connect(self._restretch)
        self.adjust.color.setChecked(self.ctx.settings.color_close_ups)
        self.adjust.color.toggled.connect(self.ctx.set_color)
        self.ctx.color_changed.connect(self._color_changed)
        self.scene.set_color(self.adjust.color.isChecked())
        self.marks.toggled.connect(self.scene.show_category)
        self.marks.shown.connect(self.scene.show_marks)
        self.marks.dismissed_changed.connect(self._draw_marks)
        self.marks.chosen.connect(self._choose_finding)

    def _add_keys(self, host: QWidget) -> None:
        """The same keys in the window and in the full view, wherever the keyboard focus is."""
        steps = [(k, lambda s=by: self.step(s)) for k, by in STEP_KEYS]
        zooms = [("0", self.scene.fit), *((str(z), lambda z=z: self.scene.set_zoom(z)) for z in (1, 2, 4))]
        others = [("+", lambda: self.scene.zoom_by(1.25)), ("=", lambda: self.scene.zoom_by(1.25)),
                  ("-", lambda: self.scene.zoom_by(0.8)), ("M", self.marks.show_all.toggle),
                  ("F11", self.toggle_full), ("Esc", self._escape)]  # fmt: skip
        for keys, action in (*steps, *zooms, *others):
            QShortcut(QKeySequence(keys), host, action)

    # ---- empty states --------------------------------------------------------------------------
    def show_empty(self, title: str, body: str, *actions: tuple[str, Callable[[], Any]]) -> None:
        self.leave_full()
        self.bar.hide()
        super().show_empty(title, body, *actions)

    def show_content(self) -> None:
        self.bar.show()
        super().show_content()

    # ---- exposures -----------------------------------------------------------------------------
    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self._release()
        self.current = None
        self.exposures, self._marks, self._found = [], {}, {}
        self.finding_id = self._origin = self._aim = None
        self._centre_soon = False
        self.scene.fitted = True
        self._show_selection()
        self.refresh()

    def refresh(self) -> None:
        ds, store = self.ctx.dataset_id, self.ctx.store
        if ds is None:
            self.show_no_data()
            return

        def load(_wanted: Any) -> list[Exposure]:
            items = store.exposures(ds)
            for e in items:
                e.header = {}
            return items

        self.latest.run(
            load, self._listed, lambda exc: self._problem("The exposures could not be listed", exc)
        )
        self._load_marks(ds)

    def _listed(self, exposures: list[Exposure]) -> None:
        self.exposures = exposures
        if not exposures:
            self._release()
            self.show_no_data()
            return
        self.show_content()
        self.picker.set_exposures(exposures)
        self.bar.refit(again=True)
        by_id = {e.id: e for e in exposures}
        if self._goto is not None:
            self._follow_goto()
        elif self.current is not None and self.current.id in by_id:
            self.current = by_id[self.current.id]  # flags may have changed; the pixels have not
            self._describe()
        else:
            self.show_exposure(next((e for e in exposures if e.is_light and not e.excluded), exposures[0]))

    def activate(
        self,
        exposure_id: int | None = None,
        x: float | None = None,
        y: float | None = None,
        candidate_id: int | None = None,
        **_: Any,
    ) -> None:
        """Open an exposure, centred on a raw pixel when one is given, or on the finding."""
        if exposure_id is None:
            return
        self._goto = (exposure_id, x, y, candidate_id)
        if self.exposures:
            self._follow_goto()

    def _follow_goto(self) -> None:
        assert self._goto is not None
        exposure_id, x, y, candidate_id = self._goto
        self._goto = None
        e = next((e for e in self.exposures if e.id == exposure_id), None)
        if e is None:
            self._problem("That exposure is not in this dataset", None)
            return
        self.finding_id, self._aim = candidate_id, None
        self._origin = (exposure_id, x, y) if x is not None and y is not None else None
        self._centre_soon = self._origin is not None or candidate_id is not None
        if not self._centre_soon:
            self.scene.fitted = True
        if self.loaded is not None and self.loaded.exposure.id == exposure_id:
            self.scene.fit() if self.scene.fitted else None
            self._draw_marks()
        else:
            self.show_exposure(e)

    def _index(self) -> int | None:
        if self.current is None:
            return None
        return next((n for n, e in enumerate(self.exposures) if e.id == self.current.id), None)

    def step(self, by: int) -> None:
        i = self._index()
        if i is not None and 0 <= i + by < len(self.exposures):
            self.show_exposure(self.exposures[i + by])

    def _release(self) -> None:
        self._image_task.cancel()
        self._dim_soon.stop()
        self.canvas.set_loading("")
        self.loaded = None
        self.scene.clear_image()

    def show_exposure(self, e: Exposure) -> None:
        keep_view = self.scene.raw_shape == (e.height, e.width)
        if keep_view:  # the previous picture stays, dimmed, until the new one is there; its large arrays are freed now
            self._image_task.cancel()
            self.loaded = None
            self.scene.hold_image()
            self._dim_soon.start()
        else:
            self._release()
        self.current = e
        self.canvas.clear_problem()
        self._describe()
        self._draw_marks()  # at once: marks of the old exposure must not stand on the new one
        self.readout.reading(e.name)
        if not keep_view:
            self._dim()
        store, lock = self.ctx.store, self._read_lock
        kind, black, white, soft = self.adjust.settings()

        def load(wanted: Callable[[], bool]) -> Loaded | None:
            from ..imaging.display import stretch_to_u8
            from ..ingest.reader import read_raw

            with lock:
                if not wanted():
                    return None
                full = (store.exposure(e.id) if e.id is not None else None) or e
                raw = read_raw(full)
                display = stretch_to_u8(raw, full.bayer_pattern, MAX_SIDE, kind, black, white, soft)
                return Loaded(full, raw, display, sky_function(full))

        self._image_task.run(
            load,
            lambda r: self._image_ready(r, keep_view),
            lambda exc: self._problem(f"{e.name} could not be shown", exc),
        )

    def _dim(self) -> None:
        i = self._index()
        self.canvas.set_loading("Loading" if i is None else f"Loading {i + 1:,} of {len(self.exposures):,}")

    def _image_ready(self, loaded: Loaded | None, keep_view: bool) -> None:
        if loaded is None:
            return
        self._dim_soon.stop()
        self.loaded = loaded
        self.canvas.clear_problem()
        self.canvas.set_loading("")
        self.scene.set_image(loaded.raw, loaded.exposure.bayer_pattern, loaded.display, keep_view)
        self.adjust.set_range(loaded.display.linear)
        self.adjust.show_levels(loaded.display)
        self.readout.reset_widths(loaded.display.raw_shape, loaded.sky is not None)
        self._draw_marks()
        self._describe_view()
        self._show_readout(None)

    def _problem(self, title: str, exc: Exception | None) -> None:
        text = f"{exc} " if exc else ""
        text += "Choose another exposure at the top. If the file has moved, import it again from its new folder."
        self._release()
        self.adjust.show_levels(None)
        self.canvas.show_problem(title, text)

    def _describe(self) -> None:
        e, i = self.current, self._index()
        if e is None:
            return
        self.picker.setCurrentIndex(i or 0)
        self.picker.setToolTip(plain_tip(f"{e.name}\nStarted {fmt.date_time(e.date_obs)} UTC" if e.date_obs else e.name))
        self.stepper.set_position(i, len(self.exposures))
        if self.full is not None:
            self._full_stepper.set_position(i, len(self.exposures))
        self.info.set_exposure(e)
        self.canvas.set_excluded((e.exclude_reason or "No reason recorded") if e.excluded else None)

    def _color_changed(self, on: bool) -> None:
        self.adjust.color.setChecked(on)
        self.scene.set_color(on)
        self._describe_view()

    def _describe_view(self, _on: bool = False) -> None:
        """Say whether the screen shows the stored pixels or something made from them."""
        shown = self.loaded
        mosaic = shown is not None and shown.raw.ndim == 2 and bool(shown.exposure.bayer_pattern)
        self.adjust.color.setVisible(mosaic or shown is None)
        if shown is None:
            return
        k = int(shown.display.scale)
        if not self.scene.detail.isVisible() and k > 1:
            text = "Reduced for display"
            tip = f"Each point is the mean of {k} x {k} stored pixels. Zoom in to see them one by one."
        elif mosaic and self.adjust.color.isChecked():
            text = "Colour filled in from neighbouring pixels"
            tip = "Each sensor pixel measured one colour. The other two are estimates for the screen only."
        else:
            text, tip = "Stored pixels", "Each square is one pixel of the file."
        self.readout.note.setText(text)
        self.readout.note.setToolTip(plain_tip(tip))

    def _show_zoom(self, zoom: float) -> None:
        if self.loaded is None:  # there is no picture yet whose pixels could be counted
            self.zoom_button.setText("–")
            return
        percent = zoom * 100
        text = f"{percent:.1f} %" if percent < 9.95 else f"{percent:,.0f} %"
        for b in (self.zoom_button, self._full_zoom if self.full is not None else None):
            if b is not None:
                b.setText(text)

    # ---- readout -------------------------------------------------------------------------------
    def _show_readout(self, point: tuple[float, float] | None) -> None:
        shown = self.loaded
        if shown is None:
            return
        pixel = pixel_at(*point, shown.display.raw_shape) if point else None
        if pixel is None:
            self.readout.message(HINT)
            return
        assert point is not None
        x, y = pixel
        if shown.raw.ndim == 3:
            value = "RGB " + " ".join(_adu(v) for v in shown.raw[:, y, x])
        else:
            value = _adu(shown.raw[y, x])
        value += " ADU"
        pattern = shown.exposure.bayer_pattern
        if pattern and shown.raw.ndim == 2:
            colour = pattern[(y % 2) * 2 + x % 2]
            value += f", {COLOURS.get(colour, colour)}"
        sky = ""
        if shown.sky:
            ra, dec = shown.sky(*point)
            if np.isfinite(ra) and np.isfinite(dec):
                sky = f"RA {fmt.ra(ra)}  Dec {fmt.dec(dec)}"
        self.readout.show_values(f"x {x}  y {y}", value, sky)

    # ---- stretch -------------------------------------------------------------------------------
    def _restretch(self) -> None:
        if self.loaded is None:
            self.adjust.show_levels(None)
            return
        self.loaded.display = self.loaded.display.restretch(*self.adjust.settings())
        self.scene.set_display(self.loaded.display)
        self.adjust.show_levels(self.loaded.display)

    # ---- marks and the selected finding --------------------------------------------------------
    def _load_marks(self, ds: int) -> None:
        store = self.ctx.store

        def load(_wanted: Any) -> tuple[dict[int, list[Mark]], dict[int, Candidate]]:
            out: dict[int, list[Mark]] = {}
            found = {c.id: c for c in store.candidates(ds) if c.id is not None}
            for i, c in found.items():
                title = names.display_title(c)
                for s in c.sightings:
                    out.setdefault(s.exposure_id, []).append(
                        Mark(i, c.category, c.uid or "", title, c.quality, c.status, s.x, s.y, s.shape)
                    )
            return out, found

        def done(result: tuple[dict[int, list[Mark]], dict[int, Candidate]]) -> None:
            self._marks, self._found = result
            self._draw_marks()

        self._marks_task.run(load, done)

    def _here(self) -> list[Mark]:
        """All marks of the current exposure."""
        return self._marks.get(self.current.id or -1, []) if self.current else []

    def _draw_marks(self) -> None:
        """The panel at once, the picture only when it shows this exposure and no longer the previous one."""
        everything = self._here()
        self.marks.set_marks(everything)
        self.scene.set_marks(self.marks.wanted(everything) if self.loaded else [], self.marks.hidden)
        self._show_selection()

    def _pick(self, m: Mark) -> None:
        self.finding_id = m.candidate_id
        self._origin = (self.current.id or -1, m.x, m.y) if self.current and m.x is not None and m.y is not None else None
        self._centre_soon = False
        self._aim = self._origin[1:] if self._origin else None
        self._show_selection(m)

    def _choose_finding(self, candidate_id: int) -> None:
        self.finding_id, self._origin, self._aim = candidate_id, None, None
        self._show_selection()

    def forget_finding(self) -> None:
        self.finding_id = self._origin = self._aim = None
        self._centre_soon = False
        self._show_selection()

    def _show_selection(self, m: Mark | None = None) -> None:
        """Frame the followed finding, or show where it was; and say so on the card."""
        mine = [k for k in self._here() if k.candidate_id == self.finding_id]
        origin, here = self._origin, self.current.id if self.current else None
        if m is None and mine:
            placed = [k for k in mine if k.x is not None and k.y is not None]
            m = min(placed, key=lambda k: abs(k.x - origin[1]) + abs(k.y - origin[2])) if placed and origin else mine[0]  # type: ignore[operator]
        self.scene.select(m if self.loaded else None)
        if m is not None and m.x is not None and m.y is not None:
            self._bring_into_view(m.x, m.y, extent(m))
            self._origin = origin = (here or -1, m.x, m.y)
        elif origin is not None and origin[0] == here:
            self._bring_into_view(origin[1], origin[2], 0)
        elsewhere = origin is not None and origin[0] != here
        crossed = origin is not None and self.loaded is not None and (elsewhere or m is None)
        self.scene.set_cross(origin[1:] if origin and crossed else None, dim=elsewhere)
        self._fill_card(m, mine, elsewhere)
        self.canvas.arrange()

    def _bring_into_view(self, x: float, y: float, size: float) -> None:
        if self.loaded is None:
            return
        if self._centre_soon:
            self._centre_soon = False
            self.scene.look_at(x, y, max(CLOSE_UP, size * 1.25))
        elif self._aim is not None and self._aim != (x, y) and not self.scene.fitted:
            # The telescope drifts: keep the finding at the same place on the screen from one exposure to the next.
            self.scene.move_by(x - self._aim[0], y - self._aim[1])
        self._aim = (x, y)

    def _fill_card(self, m: Mark | None, mine: list[Mark], elsewhere: bool) -> None:
        c = self._found.get(self.finding_id) if self.finding_id is not None else None
        if c is None and self._origin is None:
            self.card.hide()
            return
        back = ""
        number = self._nearest_exposure(c)
        if number is not None and (elsewhere or (c is not None and not mine)):
            back = f"Go to exposure {number + 1:,}"
        cross = "The cross marks the same place on the sensor." if elsewhere else ""
        if c is None:
            assert self._origin is not None
            where = f"x {self._origin[1]:.1f}, y {self._origin[2]:.1f}"
            self.card.show_position(f"{where}, opened in another exposure. {cross}" if elsewhere else where, back)
        elif mine:
            where = f"x {m.x:.1f}, y {m.y:.1f}" if m and m.x is not None and m.y is not None else "Concerns the whole exposure."
            if len(mine) > 1:
                where += f". One of {len(mine):,} places in this exposure."
            self.card.show_finding(c, where, "")
        else:
            self.card.show_finding(c, f"{absent_text(c.category)} {cross}".strip(), back)

    def _nearest_exposure(self, c: Candidate | None) -> int | None:
        """Index of the closest exposure in which the followed thing was seen."""
        seen = {s.exposure_id for s in c.sightings} if c else {self._origin[0]} if self._origin else set()
        i = self._index() or 0
        places = [n for n, e in enumerate(self.exposures) if e.id in seen]
        return min(places, key=lambda n: abs(n - i)) if places else None

    def _go_back(self) -> None:
        n = self._nearest_exposure(self._found.get(self.finding_id) if self.finding_id is not None else None)
        if n is not None:
            self.show_exposure(self.exposures[n])

    def _open_candidate(self) -> None:
        if self.finding_id is not None:
            self.leave_full()
            self.ctx.navigate("candidates", candidate_id=self.finding_id)

    # ---- full view -----------------------------------------------------------------------------
    def toggle_full(self) -> None:
        if self.full is not None:
            self.leave_full()
        elif not self.is_empty:
            self._full_stepper, self._full_zoom = self._stepper(), self._zoom_menu()
            self.full = FullView(self, self.host, self._full_stepper, self._full_zoom)
            self.full.left.connect(self.leave_full)
            self._add_keys(self.full)
            self._describe()
            self._show_zoom(self.scene.zoom())
            self.full.showFullScreen()
            self.scene.setFocus()

    def leave_full(self) -> None:
        if self.full is None:
            return
        full, self.full = self.full, None
        self.body.addWidget(self.host, 1)
        full.hide()
        full.deleteLater()
        self.scene.setFocus()

    def _escape(self) -> None:
        if self.full is not None:
            self.leave_full()
        else:
            self.forget_finding()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.scene.setFocus(Qt.FocusReason.OtherFocusReason)  # so that the arrow keys move the picture at once

    def hideEvent(self, event: Any) -> None:
        if not event.spontaneous():
            self.leave_full()
        super().hideEvent(event)


def _adu(value: Any) -> str:
    v = value.item() if hasattr(value, "item") else value
    if v != v:
        return "no value"
    return str(v) if isinstance(v, int) else f"{v:.6g}"
