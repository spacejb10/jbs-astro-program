"""Light curves page: one large graph, the list of stars at its left and the details at its right, both only when wanted."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QSplitter, QWidget

from ..core.models import Candidate, Exposure, LightCurve, Measurement, Run
from ..reporting import curves as cv
from . import curve_list as cl
from . import exports, kit, theme
from . import format as fmt
from .background import Latest, run
from .choices import Choice, ChoiceMenu, Segments
from .context import AppContext
from .curve_extras import GraphMenu
from .curve_list import Entry, StarList
from .curve_panel import CurvePanel, Pairs, position_in
from .curve_plot import MAX_CURVES, MAX_OVERLAID, PHASE, TIME, TRANSIT, CurvePlot, Options
from .page import Page
from .registry import PageEntry
from .widgets import ElidedLabel, NoteList, button, column, inform, label, row, tool

BINS = ((0, "None"), (5, "Over 5 min"), (10, "Over 10 min"), (30, "Over 30 min"), (60, "Over 1 h"))
NARROW = 1100  # page width under which the list gives way to the details
LIST_WIDTH = 256


@dataclass(slots=True)
class Loaded:
    sets: list[tuple[str, Path]] = field(default_factory=list)
    stored: list[Entry] = field(default_factory=list)  # every stored curve, newest first
    exposures: dict[int, Exposure] = field(default_factory=dict)
    candidates: list[Candidate] = field(default_factory=list)
    runs: list[Run] = field(default_factory=list)


@dataclass(slots=True)
class Kept:
    """What was open. The page is thrown away when the theme changes, and has to come back the same."""

    dataset_id: int | None
    source: cl.Source | None
    keys: list[tuple[Any, ...]]
    view: str


_kept: WeakKeyDictionary[AppContext, Kept] = WeakKeyDictionary()


class LightCurvesPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.data = Loaded()
        self.phot: Any = None  # PhotometrySet of the chosen group
        self.source: cl.Source | None = None
        self.shown: list[Entry] = []  # the stars in the graph, in the order they were chosen
        self._cache: dict[tuple[Any, ...], LightCurve] = {}
        self._joined: dict[tuple[Any, ...], Any] = {}  # nights.Joined, or the reason why there is nothing to join
        self._loading = False
        self._drawn: list[tuple[Any, ...]] = []
        self._pending: dict[str, Any] | None = None
        self._want: list[tuple[Any, ...]] = []  # keys to select once the list is filled
        self._want_view: str | None = None
        self._point: tuple[int, int] | None = None
        self._narrow = False
        self._set_task, self._curve_task, self._night_task = Latest(self), Latest(self), Latest(self)
        self._build_choices()
        self.stars = StarList()
        self.stars.selection_changed.connect(self._selection_changed)
        self.stars.source_chosen.connect(self._choose_source)
        self.details = CurvePanel(ctx, self._open_point, self._open_candidate)
        self.panel = kit.SidePanel("lightcurves")
        self.panel.add("details", "Details", self.details)
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.addWidget(self.stars)
        self.split.addWidget(self._build_graph())
        self.split.setStretchFactor(1, 1)
        self.split.setCollapsible(0, False)
        self.split.setCollapsible(1, False)
        self.split.setSizes([int(kit.recall("curves.list_width", LIST_WIDTH)), 800])
        self.split.splitterMoved.connect(self._list_resized)
        self._build_tools()
        self.body.addWidget(kit.PanelHost(self.split, self.panel, 620), 1)
        self.panel.changed.connect(self._arrange)
        self.panel.restore()
        self._arrange()

    # ---- construction --------------------------------------------------------------------------
    def _build_choices(self) -> None:
        self.view = Choice("View", ((TIME, "Time"), (PHASE, "Folded"), (TRANSIT, "Transit")))
        self.unit = Choice("Brightness as", ((cv.FLUX, "Flux"), (cv.MAG, "Magnitude")), "curves.unit")
        self.system = Choice(
            "Time axis", ((cv.UTC_CLOCK, "UTC clock time"), (cv.JD, "Julian date, JD (UTC)"), (cv.BJD, "Barycentric, BJD (TDB)")),
            "curves.system",
        )  # fmt: skip
        self.means = Choice("Mean values", BINS, "curves.means")
        self.errors = Choice("Error bars", ((True, "Shown"), (False, "Hidden")), "curves.errors")
        self.join = Choice("Lines between neighbouring exposures", ((False, "Hidden"), (True, "Shown")), "curves.join", default=True)
        self.apart = Choice("Nights", ((True, "A graph each"), (False, "On one time axis")), "curves.apart")
        for c in (self.view, self.unit, self.system, self.means, self.errors, self.join, self.apart):
            c.changed.connect(self._redraw)

    def _build_tools(self) -> None:
        self.list_button = tool("columns", "Show or hide the list of stars", self._toggle_list)
        self.list_button.setCheckable(True)
        self.unit_buttons = Segments(self.unit)
        self.display = kit.menu_button("Display", kind="quiet", icon="adjust", tip="Time axis, mean values, error bars, lines, separate nights")
        menu = self.display.menu()
        self.menus = {c: ChoiceMenu(c, menu) for c in (self.unit, self.system, self.means)}
        for m in self.menus.values():
            menu.addMenu(m)
        menu.addSeparator()
        for c, text, tip in (
            (self.errors, "Error bars", "One sigma"),
            (self.join, "Join neighbouring exposures", "A thin line between exposures that directly follow each other. Gaps always stay open."),
            (self.apart, "Separate graph for each night", "All nights keep the same brightness scale. Untick to see them on one time axis."),
        ):  # fmt: skip
            a = menu.addAction(text)
            a.setCheckable(True)
            a.setChecked(c.key)
            a.setToolTip(tip)
            a.toggled.connect(c.pick)
            if c is self.join:
                self.join_action, self._join_words = a, (text, tip)
            elif c is self.apart:
                self.apart_action, self._apart_tip = a, tip
        menu.setToolTipsVisible(True)
        self.graphs = kit.menu_button("Graphs", kind="quiet", icon="graphs", tip="Show sky, airmass, star size and more with the light curve")
        self.graph_menu = GraphMenu(self.graphs)
        self.graph_menu.changed.connect(self._redraw)
        self.graphs.setMenu(self.graph_menu)
        self.graphs.setAccessibleName("Graphs")
        self.fit = tool("fit", "Show all points again (0)", self.plot.fit)
        self.fit.setEnabled(False)
        self.plot.zoom_changed.connect(self.fit.setEnabled)
        self.details_button = button("Details", None, "quiet", "panel", "Selected point, star, and how it was calculated")
        self.panel.attach("details", self.details_button)
        self.export = kit.menu_button("Export", kind="quiet", icon="export", tip="Save the stars in the graph as a file (Ctrl+E)")
        QShortcut(QKeySequence("Ctrl+E"), self, self.export.showMenu, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.view_buttons = Segments(self.view)
        self.view_menu = button("", None, "quiet", tip="View")  # the same choice, for a narrow window
        self.view_menu.setProperty("menu", "true")
        self.view_menu.setMenu(ChoiceMenu(self.view, self.view_menu))
        self.view.updated.connect(self._name_view)
        self._name_view()
        for w in (self.list_button, self.view_buttons, self.view_menu, self.unit_buttons, self.graphs, self.display, self.fit):
            self.tool_row.addWidget(w)
        self.tool_row.addStretch(1)
        self.tool_row.addWidget(self.details_button)
        self.tool_row.addWidget(self.export)

    def _name_view(self) -> None:
        self.view_menu.setText(self.view.text)
        self.view_menu.setAccessibleName(f"View: {self.view.text}")

    def _build_graph(self) -> QWidget:
        box = QWidget()
        box.setMinimumWidth(240)
        self.plot = CurvePlot()
        self.plot.picked.connect(self._picked)
        self.veil = kit.Veil(self.plot)
        self.heading = ElidedLabel(mode=Qt.TextElideMode.ElideRight)
        self.heading.setProperty("role", "strong")
        self.heading.setFixedHeight(self.plot.legend.ROW)
        self.nights = button("Join nights", self._nights_toggled, "quiet", "events",
                             "Add every other night of this star, from all your datasets, to the graph")  # fmt: skip
        self.nights.setCheckable(True)
        head = row(self.heading, self.nights, self.plot.legend, spacing=theme.S4)
        head.setStretch(0, 1)
        head.setStretch(2, 1)
        self.notice = NoteList()
        self.readout = label(role="faint", wrap=True)
        self.saved = exports.SavedNote()
        lay = column(head, self.notice, self.plot, self.readout, self.saved, spacing=6, margins=(theme.S3, theme.S3, theme.S3, theme.S2))
        lay.setAlignment(head, Qt.AlignmentFlag.AlignTop)
        lay.setStretch(2, 1)
        box.setLayout(lay)
        return box

    # ---- room ----------------------------------------------------------------------------------
    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._arrange()

    def _arrange(self, *_: Any) -> None:
        """The sides give way first, because the graph is what needs the room."""
        self._narrow = self.width() < NARROW
        wanted = bool(kit.recall("curves.list", True))
        on = wanted and not (self._narrow and self.panel.open_key)
        self.stars.setVisible(on)
        self.list_button.setChecked(on)

    def fit_tools(self) -> None:
        self.squeeze(self._only_symbols, self._fewer_buttons)

    def _only_symbols(self, on: bool) -> None:
        for b, text in ((self.graphs, "Graphs"), (self.display, "Display"), (self.details_button, "Details"), (self.export, "Export")):
            b.setText("" if on else text)
            b.setAccessibleName(text)

    def _fewer_buttons(self, on: bool) -> None:
        self.view_buttons.setVisible(not on)
        self.view_menu.setVisible(on)
        self.unit_buttons.setVisible(not on)
        self.menus[self.unit].menuAction().setVisible(on)

    def _toggle_list(self) -> None:
        on = self.stars.isHidden()
        kit.remember("curves.list", on)
        if on and self._narrow and self.panel.open_key:
            self.panel.close_panel()
        self._arrange()

    def _list_resized(self, position: int, _index: int) -> None:
        kit.remember("curves.list_width", position)

    # ---- data ----------------------------------------------------------------------------------
    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self.source, self.phot, self.shown, self._cache, self.data = None, None, [], {}, Loaded()
        self._drawn, self._want, self._joined = [], [], {}
        self._set_task.cancel()
        self._night_task.cancel()
        self._curve_task.cancel()
        self.saved.hide()
        kept = _kept.get(self.ctx)
        if kept is not None and kept.dataset_id == dataset_id:
            self.source, self._want, self._want_view = kept.source, list(kept.keys), kept.view
        if dataset_id is not None:
            self.show_loading("Reading the light curves")
        self.refresh()

    def refresh(self) -> None:
        ds, store = self.ctx.dataset_id, self.ctx.store
        if ds is None:
            self.show_no_data()
            return
        self._loading = True

        def load(_wanted: Any) -> Loaded:
            exposures = store.exposures(ds)
            for e in exposures:
                e.header = {}  # not needed here, and thousands of headers take real memory
            candidates, runs = store.candidates(ds), store.runs(ds)
            engines = {r.id: r.engine for r in runs}
            by_curve = {(c.run_id, c.lightcurve_key): c for c in candidates if c.lightcurve_key}
            by_star = {(c.engine, c.lightcurve_key) for c in candidates if c.lightcurve_key}
            stored = [
                cl.stored_entry(lc, by_curve.get((lc.run_id, lc.key)), (engines.get(lc.run_id or -1), lc.key) in by_star)
                for lc in store.lightcurves(ds)
            ]
            return Loaded(store.photometry_sets(ds), stored, {e.id: e for e in exposures if e.id is not None}, candidates, runs)

        self.latest.run(load, self._loaded, lambda exc: self.show_empty("The light curves could not be read", str(exc), ("Try again", self.refresh)))

    def _loaded(self, data: Loaded) -> None:
        self.data, self._loading, self._cache, self._joined = data, False, {}, {}
        if not data.exposures or not (data.sets or data.stored):
            self._pending = None
        if not data.exposures:
            self.show_no_data()
            return
        if not data.sets and not data.stored:
            actions = [("Go to analysis", lambda: self.ctx.navigate("analysis", engine="variable_star"))]
            self.show_empty(
                "No light curves have been measured yet",
                "The modules for variable stars and exoplanet transits measure the brightness of every star in each exposure. "
                "Their light curves appear here once one of them has run. That needs several dated exposures of the same field.",
                *(actions if self.ctx.has_page("analysis") else []),
            )
            return
        self.show_content()
        self.stars.set_sources(cl.sources(data.stored, data.runs, data.sets))
        if self._pending is not None:
            kwargs, self._pending = self._pending, None
            self.activate(**kwargs)
        else:
            self._want = self._want or [e.key for e in self.shown]
            available = self.stars.available()
            self._choose_source(self.source if self.source in available else available[0])

    def _choose_source(self, source: cl.Source) -> None:
        self.source = source = (source[0], source[1])
        self.stars.show_source(source)
        self._set_task.cancel()
        kind, which = source
        if kind != cl.SET:
            self.phot = None
            stored = self.data.stored
            rows = cl.latest_per_star(stored) if kind == cl.LATEST else [e for e in stored if e.curve and e.curve.run_id == which]
            self._fill(rows if kind == cl.LATEST else cl.in_order(rows))
            return
        path = next((p for k, p in self.data.sets if k == which), None)
        if path is None:
            self._fill([])
            return
        self.stars.note.setText("Reading the measurements")
        self._prepare("Reading the measurements")
        candidates = self.data.candidates

        def load(_wanted: Any) -> tuple[Any, list[Entry]]:
            from ..imaging.types import PhotometrySet

            phot = PhotometrySet.load(path)
            return phot, cl.set_entries(phot, str(which), str(path), candidates)

        def done(result: tuple[Any, list[Entry]]) -> None:
            self.phot = result[0]
            self._fill(result[1])

        self._set_task.run(load, done, lambda exc: self._fill([], f"These measurements could not be read: {exc}"))

    def _fill(self, entries: list[Entry], problem: str = "") -> None:
        wanted, self._want = self._want, []
        self.stars.set_entries(entries, wanted)
        if problem:
            self.notice.set_texts([problem], "error")

    # ---- the chosen stars ----------------------------------------------------------------------
    def _prepare(self, text: str) -> None:
        """Cover the graph, so that the old star is never taken for the new one."""
        self.veil.show_text(text)
        self.heading.setText(text)
        self.details.busy()
        self.export.setEnabled(False)

    def _selection_changed(self) -> None:
        chosen = self.stars.selected()
        keys = {e.key: e for e in chosen}
        # A star keeps its place, and so its colour, while others are added or removed.
        kept = [keys.pop(e.key) for e in self.shown if e.key in keys]
        self.shown = [*kept, *keys.values()][:MAX_CURVES]
        if len(chosen) > MAX_CURVES:
            self.stars.note.setText(f"Only {MAX_CURVES} of the {len(chosen):,} selected stars are drawn.")
        missing = [e for e in self.shown if e.curve is None and e.key not in self._cache]
        if not missing or self.phot is None:
            self._curve_task.cancel()
            self._curves_ready()
            return
        phot, exposures, cfg = self.phot, list(self.data.exposures.values()), self.ctx.settings
        self._prepare(f"Preparing {missing[0].name if len(missing) == 1 else fmt.count(len(missing), 'light curve')}")

        def load(wanted: Any) -> dict[tuple[Any, ...], LightCurve]:
            return {e.key: cv.curve_from_set(phot, e.row, exposures, cfg) for e in missing if e.row is not None and wanted()}

        def done(found: dict[tuple[Any, ...], LightCurve]) -> None:
            if len(self._cache) > 200:
                self._cache.clear()
            self._cache.update(found)
            self._curves_ready()

        def failed(exc: Exception) -> None:
            self.shown = []
            self._curves_ready()
            self.notice.set_texts([f"The light curve could not be prepared: {exc}"], "error")

        self._curve_task.run(load, done, failed)

    def _pairs(self) -> Pairs:
        found = ((e, e.curve or self._cache.get(e.key)) for e in self.shown)
        pairs = [(e, lc) for e, lc in found if lc is not None]
        joined = self._night_result(pairs)
        return pairs if joined is None or isinstance(joined, str) else [(pairs[0][0], joined.curve)]

    # ---- other nights --------------------------------------------------------------------------
    def _night_result(self, pairs: Pairs | None = None) -> Any:
        """What was found for the star in the graph: a joined curve, a reason, or None when it was not asked for."""
        one = self.shown[0].key if len(self.shown) == 1 and (pairs is None or len(pairs) == 1) else None
        return self._joined.get(one) if one is not None and self.nights.isChecked() else None

    def _nights_toggled(self) -> None:
        self._drawn, self._point = [], None  # the points are numbered differently now
        self._night_task.cancel()
        self._curves_ready()

    def _look_for_nights(self, entry: Entry, lc: LightCurve) -> None:
        ds, store, cfg = self.ctx.dataset_id, self.ctx.store, self.ctx.settings
        self._prepare("Looking for other nights of this star")

        def load(wanted: Any) -> Any:
            from ..photometry.nights import look_for_nights

            return look_for_nights(store, ds or 0, lc, cfg, wanted)

        def done(result: Any) -> None:
            self._joined[entry.key] = result
            self._curves_ready()

        self._night_task.run(load, done, lambda exc: done(f"The other nights could not be read: {exc}"))

    def _exposure(self, exposure_id: int) -> Exposure | None:
        joined = self._night_result()
        other = {} if joined is None or isinstance(joined, str) else joined.exposures
        return self.data.exposures.get(exposure_id) or other.get(exposure_id)

    def _curves_ready(self) -> None:
        pairs = self._pairs()
        self._night_task.cancel()
        if self.nights.isChecked() and len(pairs) == 1 and pairs[0][0].key not in self._joined:
            self._look_for_nights(*pairs[0])
            return
        one = pairs[0] if len(pairs) == 1 else None
        alone = "Only for a single star" if len(pairs) > 1 else ""
        has_period = bool(one and cv.best_period(one[1]))
        has_dip = bool(one and cv.dip_of(one[1], one[0].candidate))
        has_bjd = bool(pairs) and all(cv.has_bjd(lc) for _, lc in pairs)
        self.view.allow(PHASE, has_period, alone or "No period was looked for in this star, or none was found")
        self.view.allow(TRANSIT, has_dip, alone or "No transit-like dip was found in this star")
        self.system.allow(cv.BJD, has_bjd, "Needs the sky position of the star, which is not known here")
        wanted, self._want_view = self._want_view, None
        if wanted:
            self.view.set(wanted)
        if self.view.key in self.view.reasons:
            self.view.set(TIME)
        self.veil.lift()
        same = [e.key for e, _ in pairs] == self._drawn
        self._drawn = [e.key for e, _ in pairs]
        if not same:
            self.plot.chosen = None
        self.stars.mark([e for e, _ in pairs])
        self._redraw()
        self._show_point(self._point if same else None)
        self.details.show_star(pairs)
        self._fill_export(pairs)
        if self.source is not None:
            _kept[self.ctx] = Kept(self.ctx.dataset_id, self.source, list(self._drawn), self.view.key)

    def options(self) -> Options:
        system = cv.UTC_CLOCK if self.system.key in self.system.reasons else self.system.key
        return Options(self.unit.key, system, self.view.key, self.errors.key, self.join.key, self.means.key / 1440,
                       tuple(self.graph_menu.keys), self.graph_menu.arrange, self.apart.key)  # fmt: skip

    def _redraw(self) -> None:
        pairs, o = self._pairs(), self.options()
        folded = o.view == PHASE
        for c in (self.system, self.means):
            self.menus[c].menuAction().setEnabled(not folded and bool(pairs))
        self.join_action.setEnabled(not folded and bool(pairs))
        why = cv.why_together([lc for _, lc in pairs]) if o.view == TIME else "Only when the graph shows time"
        self.apart_action.setEnabled(not why)
        self.apart_action.setToolTip(why or self._apart_tip)
        self.graph_menu.follow(pairs[0][1] if pairs else None)
        self.graphs.setEnabled(not folded and bool(pairs))
        self.graphs.setToolTip("Not for a folded graph, which has no time axis" if folded else "Show sky, airmass, star size and more with the light curve")
        text, tip = self._join_words
        self.join_action.setText(f"{text} (not when folded)" if folded else text)
        self.join_action.setToolTip("Points side by side in a folded graph can be from different times, so no line joins them." if folded else tip)
        if folded:
            o = replace(o, bin_d=0.0, join=False)
        names = [e.title if e.candidate and len(pairs) <= MAX_OVERLAID else e.name for e, _ in pairs]
        self.plot.set_data([lc for _, lc in pairs], pairs[0][0].candidate if pairs else None, o, names)
        if pairs and (kept := _kept.get(self.ctx)) is not None:
            kept.view = o.view
        self._show_words(pairs, o)

    def _show_words(self, pairs: Pairs, o: Options) -> None:
        """The heading, and only those remarks that this graph needs."""
        if len(pairs) == 1:
            e = pairs[0][0]
            self.heading.setText(e.title if e.title == e.name else f"{e.title}, {e.name}")
        else:
            scale = ", each on its own scale" if len(pairs) > MAX_OVERLAID else ""
            self.heading.setText(f"{len(pairs)} stars{scale}" if pairs else "No star chosen")
        texts, kind = [], "info"
        joined = self._night_result()
        if self.nights.isChecked() and len(pairs) > 1:
            texts.append("Nights are joined for one star at a time.")
        elif joined is not None and o.view != PHASE:
            texts += [joined] if isinstance(joined, str) else joined.text
        if o.view == PHASE and len(pairs) == 1 and (p := cv.best_period(pairs[0][1])):
            period = fmt.measurement(Measurement("", p["period_d"], "d", p.get("period_err_d")))
            texts += [f"Folded with a period of {period} (modelled), {'reliable' if p.get('reliable') else 'not reliable'}."]
            kind = "info" if p.get("reliable") else "warn"
        if o.unit == cv.MAG:
            lost = sum(1 for _, lc in pairs for f in lc.rel_flux if f is not None and f <= 0)
            if lost:
                texts.append(f"{fmt.count(lost, 'measurement')} at or below zero light cannot be shown as a magnitude.")
        if o.view != PHASE and len(pairs) == 1:
            entry, lc = pairs[0]
            dip = cv.dip_of(lc, entry.candidate) if o.view == TRANSIT else None
            view = cv.transit_view(dip, cv.prediction_of(lc, entry.candidate)) if dip else None
            if words := cv.prediction_text(lc, entry.candidate, view):
                texts.append(words)
            if entry.role in (cl.COMPARISON, cl.CHECK) and not any(e.candidate for e in self.stars.entries):
                texts.append("No changing star was found. This is an ordinary star that the others are compared with, so a few low or high points are most likely noise, not a transit.")
        if o.aux and o.view != PHASE and len(pairs) > 1:
            texts.append(f"The extra graphs belong to {pairs[0][0].name}.")
        self.notice.set_texts(texts, kind)
        missing = cv.missing_text([lc for _, lc in pairs])
        self.readout.setText(missing)
        self.readout.setVisible(bool(missing))

    # ---- the selected point --------------------------------------------------------------------
    def _picked(self, slot: int, index: int) -> None:
        self._show_point((slot, index))

    def _show_point(self, at: tuple[int, int] | None) -> None:
        self._point = at
        pairs = self._pairs()
        if at is None or at[0] >= len(pairs):
            self.details.show_point(None, 0, None)
            return
        lc = pairs[at[0]][1]
        self.details.show_point(lc, at[1], self._exposure(lc.exposure_ids[at[1]]))

    def _open_point(self) -> None:
        pairs = self._pairs()
        if self._point is None or self._point[0] >= len(pairs):
            return
        entry, lc = pairs[self._point[0]]
        e = self._exposure(lc.exposure_ids[self._point[1]])
        if e is not None and e.dataset_id not in (None, self.ctx.dataset_id):
            home = next((d.name for d in self.ctx.store.datasets() if d.id == e.dataset_id), "another dataset")
            self.notice.set_texts([f"This exposure belongs to {home}. Open that dataset to look at it."])
            return
        x, y = position_in(lc, self._point[1])
        kwargs: dict[str, Any] = {"exposure_id": lc.exposure_ids[self._point[1]]}
        if x is not None and y is not None:
            kwargs.update(x=x, y=y)
        if entry.candidate is not None:
            kwargs["candidate_id"] = entry.candidate.id
        self.ctx.navigate("viewer", **kwargs)

    def _open_candidate(self) -> None:
        pairs = self._pairs()
        if pairs and pairs[0][0].candidate is not None:
            self.ctx.navigate("candidates", candidate_id=pairs[0][0].candidate.id)

    # ---- arriving from another page --------------------------------------------------------------
    def activate(
        self,
        candidate_id: int | None = None,
        lightcurve_id: int | None = None,
        group_key: str | None = None,
        star_id: int | None = None,
        **_: Any,
    ) -> None:
        """Show the curve of a candidate, a stored curve, or one star of a photometry set."""
        if not self._loading and self.is_empty:
            return  # the page already says that nothing has been measured
        if self._loading:
            self._pending = {"candidate_id": candidate_id, "lightcurve_id": lightcurve_id, "group_key": group_key, "star_id": star_id}
            return
        entry = next(
            (e for e in self.data.stored
             if (candidate_id is not None and e.candidate is not None and e.candidate.id == candidate_id)
             or (lightcurve_id is not None and e.curve is not None and e.curve.id == lightcurve_id)),
            None,
        )  # fmt: skip
        path = next((p for k, p in self.data.sets if k == group_key), None)
        if entry is not None and entry.curve is not None:
            self.stars.search.clear()
            self._want = [entry.key]
            self._want_view = TRANSIT if cv.dip_of(entry.curve, entry.candidate) else TIME
            newest = any(e.key == entry.key for e in cl.latest_per_star(self.data.stored))
            self._choose_source((cl.LATEST, "") if newest else (cl.RUN, entry.curve.run_id))
            return
        if path is not None and group_key is not None:
            self.stars.search.clear()
            self._want = [(cl.SET, group_key, str(path), star_id)]
            self._choose_source((cl.SET, group_key))
            return
        if self.source not in (available := self.stars.available()) or not self.shown:
            self._choose_source(self.source if self.source in available else available[0])
        if candidate_id is not None or lightcurve_id is not None or group_key is not None:
            self.notice.set_texts(["No stored light curve belongs to that item. Another star is shown."], "warn")

    # ---- export --------------------------------------------------------------------------------
    def _fill_export(self, pairs: Pairs) -> None:
        """The menu says what the file will hold, because that is more than what is visible."""
        menu = self.export.menu()
        menu.clear()
        self.export.setEnabled(bool(pairs))
        if not pairs:
            return
        what = pairs[0][0].name if len(pairs) == 1 else f"{len(pairs)} stars"
        n = max(len(lc.jd_utc_mid) for _, lc in pairs)
        kit.fill_menu(menu, [
            f"{what}, all {fmt.count(n, 'exposure')}, flagged points included",
            "Zoom, joining lines, mean values and the extra graphs are not exported",
            None,
            *((title, lambda k=key: self._export(k)) for key, title in exports.CURVE_FORMATS),
            None,
            ("Report to the AAVSO", self._export_aavso),
        ])  # fmt: skip

    def _export_aavso(self) -> None:
        pairs = self._pairs()
        if len(pairs) < 2:
            inform(self.window(), "Choose a comparison star too",
                   "An AAVSO report gives the brightness of your star next to one whose magnitude is known. In the list of stars, choose All "
                   "measured stars, click your star, then hold Ctrl and click a comparison star from the AAVSO chart. A third one can serve as a check.")  # fmt: skip
            return
        from ..reporting import aavso
        from .aavso_form import AavsoForm

        form = AavsoForm(self.window(), [(e.title if e.title == e.name else f"{e.title}, {e.name}", lc) for e, lc in pairs])
        if form.exec() != AavsoForm.DialogCode.Accepted:
            return
        details, stars, ds = form.details(), form.chosen(), self.ctx.dataset_id
        path = exports.ask_path(self.window(), "Report to the AAVSO", f"AAVSO {details.name.strip()}", ".txt", "AAVSO Extended File Format")
        if path is None:
            return
        self.saved.working(f"Saving {path.name}")

        def work() -> Path:
            out = aavso.export(*stars, details, path)
            self.ctx.store.log("light curves exported", f"AAVSO: {out}", dataset_id=ds)
            return out

        run(self, work, self.saved.saved, self.saved.failed)

    def _export(self, fmt_key: str) -> None:
        pairs = self._pairs()
        if not pairs:
            return
        curves: Sequence[LightCurve] = [lc for _, lc in pairs]
        candidate = pairs[0][0].candidate if len(pairs) == 1 else None
        title, suffix = dict(exports.CURVE_FORMATS)[fmt_key], f".{fmt_key}"
        name = pairs[0][0].title if len(curves) == 1 else f"{len(curves)} light curves"
        path = exports.ask_path(self.window(), "Export light curves", name, suffix, title)
        if path is None:
            return
        files = {i: e.name for lc in curves for i in lc.exposure_ids if (e := self._exposure(i)) is not None}
        o, ds = self.options(), self.ctx.dataset_id
        self.saved.working(f"Saving {path.name}")

        def work() -> Path:
            out = exports.write_curves(curves, path, fmt_key, files, candidate, o.unit, self._export_system(o.system))
            self.ctx.store.log("light curves exported", f"{fmt_key.upper()}: {out}", dataset_id=ds)
            return out

        run(self, work, self.saved.saved, self.saved.failed)

    @staticmethod
    def _export_system(system: str) -> str:
        return cv.JD if system == cv.UTC_CLOCK else system
