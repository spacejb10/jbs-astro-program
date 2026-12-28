"""Timeline page: when each exposure was taken, with which filter, and in which ones something was found."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSize
from PySide6.QtWidgets import QWidget

from ..core.models import Candidate, Status
from ..reporting.content import by_interest
from . import format as fmt
from . import kit, theme
from . import timeline_model as tm
from .background import Latest
from .context import AppContext
from .legend import Key, Legend
from .names import display_title, kind_name
from .page import Page
from .registry import PageEntry
from .state_list import StateList
from .timeline_plot import MAX_CHANGE_LINES, TimelinePlot
from .viewer_canvas import symbol_pixmap
from .widgets import ElidedLabel, KeyValues, NoteList, button, column, label, row

STRIPS = (("fwhm", "Star size"), ("sky", "Sky brightness"), ("temperature", "Sensor temperature"))
SHOWN = ["fwhm", "sky"]


class ExposureDetails(QWidget):
    """The chosen exposure and everything that was found in it."""

    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self.bar: tm.Bar | None = None
        self.hint = label("Click an exposure or a mark to see what belongs to it.", "dim", wrap=True)
        self.name = ElidedLabel()
        self.excluded = NoteList()
        self.facts = KeyValues(104)
        self.open_image = button("Open in viewer", self.view, icon="viewer")
        self.found_title = label(role="section")
        self.found = StateList("Findings in this exposure")
        self.found.opened.connect(self._open_candidate)
        self.one = QWidget()
        self.one.setLayout(column(self.name, self.excluded, self.facts, row(self.open_image, None), self.found_title, self.found, spacing=theme.S3))
        self.setLayout(column(self.hint, self.one, spacing=0))
        self.show_exposure(None, tm.Timeline(), [])

    def show_exposure(self, bar: tm.Bar | None, m: tm.Timeline, candidates: list[Candidate]) -> None:
        self.bar = bar
        self.hint.setVisible(bar is None)
        self.one.setVisible(bar is not None)
        if bar is None:
            return
        e = bar.exposure
        self.name.setText(e.name)
        self.excluded.set_texts([f"Excluded from analysis: {e.exclude_reason or 'no reason recorded'}"] if e.excluded else [], "warn")
        rows = [("Start (UTC)", tm.clock_text(bar.start)),
                ("End (UTC)", tm.clock_text(bar.end) if bar.duration_d is not None else fmt.NOT_RECORDED),
                ("Exposure time", fmt.with_unit(e.exposure_s, "s")), ("Filter", e.filter or fmt.NOT_RECORDED)]  # fmt: skip
        for s in m.strips:
            rows.append((s.title, fmt.number(s.values.get(e.id or -1), 4), s.tip))  # type: ignore[arg-type]
        self.facts.set_rows(rows)
        self.open_image.setVisible(self.ctx.has_page("viewer"))
        self.found_title.setText(f"Possible findings in it: {len(candidates):,}" if candidates else "Nothing was found in it")
        self.found.clear()
        for c in candidates:
            self.found.add_row(display_title(c), f"{c.uid}, {kind_name(c.category, short=True).lower()}", c.id, kit.EVIDENCE_WORDS.get(c.quality, ""),
                               symbol_pixmap(c.category), tip=c.title)  # fmt: skip
        self.found.fit_height()
        self.found.setVisible(bool(candidates))

    def view(self) -> None:
        if self.bar and self.ctx.has_page("viewer"):
            self.ctx.navigate("viewer", exposure_id=self.bar.exposure.id)

    def _open_candidate(self, candidate_id: int) -> None:
        if self.ctx.has_page("candidates"):
            self.ctx.navigate("candidates", candidate_id=candidate_id)


class TimelinePage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self._build = Latest(self)
        self._parts: tuple[Any, ...] = ((), (), (), ())
        self.dismissed = False
        self.hidden: set[str] = set(kit.recall("timeline.hidden", []))
        self.strips: list[str] = list(kit.recall("timeline.strips", SHOWN))
        self.plot = TimelinePlot()
        self.plot.picked.connect(self._picked)
        self.plot.opened.connect(self._open)
        self.details = ExposureDetails(ctx)
        self.rest = StateList("Images that are not on the timeline")
        self.rest.opened.connect(self._view)
        self.panel = kit.SidePanel("timeline")
        self.panel.add("exposure", "Exposure", self.details)
        self.panel.add("rest", "Not on the timeline", self.rest)

        self.stepper = kit.Stepper("exposure")
        self.stepper.stepped.connect(self.plot.step)
        self.show_menu = kit.menu_button("Show", kind="quiet", icon="adjust", tip="Which findings and graphs are drawn")
        self.show_menu.menu().aboutToShow.connect(self._fill_menu)
        self.all = button("Show all", self.plot.fit, "quiet", "fit", "Show the whole timeline again (0)")
        self.plot.zoom_changed.connect(self.all.setEnabled)
        self.details_button = button("Details", None, "quiet", "panel", "The chosen exposure and what was found in it")
        self.panel.attach("exposure", self.details_button)
        for w in (self.stepper, self.show_menu, self.all):
            self.tool_row.addWidget(w)
        self.tool_row.addStretch(1)
        self.tool_row.addWidget(self.details_button)

        self.facts = label(role="dim", wrap=True)
        self.rest_button = button("", lambda: self.panel.toggle("rest"), "link")
        self.legend = Legend()
        self.no_time = label("None of the exposures has a usable time, so there is nothing to draw.", "dim", wrap=True)
        self.help = label("Wheel: move. Ctrl and wheel: zoom.", "faint")
        head = row(self.facts, self.rest_button, self.help, spacing=theme.S4)
        head.setStretch(0, 1)
        main = QWidget()
        lay = column(head, self.legend, self.no_time, self.plot, None, spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S3, theme.S2))
        lay.setStretch(3, 1000)
        main.setLayout(lay)
        self.body.addWidget(kit.PanelHost(main, self.panel, replace_below=700), 1)
        self.panel.restore()
        self._picked(None)

    def minimumSizeHint(self) -> QSize:
        return QSize(400, 200)

    # ---- data ----------------------------------------------------------------------------------
    def on_dataset_changed(self, dataset_id: int | None) -> None:
        self.plot.chosen = None
        self.refresh()

    def refresh(self) -> None:
        ds, store = self.ctx.dataset_id, self.ctx.store
        if ds is None:
            self.show_no_data()
            return

        def load(_wanted: Any) -> tuple[Any, ...]:
            exposures = store.exposures(ds)
            for e in exposures:
                e.header = {}
            done = (r for r in store.runs(ds) if r.engine == "forensics" and r.status == "completed" and r.tables.get("frames"))
            newest = next(done, None)
            return exposures, store.sessions(ds), store.candidates(ds), newest.tables["frames"] if newest else []

        def ready(parts: tuple[Any, ...]) -> None:
            self._parts = parts
            if parts[0]:
                self._rebuild()
            else:
                self.show_no_data()

        self.latest.run(load, ready, lambda exc: self.show_empty("The timeline could not be read", str(exc), ("Try again", self.refresh)))

    def _rebuild(self) -> None:
        parts, dismissed, hidden, strips = self._parts, self.dismissed, set(self.hidden), list(self.strips)

        def work(_wanted: Any) -> tm.Timeline:
            m = tm.build(*parts, dismissed=dismissed, hidden=hidden)
            m.strips = [s for s in m.strips if s.key in strips]
            return m

        self._build.run(work, self._show)

    def _show(self, m: tm.Timeline) -> None:
        self.show_content()
        for w in (self.plot, self.help):
            w.setVisible(bool(m.bars))
        self.no_time.setVisible(not m.bars)
        if m.bars:
            self.plot.set_model(m, keep_view=True)
        self.legend.set_keys(legend_keys(m))
        self.facts.setText(facts(m))
        n = len(m.unplaced)
        self.rest_button.setText(f"{fmt.count(n, 'image')} not on the timeline")
        self.rest_button.setVisible(n > 0)
        self.rest.clear()
        for e, why in m.unplaced:
            self.rest.add_row(e.name, why, e.id, tip=e.path)
        self.rest.fit_height()
        if not n and self.panel.open_key == "rest":
            self.panel.close_panel()
        self._show_position()

    def _fill_menu(self) -> None:
        menu = self.show_menu.menu()
        menu.clear()
        kinds = [k for k in tm.ROWS if any(c.category == k for c in self._parts[2])]
        items: list[Any] = [(kind_name(k, short=True), lambda on, k=str(k): self._toggle_kind(k, on), k not in self.hidden) for k in kinds]
        if any(c.status == Status.DISMISSED for c in self._parts[2]):
            items += [None, ("Dismissed candidates too", self._toggle_dismissed, self.dismissed)]
        items += [None, *((title, lambda on, k=key: self._toggle_strip(k, on), key in self.strips) for key, title in STRIPS)]
        kit.fill_menu(menu, items)

    def _toggle_kind(self, kind: str, on: bool) -> None:
        (self.hidden.discard if on else self.hidden.add)(kind)
        kit.remember("timeline.hidden", sorted(self.hidden))
        self._rebuild()

    def _toggle_dismissed(self, on: bool) -> None:
        self.dismissed = on
        self._rebuild()

    def _toggle_strip(self, key: str, on: bool) -> None:
        self.strips = [k for k, _ in STRIPS if (on if k == key else k in self.strips)]
        kit.remember("timeline.strips", self.strips)
        self._rebuild()

    # ---- selection -----------------------------------------------------------------------------
    def found_in(self, bar: tm.Bar) -> list[Candidate]:
        m, i = self.plot.model, bar.exposure.id
        found = [x.candidate for x in m.lasting if any(s.exposure_id == i for s in x.candidate.sightings)]
        return by_interest(found + [c for x in m.markers if x.exposure_id == i for c in x.candidates])

    def _picked(self, bar: tm.Bar | None) -> None:
        self.details.show_exposure(bar, self.plot.model, self.found_in(bar) if bar else [])
        self._show_position()
        if bar is not None and self.panel.open_key != "exposure" and self.isVisible():
            self.panel.open("exposure")

    def _show_position(self) -> None:
        self.stepper.set_position(self.plot.index(), len(self.plot.model.bars))

    def _view(self, exposure_id: int | None, **more: Any) -> None:
        if exposure_id is not None and self.ctx.has_page("viewer"):
            self.ctx.navigate("viewer", exposure_id=exposure_id, **more)

    def _open(self, item: tm.Bar | tm.Marker | tm.Lasting) -> None:
        """A double click: one finding opens itself, several or none the exposure."""
        found = [item.candidate] if isinstance(item, tm.Lasting) else item.candidates if isinstance(item, tm.Marker) else []
        if len(found) == 1 and self.ctx.has_page("candidates"):
            self.ctx.navigate("candidates", candidate_id=found[0].id)
        elif isinstance(item, tm.Marker):
            self._view(item.exposure_id)
        elif isinstance(item, tm.Bar):
            self._view(item.exposure.id)


def legend_keys(m: tm.Timeline) -> list[Key]:
    """Only what the names of the rows do not already say."""
    keys = []
    if any(b.exposure.excluded for b in m.bars):
        keys.append(Key("Excluded exposure", theme.PLOT_FLAGGED, "hollow", "s"))
    if any(b.duration_d is None for b in m.bars):
        keys.append(Key("Exposure time not recorded", theme.PLOT_NEUTRAL, "hollow", "|"))
    if 0 < len(m.changes) <= MAX_CHANGE_LINES:
        keys.append(Key("Filter change", theme.TEXT_FAINT, "line"))
    if m.time.breaks:
        keys.append(Key("Idle time, drawn shortened", theme.LINE_STRONG, "band"))
    if m.lasting:
        keys.append(Key("Seen in most exposures", theme.TEXT_DIM, "line"))
    return keys


def facts(m: tm.Timeline) -> str:
    parts = [fmt.count(len(m.bars), "exposure")]
    total = sum(b.duration_d or 0.0 for b in m.bars if b.exposure.image_type not in tm.KINDS and not b.exposure.excluded)
    if total:
        parts.append(f"{fmt.duration(total * 86400)} of light in total")
    if m.bars:
        parts.append(fmt.date_range([tm.clock_text(m.bars[0].start), tm.clock_text(m.bars[-1].start)]))
    if len(m.sessions) > 1:
        parts.append(fmt.count(len(m.sessions), "session"))
    if m.changes:
        parts.append(fmt.count(len(m.changes), "filter change"))
    if m.n_unplaced_sightings:
        parts.append(f"{fmt.count(m.n_unplaced_sightings, 'candidate sighting')} without a time")
    return ", ".join(parts) + ". Times in UTC."
