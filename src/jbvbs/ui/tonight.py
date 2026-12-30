"""Tonight page: what is worth pointing the telescope at, best first, with the reasons in words."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..planning import tonight as tn
from . import format as fmt
from . import kit, theme
from .context import AppContext
from .page import Page
from .planetary import PlaceForm, site_of
from .registry import PageEntry
from .rows import RowColumn, RowsModel
from .sky_events import LOCAL, column_widget, moment, now_jd
from .sky_lists import SkyLists
from .widgets import KeyValues, NoteList, button, column, hline, label, make_table, row

GROUPS = {"": "Everything", tn.DEEP: "Deep sky", tn.PLANET: "Planets", tn.CHANGE: "Changing stars"}
KIND_ICONS = {tn.DEEP: "galaxy", tn.PLANET: "planet", tn.CHANGE: "events"}
CREDIT = "Deep-sky objects: OpenNGC by Mattia Verga, CC BY-SA 4.0, a selection."
AGAIN = 10 * 60_000  # ms
FROM_FILES = "This is for the place named in the files of the open dataset. Is that not where you are? Set your own in Settings."
NO_WEATHER = "Calculated from your place, the time and the Moon. The weather is not known here, so look outside first."


def clock(jd: float) -> str:
    return f"{moment(jd + 30 / 86400, LOCAL):%H:%M}"


def moon_text(p: tn.Pick) -> str:
    if p.group == tn.PLANET:
        return ""
    return "Down" if p.moon_away is None and p.group == tn.DEEP else "" if p.moon_away is None else f"{p.moon_away:.0f}° away"


def size_text(size: float | None) -> str:
    if size is None:
        return ""
    return f"{size / 60:.1f}°" if size >= 60 else f"{size:.0f}′" if size >= 1 else f"{size * 60:.0f}″"


COLUMNS = (
    RowColumn("What", lambda p: p.title, width=230),
    RowColumn("Kind", lambda p: p.kind, width=138),
    RowColumn("Tonight", lambda p: p.verdict, lambda p: p.points, width=76, tip=lambda p: " ".join(p.reasons)),
    RowColumn("When", lambda p: f"{clock(p.begin)} to {clock(p.end)}", lambda p: p.begin, width=122,
              tip=lambda p: "From beginning to end" if p.group == tn.CHANGE else "While it is well placed. Your local time"),
    RowColumn("Highest", lambda p: f"{p.altitude:.0f}° at {clock(p.best)}", lambda p: p.altitude, width=112,
              tip=lambda _p: "Height above the horizon at its best moment, 90° is straight up"),
    RowColumn("Moon", moon_text, lambda p: p.moon_away, width=88, tip=lambda _p: "How far the Moon is from it while both are up"),
    RowColumn("Size", lambda p: size_text(p.size), lambda p: p.size, right=True, width=62, tip=lambda _p: "The long way. The full Moon is 30′ across"),
    RowColumn("Magnitude", lambda p: "" if p.mag is None else f"{p.mag:.1f}", lambda p: p.mag, right=True, width=86),
)  # fmt: skip


def headline(p: tn.Plan) -> str:
    if p.start is None or p.end is None:
        return "It does not get dark enough for deep-sky pictures tonight."
    kind = "Deep twilight" if p.twilight else "Dark"
    moon = f"The Moon is {p.moon_lit * 100:.0f} % lit"
    if p.moon_lit < 0.03:
        moon = "New Moon"
    elif p.moon_free < 0.1:
        moon += " and up all that time"
    elif p.moon_free > p.hours - 0.1:
        moon += " but down all that time"
    else:
        moon += f" and leaves {p.moon_free:.1f} h without moonlight"
    return f"{kind} from {clock(p.start)} to {clock(p.end)}, {p.hours:.1f} h. {moon}."


class TonightPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.plan: tn.Plan | None = None
        self._chosen = ""
        self.sky = SkyLists.of(ctx)
        self.head = label(role="strong", wrap=True)
        self.field = label(role="dim", wrap=True)
        self.lists_note = label("Planet transits and eclipsing stars appear here too once their lists are downloaded.", "dim", wrap=True)
        self.lists_row = QWidget()
        self.lists_row.setLayout(row(self.lists_note, button("Open Sky events", lambda: ctx.navigate("events"), "link"), None, spacing=theme.S2))
        self.place_row = QWidget()
        self.place_row.setLayout(row(label(FROM_FILES, "dim", wrap=True), button("Set my place", lambda: ctx.navigate("settings", view="analysis"), "link"), None, spacing=theme.S2))
        self.chips = kit.ChipRow("What to list")
        self.chips.key = kit.recall("tonight.group", "")
        self.chips.chosen.connect(self._group_chosen)
        top = QWidget()
        top.setLayout(column(self.head, self.field, self.place_row, self.lists_row, self.chips, spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))
        self.model = RowsModel(COLUMNS)
        self.table = make_table(self.model)
        self.table.setSelectionMode(self.table.SelectionMode.SingleSelection)
        self.table.setAccessibleName("What to shoot tonight, best first")
        for i, c in enumerate(COLUMNS):
            self.table.setColumnWidth(i, c.width)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._row_changed())
        self.table.clicked.connect(lambda _i: self.panel.open("why"))
        self.table.activated.connect(lambda _i: self.panel.open("why"))
        self.foot = label(NO_WEATHER, "faint")
        self.foot.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        foot = QWidget()
        foot.setLayout(column(self.foot, label(CREDIT, "faint", wrap=True), spacing=2, margins=(theme.S4, 6, theme.S4, 6)))
        self.panel = kit.SidePanel("tonight")
        self.nothing = label("Choose a row to see why it is in the list.", "dim", wrap=True)
        self.what, self.kind, self.why, self.facts = label(role="strong", wrap=True), label(role="dim"), NoteList(), KeyValues(104)
        self.details = QWidget()
        self.details.setLayout(column(self.what, self.kind, self.why, self.facts, spacing=theme.S3))
        self.panel.add("why", "Why tonight", column_widget(self.nothing, self.details))
        self.planner = QWidget()
        self.planner.setLayout(column(top, hline(), self.table, hline(), foot, spacing=0))
        self.planner.layout().setStretch(2, 1)
        self.place = PlaceForm(ctx, "What is up tonight depends on where you are.")
        self.place.hide()
        self.host = kit.PanelHost(self.planner, self.panel, replace_below=900)
        self.body.addWidget(self.host, 1)
        self.body.addWidget(self.place)
        self.sky.changed.connect(self._lists_changed)
        ctx.settings_changed.connect(self.refresh)
        self._clock = QTimer(self, interval=AGAIN)
        self._clock.timeout.connect(self._look_again)
        self._clock.start()
        self._show_details()

    # ---- working it out ------------------------------------------------------------------------
    def refresh(self) -> None:
        self.sky.read()
        if self.plan is None:
            self.show_loading("Looking at tonight's sky")
        find, store, ds, lists, now = site_of(self.ctx), self.ctx.store, self.ctx.dataset_id, self.sky.lists, now_jd()

        def work(wanted: Callable[[], bool]) -> tn.Plan | None:
            site = find()
            if site is None:
                return None
            return tn.plan(now, site, tn.field_of(store.exposures(ds) if ds is not None else []), lists, wanted)

        self.latest.run(work, self._have, lambda exc: self.show_empty("Tonight could not be worked out", str(exc), ("Try again", self.refresh)))

    def _look_again(self) -> None:
        if self.isVisible():
            self.refresh()

    def _lists_changed(self) -> None:
        if self.sky.lists is not None and (self.plan is None or not self.plan.had_events):
            self.refresh()

    def _have(self, plan: tn.Plan | None) -> None:
        self.show_content()
        self.plan = plan
        self.place.setVisible(plan is None)
        self.host.setVisible(plan is not None)
        if plan is None:
            return
        self.head.setText(headline(plan))
        f = plan.field
        self.field.setText(
            f"Your field is {size_text(f.long)} by {size_text(f.short)}, from your newest exposures." if f
            else "Import exposures that name your telescope and camera, and the list also says what fits your field.")  # fmt: skip
        self.lists_row.setVisible(not plan.had_events)
        self.place_row.setVisible(self.ctx.settings.site_lat_deg is None or self.ctx.settings.site_lon_deg is None)
        self._fill()

    def _group_chosen(self, key: str) -> None:
        kit.remember("tonight.group", key)
        self._fill()

    def activate(self, group: str | None = None, **_: Any) -> None:
        if group in GROUPS:
            self.chips.go_to(group)

    def _fill(self) -> None:
        if self.plan is None:
            return
        n = Counter(p.group for p in self.plan.picks)
        key = self.chips.key or ""
        self.chips.set_chips([(k, t, n[k] if k else n.total()) for k, t in GROUPS.items()], key)
        self.model.set_rows([p for p in self.plan.picks if key in ("", p.group)])
        at = next((i for i, p in enumerate(self.model.rows) if p.title == self._chosen), None)
        if at is None:
            self.table.clearSelection()
        else:
            self.table.selectRow(at)
        self.foot.setText(NO_WEATHER if self.model.rows else f"Nothing of this kind is well placed tonight. {NO_WEATHER}")
        self._show_details()

    # ---- one of them ---------------------------------------------------------------------------
    def _row_changed(self) -> None:
        found = self.table.selectionModel().selectedRows()
        if found:
            self._chosen = self.model.rows[found[0].row()].title
        self._show_details()

    def _show_details(self) -> None:
        found = self.table.selectionModel().selectedRows()
        p = self.model.rows[found[0].row()] if found else None
        self.nothing.setVisible(p is None)
        self.details.setVisible(p is not None)
        if p is None:
            return
        self.what.setText(p.title)
        self.kind.setText(f"{p.kind}. {p.verdict} tonight.")
        self.why.set_texts(p.reasons)
        facts = [("When", f"{clock(p.begin)} to {clock(p.end)}"), ("Highest", f"{p.altitude:.0f}° at {clock(p.best)}")]
        if p.size:
            facts.append(("Size", size_text(p.size)))
        if p.mag is not None:
            facts.append(("Magnitude", f"{p.mag:.1f}"))
        if p.ra is not None and p.dec is not None:
            facts += [("RA (J2000)", fmt.ra(p.ra)), ("Dec (J2000)", fmt.dec(p.dec))]
        self.facts.set_rows(facts)
