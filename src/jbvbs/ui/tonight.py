"""Tonight page: what is worth pointing the telescope at, best first, with the reasons in words."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..planning import forecast as fc
from ..planning import tonight as tn
from ..solar.online import ago
from . import format as fmt
from . import kit, theme
from .background import Latest
from .context import AppContext
from .page import Page
from .planetary import PlaceForm, site_of
from .registry import PageEntry
from .rows import RowColumn, RowsModel
from .sky_events import LOCAL, column_widget, moment, now_jd
from .sky_lists import SkyLists
from .widgets import KeyValues, NoteList, button, column, confirm, hline, label, make_table, row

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


class CloudStrip(QWidget):
    """One box for every hour of the night: the fuller, the more cloud. The number is always written in it."""

    H, STEP_W = 40, 46

    def __init__(self) -> None:
        super().__init__()
        self.hours: list[tuple[str, float]] = []
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(self.STEP_W * max(1, len(self.hours)), self.H)

    def minimumSizeHint(self) -> QSize:
        return QSize(120, self.H)

    def show_night(self, f: fc.Forecast, start: float, end: float) -> None:
        self.hours = [(clock(t), c) for t, c in zip(f.jd, f.cloud, strict=True) if start - fc.HOUR / 2 <= t <= end + fc.HOUR / 2]
        text = ", ".join(f"{t} {c:.0f} %" for t, c in self.hours)
        self.setToolTip("Clouds expected at each hour, as a share of the sky. Your local time")
        self.setAccessibleName("Clouds expected at each hour")
        self.setAccessibleDescription(text)
        self.updateGeometry()
        self.update()

    def paintEvent(self, _event: Any) -> None:
        if not self.hours:
            return
        p = QPainter(self)
        w = min(self.STEP_W, self.width() / len(self.hours))
        every = 1 if w >= 38 else 2 if w >= 19 else 3  # every how many hours there is room for the words
        cloud, bottom = QColor(theme.TEXT_DIM), 22.0
        for i, (hour, share) in enumerate(self.hours):
            box = QRectF(i * w, 0, max(2.0, w - 3), bottom)
            cloud.setAlphaF(0.45)
            p.fillRect(box, QColor(theme.RAISED))
            p.fillRect(QRectF(box.x(), bottom * (1 - share / 100), box.width(), bottom * share / 100), cloud)
            if i % every == 0:
                wide = QRectF(box.x() if every == 1 else box.x() - w / 2, 0, box.width() if every == 1 else box.width() + w, bottom)
                p.setPen(QColor(theme.TEXT))
                p.drawText(wide, Qt.AlignmentFlag.AlignCenter, f"{share:.0f}%")
                p.setPen(QColor(theme.TEXT_DIM))
                p.drawText(wide.translated(0, bottom - 2), Qt.AlignmentFlag.AlignCenter, hour)
        p.end()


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
        lists = row(button("Open Sky events", lambda: ctx.navigate("events"), "link"), self.lists_note, spacing=theme.S3)
        lists.setStretch(1, 1)
        self.lists_row.setLayout(lists)
        self.place_row = QWidget()
        place = row(button("Set my place", lambda: ctx.navigate("settings", view="analysis"), "link"), label(FROM_FILES, "dim", wrap=True), spacing=theme.S3)
        place.setStretch(1, 1)
        self.place_row.setLayout(place)
        self.clouds = label(role="dim", wrap=True)
        self.strip = CloudStrip()
        self.ask = button("Show the clouds", self._ask, "link")
        self.ask_row = QWidget()
        self.ask_row.setLayout(row(label("A forecast of the clouds can be shown here.", "dim"), self.ask, None, spacing=theme.S2))
        self.forecast: fc.Forecast | None = None
        self._site: tn.Site | None = None
        self._weather = Latest(self)
        self._asking = False
        self._asked_at = 0.0  # JD of the last question, answered or not
        self._asked_for: tn.Site | None = None
        self._problem = ""
        self.chips = kit.ChipRow("What to list")
        self.chips.key = kit.recall("tonight.group", "")
        self.chips.chosen.connect(self._group_chosen)
        top = QWidget()
        top.setLayout(column(self.head, self.clouds, self.strip, self.ask_row, self.field, self.place_row, self.lists_row, self.chips, spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))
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
        self.credit = label(CREDIT, "faint", wrap=True)
        foot.setLayout(column(self.foot, self.credit, spacing=2, margins=(theme.S4, 6, theme.S4, 6)))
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

        place: list[tn.Site] = []

        def work(wanted: Callable[[], bool]) -> tn.Plan | None:
            site = find()
            if site is None:
                return None
            place[:] = [site]
            return tn.plan(now, site, tn.field_of(store.exposures(ds) if ds is not None else []), lists, wanted)

        self.latest.run(work, lambda plan: self._have(plan, place[0] if place else None), lambda exc: self.show_empty("Tonight could not be worked out", str(exc), ("Try again", self.refresh)))

    def _look_again(self) -> None:
        if self.isVisible():
            self.refresh()

    def _lists_changed(self) -> None:
        if self.sky.lists is not None and (self.plan is None or not self.plan.had_events):
            self.refresh()

    def _have(self, plan: tn.Plan | None, site: tn.Site | None) -> None:
        self.show_content()
        self.plan, self._site = plan, site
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
        self._show_clouds()
        self._fetch_clouds()

    # ---- the clouds ----------------------------------------------------------------------------
    def _ask(self) -> None:
        if not confirm(self, "Show the clouds?", fc.WHAT_IS_SENT, "Show the clouds"):
            return
        self.ctx.settings.weather_enabled = True
        try:
            self.ctx.settings.save()
        except OSError as exc:
            self.ctx.settings.weather_enabled = False
            self._problem = f"The choice could not be saved: {exc.strerror}."
            self._show_clouds()
            return
        self.ctx.settings_changed.emit()  # looks at the page again, which fetches it

    def _fetch_clouds(self) -> None:
        """Only while somebody looks at the page, and at most once an hour."""
        site, now, cfg = self._site, now_jd(), self.ctx.settings
        if not cfg.weather_enabled or site is None or not self.isVisible():
            return
        place = fc.rounded(site)
        if self._asked_for == place and (self._asking or now - self._asked_at < fc.PAUSE / 6):
            return  # also after a failure: ten minutes
        if self.forecast is not None and self.forecast.place == place and now - self.forecast.fetched < fc.PAUSE:
            return
        store = self.ctx.store
        self._asking, self._asked_at, self._asked_for = True, now, place

        def have(found: fc.Forecast) -> None:
            self._asking, self._problem = False, ""
            if self._site is not None and fc.rounded(self._site) == found.place:
                self.forecast = found
            self._show_clouds()

        def failed(exc: Exception) -> None:
            self._asking = False
            self._problem = f"The clouds could not be fetched. {exc}"
            self._show_clouds()

        self._weather.run(lambda _wanted: fc.fetch(store, cfg, site), have, failed)

    def _usable(self) -> fc.Forecast | None:
        """The forecast, if it may be shown and says something about this night."""
        p, now = self.plan, now_jd()
        if not self.ctx.settings.weather_enabled or self._site is None or p is None or p.start is None or p.end is None:
            return None
        f = self.forecast
        if f is None or f.place != fc.rounded(self._site) or now - f.fetched > fc.TOO_OLD:
            f = self.forecast = fc.load(self._site, now)
        return f if f is not None and f.covers(p.start, p.end) else None

    def _show_clouds(self) -> None:
        on, f, p = self.ctx.settings.weather_enabled, self._usable(), self.plan
        dark = p is not None and p.start is not None
        self.ask_row.setVisible(not on and dark)
        self.strip.setVisible(f is not None)
        if f is not None and p is not None and p.start is not None and p.end is not None:
            self.clouds.setText(fc.words(f, p.start, p.end, clock))
            self.strip.show_night(f, p.start, p.end)
        else:
            self.clouds.setText(self._problem or "Fetching the clouds." if on or self._problem else "")
        self.clouds.setVisible(bool(self.clouds.text()) and (dark or bool(self._problem)))
        self.credit.setText(f"{CREDIT} {fc.CREDIT}" if f is not None else CREDIT)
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
        f = self._usable()
        note = NO_WEATHER if f is None else f"The clouds are a forecast, fetched {ago(max(0.0, now_jd() - f.fetched))}. They do not change the order of the list, so look outside first."
        self.foot.setText(note if self.model.rows else f"Nothing of this kind is well placed tonight. {note}")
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
        if (f := self._usable()) is not None and f.covers(p.begin, p.end):
            facts.append(("Clouds then", f"{fc.sky(f.mean(p.begin, p.end))}, {f.mean(p.begin, p.end):.0f} %"))
        if p.size:
            facts.append(("Size", size_text(p.size)))
        if p.mag is not None:
            facts.append(("Magnitude", f"{p.mag:.1f}"))
        if p.ra is not None and p.dec is not None:
            facts += [("RA (J2000)", fmt.ra(p.ra)), ("Dec (J2000)", fmt.dec(p.dec))]
        self.facts.set_rows(facts)
