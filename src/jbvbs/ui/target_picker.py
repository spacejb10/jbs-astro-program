"""Pick a target: the part of the Deep Sky page that finds an object by height, type, filter and size, and frames it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QComboBox, QLineEdit, QSlider, QWidget

from ..catalogues import survey
from ..catalogues.client import Client
from ..core.errors import Cancelled, JbvbsError
from ..planning import finder as fi
from ..planning import framing as fr
from ..planning import tonight as tn
from . import format as fmt
from . import kit, theme
from .background import Latest
from .context import AppContext
from .flow import FlowRow
from .framing_view import CameraDialog, FramingView, field_text, view_degrees
from .planetary import PlaceForm, site_of
from .rows import RowColumn, RowsModel
from .sky_events import now_jd
from .tonight import CREDIT, clock, size_text
from .widgets import KeyValues, NoteList, button, column, hline, label, make_table, row

RIG = "framing.rig"
HEIGHTS = tuple((h, f"At least {h}° high") for h in (15, 20, 25, 30, 35, 40, 45, 50, 60, 70))
HOURS = ((0.5, "for half an hour"), (1.0, "for 1 hour"), (2.0, "for 2 hours"), (3.0, "for 3 hours"), (4.0, "for 4 hours"), (6.0, "for 6 hours"))
FILTERS = (("", "Any filter"), (fi.BROAD, "Broadband (no filter, or LRGB)"), (fi.DUAL, "Dual band"), (fi.NARROW, "Narrowband"))
FITS = (("", "Any size"), (fi.SINGLE, "Fits in one picture"), (fi.MOSAIC, "Needs a mosaic"))
WHAT_IS_SENT = "To show a picture of the sky here, the place of the object you choose is sent to a public sky survey. Nothing about you or your place is sent."
LIGHT = {
    True: "Its light is mostly in a few colours (hydrogen and oxygen), so a dual-band or narrowband filter shows it well, also from a town or with the Moon up. Without a filter it needs a dark sky.",
    False: "It shines in all colours, like stars do. A narrowband or dual-band filter would take most of its light away, so use none, or LRGB.",
}

COLUMNS = (
    RowColumn("What", lambda f: f.title, width=220),
    RowColumn("Type", lambda f: f.kind, width=134),
    RowColumn("Tonight", lambda f: f.pick.verdict, lambda f: f.pick.points, width=76, tip=lambda f: " ".join(f.pick.reasons)),
    RowColumn("When", lambda f: f"{clock(f.pick.begin)} to {clock(f.pick.end)}", lambda f: f.pick.begin, width=116,
              tip=lambda _f: "While it is as high as you asked for and the sky is dark. Your local time"),
    RowColumn("Highest", lambda f: f"{f.pick.altitude:.0f}° at {clock(f.pick.best)}", lambda f: f.pick.altitude, width=108),
    RowColumn("Size", lambda f: size_text(f.target.size), lambda f: f.target.size, right=True, width=58, tip=lambda _f: "The long way. The full Moon is 30′ across"),
    RowColumn("Best with", lambda f: fi.light_text(f.target), width=186),
    RowColumn("Magnitude", lambda f: "" if f.target.mag is None else f"{f.target.mag:.1f}", lambda f: f.target.mag, right=True, width=84),
)  # fmt: skip


def combo(name: str, items: Any, memory: str, default: Any) -> QComboBox:
    box = QComboBox()
    box.setAccessibleName(name)
    for key, text in items:
        box.addItem(text, key)
    at = box.findData(kit.recall(memory, default))
    box.setCurrentIndex(at if at >= 0 else box.findData(default))
    box.currentIndexChanged.connect(lambda _i: kit.remember(memory, box.currentData()))
    return box


def kept_rig() -> fr.Rig | None:
    try:
        r = fr.Rig(**kit.recall(RIG))
        return r if min(r.width, r.height, r.pixel, r.focal) > 0 else None
    except TypeError:  # nothing kept, or from another version
        return None


class TargetPicker(QWidget):
    def __init__(self, ctx: AppContext, client: Callable[[Callable[[], None]], Client], turn_on: Callable[[], None]):
        super().__init__()
        self.ctx, self._client, self._turn_on = ctx, client, turn_on
        self.night: fi.Night | None = None
        self.own: list[fr.Rig] = []
        self.rig = kept_rig()
        self._chosen = ""
        self._only = ""  # asked for by name from the search
        self._asked = False
        self._latest, self._sky = Latest(self), Latest(self)
        self._picture_of: tuple[str, float] | None = None
        self._build()
        self._soon = QTimer(self, interval=200, singleShot=True)
        self._soon.timeout.connect(self.refresh)
        ctx.settings_changed.connect(self._settings_changed)

    def _build(self) -> None:
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search a name")
        self.search.setAccessibleName("Search by name")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(230)
        self.height_ = combo("Least height above the horizon", HEIGHTS, "targets.height", 30)
        self.hours = combo("For how long", HOURS, "targets.hours", 1.0)
        self.light = combo("Filter", FILTERS, "targets.filter", "")
        self.fit = combo("Size in the picture", FITS, "targets.fit", "")
        self.kinds = kit.ChipRow("Type of object")
        self.kinds.set_chips([("", "All types", None), *((k, k, None) for k in fi.KINDS)], kit.recall("targets.kind", ""))
        self.head = label(role="strong", wrap=True)
        self.camera = label(role="dim", wrap=True)
        self.choose_camera = button("Choose camera", self._choose_camera, "link")
        camera = row(self.choose_camera, self.camera, spacing=theme.S3)
        camera.setStretch(1, 1)
        controls = FlowRow(self.search, self.height_, self.hours, self.light, self.fit)
        top = QWidget()
        top.setLayout(column(self.head, controls, self.kinds, camera,
                             spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S4, theme.S3)))  # fmt: skip
        self.model = RowsModel(COLUMNS)
        self.table = make_table(self.model)
        self.table.setSelectionMode(self.table.SelectionMode.SingleSelection)
        self.table.setAccessibleName("Objects that match, best first")
        for i, c in enumerate(COLUMNS):
            self.table.setColumnWidth(i, c.width)
        self.count = label(role="dim", wrap=True)
        self.credit = label(CREDIT, "faint", wrap=True)
        foot = QWidget()
        foot.setLayout(column(self.count, self.credit, spacing=2, margins=(theme.S4, 6, theme.S4, 6)))
        self.main = QWidget()
        self.main.setLayout(column(top, hline(), self.table, hline(), foot, spacing=0))
        self.main.layout().setStretch(2, 1)
        self.panel = kit.SidePanel(width=420)
        self.panel.add("frame", "Framing", self._build_details())
        self.host = kit.PanelHost(self.main, self.panel, replace_below=900)
        self.place = PlaceForm(self.ctx, "How high something gets depends on where you are.")
        self.place.hide()
        self.setLayout(column(self.host, self.place, spacing=0))
        self.layout().setStretch(0, 1)
        self.search.textChanged.connect(lambda _t: self._soon.start())
        for box in (self.height_, self.hours, self.light, self.fit):
            box.currentIndexChanged.connect(lambda _i: self.refresh())
        self.kinds.chosen.connect(self._kind_chosen)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._row_changed())
        self.table.clicked.connect(lambda _i: self.panel.open("frame"))
        self.table.activated.connect(lambda _i: self.panel.open("frame"))

    def _build_details(self) -> QWidget:
        self.what, self.kind, self.fit_text = label(role="strong", wrap=True), label(role="dim", wrap=True), label(wrap=True)
        self.view = FramingView()
        self.view.changed.connect(self._frame_changed)
        self.turn = QSlider(Qt.Orientation.Horizontal)
        self.turn.setRange(0, 179)
        self.turn.setAccessibleName("Turn the camera")
        self.turn.valueChanged.connect(lambda v: self.view.turn(v) if round(self.view.angle) != v else None)
        self.mosaic = button("Show a mosaic", self._frame, "chip", tip="As many pictures as it takes to cover the object, with 15 % overlap")
        self.mosaic.setCheckable(True)
        self.centre = button("Start again", self._start_again, "quiet", tip="Puts the frame back in the middle, along the object")
        self.copy = button("Copy the place", self._copy, "quiet", tip="Copies the middle of the frame as RA and Dec, for your mount or capture program")
        self.no_camera = label("Choose your camera and telescope to see what fits in the picture.", "dim", wrap=True)
        self.sky_text = label(role="dim", wrap=True)
        self.sky_on = button("Show the sky", self._show_sky, "link")
        self.tools = QWidget()
        self.tools.setLayout(column(row(label("Turn", "dim"), self.turn, spacing=theme.S2), row(self.mosaic, self.centre, self.copy, None, spacing=theme.S2), spacing=theme.S2))
        self.facts, self.why = KeyValues(118), NoteList()
        self.light_text = label(role="dim", wrap=True)
        self.nothing = label("Choose a row to see it with the frame of your camera.", "dim", wrap=True)
        self.details = QWidget()
        self.details.setLayout(column(self.what, self.kind, self.view, self.no_camera, self.fit_text, self.tools, self.sky_text, self.sky_on,
                                      self.facts, self.light_text, self.why, None, spacing=theme.S3))  # fmt: skip
        box = QWidget()
        box.setLayout(column(self.nothing, self.details, spacing=0))
        return box

    # ---- finding -------------------------------------------------------------------------------
    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if not self._asked:
            self.refresh()

    def _settings_changed(self) -> None:
        if self.isVisible():
            self.refresh()
        else:
            self._asked = False

    def _kind_chosen(self, key: str) -> None:
        kit.remember("targets.kind", key)
        self.refresh()

    def find(self, name: str) -> None:
        """Show one object, whatever was chosen in the boxes before."""
        self._only = name
        for box in (self.height_, self.hours, self.light, self.fit):
            box.setCurrentIndex(0)
        if self.kinds.key:
            self.kinds.go_to("")
        self.search.setText(name)
        self.refresh()

    def wanted(self) -> fi.Wanted:
        return fi.Wanted(float(self.height_.currentData()), float(self.hours.currentData()), frozenset({self.kinds.key} if self.kinds.key else ()),
                         self.light.currentData(), self.fit.currentData(), self.search.text())  # fmt: skip

    def refresh(self) -> None:
        self._asked = True
        if self.night is None:
            self.head.setText("Looking at tonight's sky")
        find, store, w, rig, now, own = site_of(self.ctx), self.ctx.store, self.wanted(), self.rig, now_jd(), self.own

        def work(wanted: Callable[[], bool]) -> tuple[list[fr.Rig], fi.Night | None]:
            mine = own or fr.rigs_of(e for d in store.datasets() for e in store.exposures(d.id))
            site = find()
            return mine, None if site is None else fi.search(now, site, w, rig or (mine[0] if mine else None), wanted)

        def failed(exc: Exception) -> None:
            self.head.setText("Tonight could not be worked out. " + (str(exc) if isinstance(exc, JbvbsError) else "The log file has the details."))

        self._latest.run(work, lambda got: self._have(*got), failed)

    def _have(self, own: list[fr.Rig], night: fi.Night | None) -> None:
        self.own, self.night = own, night
        if self.rig is None and own:
            self.rig = own[0]
        self.place.setVisible(night is None)
        self.host.setVisible(night is not None)
        if night is None:
            return
        if night.begin is None or night.end is None:
            self.head.setText("It does not get dark enough for deep-sky pictures tonight.")
        else:
            self.head.setText(f"{'Deep twilight' if night.twilight else 'Dark'} from {clock(night.begin)} to {clock(night.end)}. The Moon is {night.lit * 100:.0f} % lit.")
        r = self.rig
        self.camera.setText("No camera chosen yet, so nothing can be said about what fits." if r is None else f"{'From your photos: ' if r in own else ''}{r.camera}, {r.focal:.0f} mm. One picture covers {field_text(r)}.")
        self.camera.setToolTip(self.camera.text())
        self.choose_camera.setText("Choose camera" if r is None else "Change")
        self.fit.setEnabled(r is not None)
        self.model.set_rows(night.found)
        n = len(night.found)
        text = f"{n} {'object matches' if n == 1 else 'objects match'}." if n else "Nothing matches tonight. Try a lower height, a shorter time or another type."
        if night.hidden:
            text += f" {night.hidden} more {'does' if night.hidden == 1 else 'do'} not get that high for long enough in the dark."
        self.count.setText(text)
        if self._only and night.found:
            self._chosen = next((f.title for f in night.found if f.target.name == self._only), self._chosen)
            self.panel.open("frame")
        self._only = ""
        at = next((i for i, f in enumerate(self.model.rows) if f.title == self._chosen), None)
        if at is None:
            self.table.clearSelection()
        else:
            self.table.selectRow(at)
        self._show_details()

    # ---- one of them ---------------------------------------------------------------------------
    def selected(self) -> fi.Found | None:
        rows = self.table.selectionModel().selectedRows()
        return self.model.rows[rows[0].row()] if rows else None

    def _row_changed(self) -> None:
        f = self.selected()
        if f is not None and f.title != self._chosen:
            self._chosen = f.title
            self.mosaic.setChecked(False)
            self.view.reset(fr.along(f.target.angle, self.rig) if self.rig else 0.0)
        self._show_details()

    def _show_details(self) -> None:
        f = self.selected()
        self.nothing.setVisible(f is None)
        self.details.setVisible(f is not None)
        if f is None:
            return
        self.what.setText(f.title)
        self.kind.setText(f"{f.kind}. {f.pick.verdict} tonight.")
        self.why.set_texts([r for r in f.pick.reasons if "your field" not in r])
        self.light_text.setText(LIGHT[fi.glows(f.target)])
        self._frame()

    def _frame(self) -> None:
        f, r = self.selected(), self.rig
        for w in (self.view, self.tools, self.fit_text):
            w.setVisible(r is not None)
        self.no_camera.setVisible(r is None)
        self.sky_text.hide()
        self.sky_on.hide()
        if f is None or r is None:
            self._frame_changed()
            return
        t = f.target
        self.fit_text.setText(fr.words(t.size, t.width, r))
        a, b = fr.panels(t.size or 0, t.width or t.size or 0, r)
        can = 1 < a * b and max(a, b) <= fr.MOST_PANELS
        self.mosaic.setVisible(can)
        tiles = (a, b) if can and self.mosaic.isChecked() else (1, 1)
        degrees = view_degrees(t.size, t.width, r, tiles)
        self.view.show_object(t.size, t.width, r, tiles, degrees)
        self._frame_changed()
        self._fetch(t, degrees)

    def _frame_changed(self) -> None:
        f = self.selected()
        if f is None:
            return
        if self.turn.value() != round(self.view.angle):
            self.turn.setValue(round(self.view.angle) % 180)
        facts = [("When", f"{clock(f.pick.begin)} to {clock(f.pick.end)}"), ("Highest", f"{f.pick.altitude:.0f}° at {clock(f.pick.best)}"),
                 ("Best with", fi.light_text(f.target)), ("Size", size_text(f.target.size) or "Not known")]  # fmt: skip
        if self.rig is not None:
            ra, dec = self.middle(f.target)
            facts += [("Middle of frame", f"{fmt.ra(ra)}\n{fmt.dec(dec)}"), ("Camera angle", f"{self.view.angle:.0f}° from north to east"), ("Sharpness", f"{self.rig.scale:.2f}″ per pixel")]
        self.facts.set_rows(facts)

    def middle(self, t: tn.Target) -> tuple[float, float]:
        return fr.moved(t.ra, t.dec, self.view.east, self.view.north)

    def _start_again(self) -> None:
        if (f := self.selected()) is not None and self.rig is not None:
            self.view.reset(fr.along(f.target.angle, self.rig))

    def _copy(self) -> None:
        f = self.selected()
        if f is not None:
            ra, dec = self.middle(f.target)
            QGuiApplication.clipboard().setText(f"{fmt.ra(ra)} {fmt.dec(dec)}")
            self.copy.setText("Copied")
            QTimer.singleShot(1500, self.copy, lambda: self.copy.setText("Copy the place"))

    # ---- the sky behind it ---------------------------------------------------------------------
    def _show_sky(self) -> None:
        if self.ctx.settings.online_enabled:
            self._picture_of = None
            self._frame()
        else:
            self._turn_on()  # asks first; the changed setting comes back here

    def _fetch(self, t: tn.Target, degrees: float) -> None:
        key = (t.name, degrees)
        if self._picture_of == key:
            self.sky_text.setVisible(not self.view.picture.isNull())
            self.sky_text.setText(survey.CREDIT)
            return
        self.view.set_picture(None)
        online = self.ctx.settings.online_enabled

        def work(wanted: Callable[[], bool]) -> bytes:
            def check() -> None:
                if not wanted():
                    raise Cancelled

            return survey.colour(self._client(check), t.ra, t.dec, degrees)

        def have(body: bytes) -> None:
            self._picture_of = key
            self.view.set_picture(body)
            self.sky_text.setText(survey.CREDIT)
            self.sky_text.show()
            self.sky_on.hide()

        def failed(exc: Exception) -> None:
            if isinstance(exc, Cancelled):
                return
            self.sky_text.setText(WHAT_IS_SENT if not online else "The picture of the sky could not be fetched. The dashed shape is its size in the catalogue.")
            self.sky_on.setText("Show the sky" if not online else "Try again")
            self.sky_text.show()
            self.sky_on.show()

        if online:
            self.sky_text.setText("Fetching a picture of the sky")
            self.sky_text.show()
        self._sky.run(work, have, failed)

    # ---- the camera ----------------------------------------------------------------------------
    def _choose_camera(self) -> None:
        d = CameraDialog(self, self.own, self.rig)
        if d.exec():
            self.set_rig(d.rig())

    def set_rig(self, rig: fr.Rig) -> None:
        self.rig = rig
        # The newest set-up of the user's own photos is followed, so it is not kept.
        kit.remember(RIG, None if self.own and rig == self.own[0] else asdict(rig))
        self.refresh()

    def leave(self) -> None:
        self.panel.close_panel()
