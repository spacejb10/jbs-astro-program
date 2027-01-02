"""Deep Sky page: open a finished picture, see every catalogued galaxy in it, and click anything to learn what it is."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import QFileDialog, QFrame, QMenu, QSplitter, QWidget

from ..catalogues import deepsky as ds
from ..catalogues import distance as dist
from ..core.models import Provenance
from . import exports, kit, theme
from .background import run
from .choices import Choice, Segments
from .context import AppContext
from .deep_sky_scene import KIND_NAMES, REACH, DeepScene, crop_side
from .deep_sky_state import RECENT, DeepSky
from .deep_sky_wall import (
    ALL,
    FILTERS,
    FURTHEST,
    NOT_KNOWN,
    SEEN,
    SORTS,
    Wall,
    export_png,
    first_up,
    mag_text,
    pick,
    sort_targets,
)
from .messier import AddDialog, MessierView, add_from
from .page import Page
from .place import turn_on_lookups
from .registry import PageEntry
from .target_picker import TargetPicker
from .widgets import ElidedLabel, KeyValues, button, column, inform, label, row, tool

FILES = (
    "Pictures (*.fit *.fits *.fts *.fit.gz *.fits.gz *.fits.fz *.xisf *.tif *.tiff *.png *.jpg *.jpeg "
    "*.cr2 *.cr3 *.nef *.nrw *.arw *.dng *.pef *.orf *.rw2 *.raf);;All files (*)"
)
KINDS = "deepsky.kinds"
IMAGE, TARGETS, MESSIER = "image", "targets", "messier"
VIEWS = ((IMAGE, "My image"), (TARGETS, "Pick a target"), (MESSIER, "Messier"))
WIDE = 980  # from here on the filters fit beside the sorting
WHAT_IS_SENT = (
    "Online lookups are switched off in Settings, so the catalogues cannot be asked what is in this image, or how far away it is."
)
CONSENT = (
    "Galaxy catalogues are far too large to come with the application, so they are asked over the internet.\n\n"
    "What is sent: the place in the sky at the centre of your image, how wide its field is, and later the place of a star you click. "
    "For Then and now, the centre and width go to the archive of the old sky survey as well. "
    "Under Pick a target, the place of the object you choose, to show a picture of the sky there. "
    "Your image, its file name, your name and your observing site are never sent.\n\n"
    "The answers are saved, so the same image also works without internet afterwards. This is the setting “Allow online lookups”, "
    "which the other pages use too. You can switch it off again in Settings."
)


def details(t: ds.Thing, furthest: bool = False) -> list[tuple[str, str]]:
    """The rows of the side panel."""
    from ..imaging.visible import WORDS

    far = t.distance is not None and t.distance.far
    rows = [("What it is", t.what or NOT_KNOWN), ("Distance", first_up(dist.distance_text(t.distance)) + (" (light travel time)" if far else "")),
            ("Real size", star_width(t) if t.width_ly is not None else dist.size_text(t.real_size)),
            ("Its light left", dist.left_text(t.distance)), ("Brightness", NOT_KNOWN if t.mag is None else f"Magnitude {mag_text(t)}")]  # fmt: skip
    if t.kind != ds.STAR and not t.gaia:
        rows.append(("Size in the sky", NOT_KNOWN if t.size is None else angle_text(t.size)))
    if t.kind in (ds.GALAXY, ds.QUASAR):
        rows.append(("In this image", WORDS[t.seen] + (". The furthest galaxy that is." if furthest else "")))
    if t.names:
        rows.append(("Also called", ", ".join(t.names[:6])))
    return rows


def star_width(t: ds.Thing) -> str:
    suns = (t.width_ly or 0) / ds.SUN_WIDTH_LY
    return f"About {float(f'{suns:.2g}'):g} times as wide as the Sun"


def angle_text(arcmin: float) -> str:
    if arcmin >= 60:
        return f"{arcmin / 60:.1f}°"
    return f"{arcmin:.1f}′ (arcminutes)" if arcmin >= 1 else f"{arcmin * 60:.0f}″ (arcseconds)"


def explained(t: ds.Thing) -> str:
    """How the distance was worked out."""
    if t.distance is None:
        return t.no_distance
    parts = [t.distance.how, dist.error_text(t.distance)]
    if t.distance.far:
        parts.append(dist.ASSUMPTIONS)
    return " ".join(p for p in parts if p)


def _apart(degrees: float) -> str:
    return f"{degrees:.0f} degrees" if degrees >= 10 else f"{degrees:.1f} degrees" if degrees >= 1 else f"{max(1, round(degrees * 60))} arcminutes"


class DeepSkyPage(Page):
    def __init__(self, ctx: AppContext, entry: PageEntry):
        super().__init__(ctx, entry)
        self.state = DeepSky.of(ctx)
        kept = kit.recall(KINDS, [ds.GALAXY, ds.NEBULA, ds.CLUSTER])
        self.kinds = {k for k in kept if k in ds.KINDS} if isinstance(kept, list) else {ds.GALAXY}
        self.targets: list[ds.Thing] = []
        self.furthest: ds.Thing | None = None
        self._dismissed: set[str] = set()
        self._note = ""
        self._build_top()
        self._build_picture()
        self._build_wall()
        self._build_details()
        self.message = kit.Banner()
        self.message.dismissed.connect(self._banner_closed)
        self.offer = kit.Banner()
        self.offer.dismissed.connect(self._offer_closed)
        self._offered: Any = None  # the image whose offer was closed
        self._inside: tuple[Any, list[Any]] = (None, [])
        self.split = QSplitter(Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.scene)
        self.split.addWidget(self.lower)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([300, 285])
        self.saved = exports.SavedNote()
        self.saved.hide()
        main = QWidget()
        main.setLayout(column(self.message, self.offer, self.split, self.saved, spacing=0))
        main.layout().setStretch(2, 1)
        self.host = kit.PanelHost(main, self.panel, replace_below=700)
        self.picker = TargetPicker(ctx, self.state.client, self._turn_on)
        self.picker.hide()
        self.messier = MessierView(ctx, self.state)
        self.messier.framing.connect(self._frame_it)
        self.messier.changed.connect(self._say_messier)
        self.messier.hide()
        self.body.addWidget(self.host, 1)
        self.body.addWidget(self.picker, 1)
        self.body.addWidget(self.messier, 1)
        self.setAcceptDrops(True)
        QShortcut(QKeySequence("Ctrl+O"), self, self.choose_file, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.state.opened.connect(self._opened)
        self.state.changed.connect(self._changed)
        ctx.settings_changed.connect(self._settings_changed)
        self._online = ctx.settings.online_enabled
        self._opened()

    # ---- construction --------------------------------------------------------------------------
    def _build_top(self) -> None:
        self.view = Choice("Deep Sky", VIEWS)
        self.view.changed.connect(self._view_changed)
        self.view_buttons = Segments(self.view)
        self.view_buttons.setMinimumWidth(self.view_buttons.sizeHint().width())
        self.open_button = button("Open image", self.choose_file, "quiet", "folder", "Open your stacked or processed image: FITS, XISF, TIFF, PNG or JPEG (Ctrl+O)")
        self.open_button.setAccessibleName("Open image")  # also where there is only room for its icon
        self.file_name = ElidedLabel()
        self.file_name.setProperty("role", "dim")
        self.labels = kit.menu_button("Labels", icon="tag", kind="quiet", tip="Which kinds of object are marked and named")
        self.labels.setAccessibleName("Labels")
        menu: QMenu = self.labels.menu()
        self.kind_actions = {}
        for k, text in KIND_NAMES.items():
            a = menu.addAction(text)
            a.setCheckable(True)
            a.setChecked(k in self.kinds)
            a.toggled.connect(lambda on, k=k: self._show_kind(k, on))
            self.kind_actions[k] = a
        self.zoom_out = tool("zoom-out", "Zoom out", lambda: self.scene.zoom_by(0.8))
        self.zoom_in = tool("zoom-in", "Zoom in", lambda: self.scene.zoom_by(1.25))
        self.zoom_fit = tool("fit", "Show the whole image", lambda: self.scene.fit())
        self.export = button("Export PNG", self._export, "quiet", "export", "Save the image with its labels and the targets shown below it as one picture")
        self.then = button("Then and now", self.show_then_now, "quiet", "blink", "Compare your image with a photo of the same place from the 1950s")
        self.fly = button("Fly through", self.show_flight, "quiet", "play", "Fly into your image, past its stars at their real distances, and save it as a video")
        self.dark = button("Dark hours", self.show_dark_hours, "quiet", "moon", "A calendar of the hours that are dark and free of the Moon")
        self.more = kit.more_button()
        self.more.menu().aboutToShow.connect(self._fill_more)
        self.image_tools = (self.open_button, self.file_name, self.labels, self.zoom_out, self.zoom_fit, self.zoom_in, self.export, self.then, self.fly, self.dark)
        self.tool_row.addWidget(self.view_buttons)
        for w in self.image_tools:
            self.tool_row.addWidget(w)
        self.gap = QWidget()  # keeps the last button at the right where the others are not shown
        self.gap.hide()
        self.tool_row.addWidget(self.gap, 1)
        self.tool_row.addWidget(self.more)
        self.tool_row.setStretch(2, 1)
        self.file_name.setMinimumWidth(40)

    def _build_picture(self) -> None:
        self.scene = DeepScene()
        self.scene.clicked.connect(self._clicked)
        self.badge = button("", self._show_furthest, "quiet", "flag", "The furthest galaxy that was really found in this image, not only in a catalogue")
        self.badge_frame = QFrame(self.scene)
        self.badge_frame.setProperty("surface", "float")
        self.badge_frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.badge_frame.setLayout(row(self.badge, margins=(2, 2, 2, 2)))
        self.badge_frame.hide()
        self.progress = QFrame(self.scene)
        self.progress.setProperty("surface", "float")
        self.progress.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.progress_text = label()
        self.progress.setLayout(row(self.progress_text, margins=(theme.S3, theme.S1, theme.S3, theme.S1)))
        self.progress.hide()
        self.scene.installEventFilter(self)

    def _build_wall(self) -> None:
        self.wall = Wall()
        self.wall.picked.connect(self.jump_to)
        self.filter = kit.ChipRow("Kind of target")
        self.filter.set_chips([(ALL, "All targets", None)])
        self.filter.chosen.connect(self._fill_wall)
        self.filter_menu = kit.menu_button("All targets", kind="quiet", tip="Which kind of target is shown below")  # where the buttons have no room
        self.filter_menu.menu().aboutToShow.connect(self._fill_filter_menu)
        self.sort = Choice("Sort by", SORTS, "deepsky.sort")
        self.sort.changed.connect(self._fill_wall)
        self.sort_buttons = Segments(self.sort)
        for key, tip in (("distance", "Furthest first"), ("size", "Those that look largest in the image first"), ("brightness", "Brightest first")):
            self.sort_buttons.buttons[key].setToolTip(tip)
        self.reverse = tool("chevron-down", "Turn the order round")
        self.reverse.setCheckable(True)
        self.reverse.toggled.connect(lambda _on: self._fill_wall())
        self.none = label(role="dim", wrap=True)
        self.lower = QWidget()
        head = row(self.filter, self.filter_menu, None, label("Sort by", "faint"), self.sort_buttons, self.reverse, margins=(theme.S4, theme.S2, theme.S3, theme.S1))
        self.none.setContentsMargins(theme.S4, theme.S1, theme.S4, theme.S3)
        self.lower.setLayout(column(head, self.none, self.wall, spacing=0))
        head.setStretch(0, 1)
        head.setStretch(2, 0)  # the gap only takes what the buttons leave
        self.lower.installEventFilter(self)
        self.lower.layout().setStretch(2, 1)
        self.lower.layout().addStretch()

    def _build_details(self) -> None:
        self.panel = kit.SidePanel()
        box = QWidget()
        self.name = label(role="title", wrap=True, selectable=True)
        self.facts = KeyValues(104)
        self.how_title = label("How the distance was worked out", "heading")
        self.how = label(role="dim", wrap=True, selectable=True)
        self.credit = label(role="faint", wrap=True)
        self.state_text = label(role="dim", wrap=True)
        box.setLayout(column(self.name, kit.origin_tag(Provenance.CATALOGUE), self.state_text, self.facts, self.how_title, self.how, self.credit, spacing=theme.S3))
        self.panel.add("object", "Object", box)
        self.panel.changed.connect(self._panel_changed)

    # ---- the two parts of the page ---------------------------------------------------------------
    def activate(self, view: str | None = None, find: str = "", **_: Any) -> None:
        if view in dict(VIEWS):
            self.view.pick(view)
        if find:
            self.picker.find(find)

    def _view_changed(self) -> None:
        """An image of the user, the choice of a target, or the collection. The image stays open meanwhile."""
        image = self.view.key == IMAGE
        self.host.setVisible(image)
        self.picker.setVisible(self.view.key == TARGETS)
        self.messier.setVisible(self.view.key == MESSIER)
        self.gap.setVisible(not image)
        for w in self.image_tools:
            w.setVisible(image)
        self.fit_tools()
        self.ctx.about_changed.emit()
        if not image:
            self.show_content()
        elif self.state.now is None:
            self._opened()

    # ---- opening -------------------------------------------------------------------------------
    def choose_file(self) -> None:
        recent = kit.recall(RECENT, [])
        start = str(Path(recent[0]).parent) if recent else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Open an image of the sky", start, FILES)
        if path:
            self.open(path)

    def open(self, path: str) -> None:
        self._dismissed.clear()
        self.saved.hide()
        self.view.pick(IMAGE)
        self.state.open(path)

    def fit_tools(self) -> None:
        """What has no room in the top row is still in the menu, and the mouse wheel zooms."""
        shown = self.view.key == IMAGE
        self.squeeze(
            lambda on: self.dark.setVisible(shown and not on),
            lambda on: [b.setVisible(shown and not on) for b in (self.zoom_out, self.zoom_fit, self.zoom_in)],
            lambda on: self.fly.setVisible(shown and not on),
            lambda on: self.then.setVisible(shown and not on),
            lambda on: self.export.setVisible(shown and not on),
            lambda on: self.labels.setText("" if on else "Labels"),
            lambda on: self.open_button.setText("" if on else "Open image"),
        )

    def show_dark_hours(self) -> None:
        from .dark_calendar import DarkDialog

        DarkDialog(self, self.ctx, kit.recall("planets.system", "local")).exec()

    def show_then_now(self) -> None:
        from .then_now import ThenNowDialog

        if self.state.now is not None and self.state.now.picture.wcs is not None:
            ThenNowDialog(self, self.state, self._turn_on).exec()

    def show_flight(self) -> None:
        from .flight import FlightDialog

        if self.state.now is not None and self.state.now.picture.wcs is not None:
            FlightDialog(self, self.state, self._turn_on).exec()

    def _fill_more(self) -> None:
        menu = self.more.menu()
        menu.clear()
        items: list[Any] = []
        recent = [r for r in kit.recall(RECENT, []) if isinstance(r, str)]
        if recent:
            items += ["Opened before", *((Path(r).name, lambda r=r: self.open(r)) for r in recent), None]
        o = self.state.now
        if o is not None and o.picture.wcs is not None and not self.state.busy:
            if self.messier_inside():
                items.append(("Add to the Messier collection", self._add_messier))
            items += [("Then and now", self.show_then_now), ("Fly through", self.show_flight), ("Ask the catalogues again", self._ask_again)]
        if self.export.isEnabled():
            items.append(("Export PNG", self._export))
        items += [("Dark hours", self.show_dark_hours), ("About this page", self._about)]
        kit.fill_menu(menu, items)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        from ..ingest.pictures import is_picture_name

        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile() and is_picture_name(urls[0].toLocalFile()):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        event.acceptProposedAction()
        self.open(event.mimeData().urls()[0].toLocalFile())

    def _opened(self) -> None:
        s, o = self.state, self.state.now
        self.ctx.about_changed.emit()
        self.file_name.setText(s.name)
        if o is None:
            self.scene.clear_image()
            self.scene.show_things(None, [], self.kinds)
            self.wall.cards.set_things([], None)
            self.wall.cards.set_source(None)
            self.panel.close_panel()
            self._tools(False)
            if self.view.key != IMAGE:
                return
            if s.busy:
                self.show_loading(s.busy)
            else:
                title = "The image could not be opened" if s.problem else "See what is in your images"
                self.show_empty(title, s.problem or (
                    "Open your stacked and processed image: FITS, XISF, TIFF, PNG or JPEG. You do not need the single exposures. Every catalogued galaxy, nebula and star cluster in it is marked and cut out, with its "
                    "distance and brightness.\n\nThe file is only read, never changed. Images opened here stay apart from the exposures in "
                    "Variables & Transits and are never used to measure changes in brightness."), ("Open image", self.choose_file), ("Pick a target", lambda: self.view.pick(TARGETS)), ("Messier collection", lambda: self.view.pick(MESSIER)))  # fmt: skip
            return
        self.show_content()
        self._tools(True)
        self.wall.cards.set_source(o)
        p = o.picture
        self.file_name.setText(f"{s.name}  ({'processed image' if p.white is not None else 'stack' if p.is_stack else 'single exposure'})")
        self.scene.set_color(True)
        self.scene.set_image(p.raw, p.bayer, o.display, keep_view=False)
        self.scene.fit()
        self._changed()
        if s.chosen is not None:
            self._select(s.chosen)

    @property
    def explained(self) -> bool:
        """The line about this page is about opening an image, so it goes once that is done or something else is shown."""
        return self.view.key != IMAGE or self.state.now is not None

    def _tools(self, on: bool) -> None:
        for w in (self.labels, self.zoom_in, self.zoom_out, self.zoom_fit):
            w.setEnabled(on)
        self.then.setEnabled(on and self.state.now is not None and self.state.now.picture.wcs is not None)
        self.fly.setEnabled(self.then.isEnabled())
        self.export.setEnabled(on and self.state.now is not None and self.state.now.picture.wcs is not None and bool(self.state.now.found.things))

    # ---- what is known -------------------------------------------------------------------------
    def _changed(self) -> None:
        o = self.state.now
        if o is None:
            return
        self.progress_text.setText(self.state.busy)
        self.progress.setVisible(bool(self.state.busy))
        self.furthest = ds.furthest_seen(o.found.things, "seen")
        self.scene.show_things(o.picture, o.found.things, self.kinds)
        if self.furthest is not None:
            self.badge.setText(f"{FURTHEST}: {self.furthest.name}, {dist.distance_text(self.furthest.distance)}")
        self.badge_frame.setVisible(self.furthest is not None)
        for k, a in self.kind_actions.items():
            n = sum(t.kind == k for t in o.found.things)
            a.setText(f"{KIND_NAMES[k]} ({n:,})" if n else KIND_NAMES[k])
        self._place_floats()
        counts = {key: len(pick(o.found.things, key)) for key, _ in FILTERS}
        self.filter.set_chips([(key, text, counts[key]) for key, text in FILTERS
                               if key == ALL or counts[key] or (key == SEEN and counts[ds.GALAXY])])  # fmt: skip
        self._fill_wall()
        self._say()
        self._say_messier()
        self._tools(True)
        if self.state.chosen is not None and self.panel.open_key:
            self._select(self.state.chosen)

    def _fill_wall(self, _key: object = None) -> None:
        o = self.state.now
        if o is None:
            return
        self.targets = sort_targets(pick(o.found.things, self.filter.key), self.sort.key, self.reverse.isChecked())
        self.wall.cards.set_things(self.targets, self.furthest)
        n = len(self.targets)
        self.filter_menu.setText(f"{dict(FILTERS)[self.filter.key]}  {n:,}")
        self.wall.setVisible(bool(n))
        self.none.setVisible(not n)
        if not n:
            self.none.setText(self._why_empty(o))
        self.wall.show_chosen(self.state.chosen)

    def _why_empty(self, o: Any) -> str:
        if o.picture.wcs is None:
            return "The targets can be found once the position of the image in the sky is known."
        if self.state.busy:
            return "The catalogues are being asked. The targets appear here as soon as they are known."
        if self.filter.key == SEEN:
            return "None of the catalogued galaxies can be made out in this image. A deeper image, such as a stack, may show some."
        if o.found.galaxies_known:
            return f"{' and '.join(s.name for s in ds.GALAXY_SOURCES if s.name in o.found.answered)} list no galaxy in this image, and no other catalogue that answered lists a nebula, cluster or quasar."
        return "The targets in this image have not been looked up yet." if self.state.online else "Turn on lookups to see every galaxy, nebula and cluster in this image."

    def _say(self) -> None:
        """At most one message, the most important one."""
        s, o = self.state, self.state.now
        assert o is not None
        f = o.found
        if s.busy and not s.solve_problem:
            self.message.hide()
        elif o.picture.wcs is None:
            self._say_no_position(o)
        elif o.picture.doubtful and "doubtful" not in self._dismissed:
            self._banner("doubtful", "warn", "The stars in this image do not stand where the position in the file says, and the right position could not be "
                         "found. The names and marks are probably wrong.")  # fmt: skip
        elif o.picture.moved and "moved" not in self._dismissed:
            self._banner("moved", "info", f"The position written in this file was wrong by {_apart(o.picture.moved)}: the stars do not fit it. It was worked out "
                         "from the stars instead. The file is not changed.")  # fmt: skip
        elif s.lookup_problem:
            self._banner("lookup", "error", s.lookup_problem, ("Try again", s.look_up))
        elif not s.looked_up:
            self.message.hide()
        elif not s.online and not f.finished_well:
            text = WHAT_IS_SENT if not f.galaxies_known else (
                "Showing saved answers. Online lookups are switched off, so the catalogues that did not answer earlier cannot be asked again.")  # fmt: skip
            self._banner("offline", "info", text, ("Turn on lookups", self._turn_on), closable=f.galaxies_known)
        elif not f.galaxies_known:
            self._banner("none", "warn", "The galaxy catalogues did not answer, so nothing can be said about galaxies in this image. "
                         "That is a problem of those services or of your internet connection.", ("Try again", s.look_up))  # fmt: skip
        elif missing := list(f.problems):
            galaxy = [n for n in missing if n in [x.name for x in (*ds.GALAXY_SOURCES, ds.FLOWS, ds.SDSS, ds.SDSS_COLOURS)]]
            effect = "some galaxies or distances may be missing" if galaxy else "some details, such as distances of nebulae, may be missing"
            names = missing[0] if len(missing) == 1 else f"{', '.join(missing[:-1])} and {missing[-1]}"
            self._banner("some", "info", f"{names} did not answer, so {effect}. The other catalogues did.", ("Try again", s.look_up))
        elif f.cut and any(x.name in f.cut for x in ds.GALAXY_SOURCES):
            self._banner("cut", "info", "This field holds more galaxies than are fetched at once, so not all of them are shown.")
        elif f.stale and s.online:
            self._banner("stale", "info", "Some catalogues did not answer, so their earlier saved answers are shown.", ("Try again", s.look_up))
        elif self._note:
            self._banner("note", "info", self._note)
        else:
            self.message.hide()

    # ---- the Messier collection ------------------------------------------------------------------
    def messier_inside(self) -> list[Any]:
        """The Messier objects in the open image, once the stars have confirmed where it points."""
        from ..planning import messier as ms

        s, o = self.state, self.state.now
        if o is None or o.picture.wcs is None or o.picture.doubtful or not (s.looked_up or s.lookup_problem):
            return []
        if self._inside[0] is not o.picture:
            self._inside = (o.picture, ms.inside(o.picture))
        return self._inside[1]

    def _say_messier(self) -> None:
        from ..planning import messier as ms

        found = self.messier_inside()
        new = [f for f in found if ms.number(f[0]) not in self.messier.have]
        if not new or self._offered is self._inside[0]:
            self.offer.hide()
            return
        names = [f[0].title if len(new) < 3 else f[0].name for f in new]
        several = len(new) > 1
        text = f"{' and '.join((', '.join(names[:-1]), names[-1])) if several else names[0]} {'are' if several else 'is'} in this image and not in your Messier collection yet."
        actions: list[Any] = [("Add them" if several else "Add it", lambda: self._add(new))]
        if len(found) > 1:
            actions.append(("Choose", self._add_messier))
        self.offer.show_message("info", text, *actions)

    def _offer_closed(self) -> None:
        self._offered = self._inside[0]

    def _add_messier(self) -> None:
        d = AddDialog(self, self.messier_inside(), self.messier.have)
        if d.exec():
            self._add(d.chosen())

    def _add(self, chosen: list[Any]) -> None:
        o = self.state.now
        if o is None or not chosen:
            return
        self.offer.show_message("info", "Adding to your Messier collection", closable=False)

        def done(n: int) -> None:
            self.messier.reload()
            self._offered = self._inside[0]
            self.offer.show_message("info", f"Added. Your Messier collection now has {len(self.messier.have)} of 110." if n == 1 else
                                    f"Added {n}. Your Messier collection now has {len(self.messier.have)} of 110.",
                                    ("Show it", lambda: self.view.pick(MESSIER)))  # fmt: skip

        def failed(exc: Exception) -> None:
            self.messier.reload()  # some may have been stored
            self.offer.show_message("error", f"Not everything could be added. {exc}", ("Try again", lambda: self._add(chosen)))

        run(self, lambda: add_from(o, chosen), done, failed)

    def _frame_it(self, name: str) -> None:
        self.picker.search.setText(name)
        self.view.pick(TARGETS)

    def _say_no_position(self, o: Any) -> None:
        from ..catalogues import solver
        from ..ingest import pictures, platesolve

        why = o.picture.note or pictures.NO_POSITION
        if self.state.solve_problem:
            self._banner("solve", "warn", f"The position could not be found. {self.state.solve_problem}\n\n{pictures.BY_HAND}",
                         ("Try again", self.state.solve))  # fmt: skip
        elif o.picture.exposure.ra_deg is not None or solver.scale_of(o.picture.exposure) is not None or platesolve.find_astap(self.ctx.settings) is not None:
            self._banner("position", "info", f"{why} It can be worked out from the pattern of the stars. The file is not changed.",
                         ("Find the position", self.state.solve))  # fmt: skip
        else:
            self._banner("position", "info", f"{why} It does not even say roughly where, which the built-in star matching needs. The free program ASTAP "
                         "can search the whole sky, but it was not found on this computer. Install it with one of its star databases, then open "
                         f"the image again.\n\n{pictures.BY_HAND}",
                         ("Get ASTAP", lambda: QDesktopServices.openUrl(QUrl(platesolve.HOME_PAGE))))  # fmt: skip

    def _banner(self, key: str, kind: str, text: str, *actions: Any, closable: bool = True) -> None:
        if key in self._dismissed:
            self.message.hide()
            return
        self._showing = key
        self.message.show_message(kind, text, *actions, closable=closable)

    def _banner_closed(self) -> None:
        self._dismissed.add(self._showing)

    def _ask_again(self) -> None:
        self._dismissed.clear()
        if self.state.online:
            self.state.look_up()
        else:
            self._turn_on()

    def _turn_on(self) -> None:
        turn_on_lookups(self, self.ctx, CONSENT)  # which also starts the lookup, see below

    def _settings_changed(self) -> None:
        if self._online == self.ctx.settings.online_enabled:
            return
        self._online = self.ctx.settings.online_enabled
        self._dismissed.clear()
        if self.state.now is not None:
            if self._online:
                self.state.look_up()
            self._changed()

    # ---- labels --------------------------------------------------------------------------------
    def _show_kind(self, kind: str, on: bool) -> None:
        (self.kinds.add if on else self.kinds.discard)(kind)
        kit.remember(KINDS, [k for k in ds.KINDS if k in self.kinds])
        if self.state.now is not None:
            self.scene.show_things(self.state.now.picture, self.state.now.found.things, self.kinds)

    def eventFilter(self, watched: Any, event: Any) -> bool:
        if watched is self.scene and event.type() == QEvent.Type.Resize:
            self._place_floats()
        if watched is self.lower and event.type() == QEvent.Type.Resize:
            self._arrange_filter()
        return False

    def _arrange_filter(self) -> None:
        wide = self.lower.width() >= WIDE
        self.filter.setVisible(wide)
        self.filter_menu.setVisible(not wide)

    def _fill_filter_menu(self) -> None:
        def choose(key: str) -> None:
            self.filter.select(key)
            self._fill_wall()

        self.filter_menu.menu().clear()
        for key, b in self.filter._chips.items():
            a = self.filter_menu.menu().addAction(b.text())
            a.setCheckable(True)
            a.setChecked(key == self.filter.key)
            a.triggered.connect(lambda _on=False, key=key: choose(key))

    def _place_floats(self) -> None:
        for frame, bottom in ((self.badge_frame, False), (self.progress, True)):
            frame.adjustSize()
            frame.resize(min(frame.sizeHint().width(), max(60, self.scene.width() - 2 * theme.S3)), frame.sizeHint().height())
            frame.move(theme.S3, self.scene.height() - frame.height() - theme.S3 if bottom else theme.S3)
            frame.raise_()

    # ---- one object ----------------------------------------------------------------------------
    def _clicked(self, x: float, y: float) -> None:
        o = self.state.now
        if o is None or o.picture.wcs is None:
            return
        t = self.scene.thing_at(x, y)
        if t is not None:
            self.choose(t)
            return
        self.state.choose(None)
        self.scene.choose(None)
        self.wall.show_chosen(None)
        self._describe(None, "Asking the star catalogue about this place.")
        self.panel.open("object")

        def answer(found: ds.Thing | None, problem: str) -> None:
            if self.state.chosen is not None:
                return  # something else was clicked meanwhile
            if found is not None:
                self.choose(found)
            else:
                self._describe(None, problem or "No catalogue that was asked lists anything at this place.")

        self.state.look_at(x, y, REACH / self.scene.scale_now(), answer)

    def choose(self, t: ds.Thing) -> None:
        def done(problem: str) -> None:
            if self.state.chosen is t:
                self._describe(t, problem)
                self.wall.viewport().update()  # its card can now say more

        self.panel.open("object")
        self._select(t, "Asking for its distance and size." if t.gaia else "")
        self.state.choose(t, done)

    def _select(self, t: ds.Thing, note: str = "") -> None:
        self.state.chosen = t
        self.scene.choose(t)
        self.wall.show_chosen(t)
        self._describe(t, note)
        if not self.panel.open_key:
            self.panel.open("object")

    def jump_to(self, t: ds.Thing) -> None:
        """From the wall: the object in the middle of the picture, large enough to recognise."""
        o = self.state.now
        assert o is not None
        self.choose(t)
        self.scene.look_at(t.x, t.y, max(crop_side(t, o.picture.scale) * 2, 160))

    def _show_furthest(self) -> None:
        if self.furthest is not None:
            self.jump_to(self.furthest)

    def _describe(self, t: ds.Thing | None, note: str = "") -> None:
        self.state_text.setText(note)
        self.state_text.setVisible(bool(note))
        for w in (self.facts, self.how_title, self.how, self.credit):
            w.setVisible(t is not None)
        if t is None:
            self.name.setText("This place")
            return
        self.name.setText(t.name)
        self.facts.set_rows(details(t, t is self.furthest))
        self.how.setText(explained(t))
        self.credit.setText(f"From {', '.join(t.sources)}." + (f" Size from {t.size_from}." if t.size_from and (t.size or t.width_ly) else ""))

    def _panel_changed(self, key: str | None) -> None:
        if key is None and self.state.chosen is not None:
            self.state.chosen = None
            self.scene.choose(None)
            self.wall.show_chosen(None)

    # ---- saving and help -----------------------------------------------------------------------
    def _export(self) -> None:
        o = self.state.now
        if o is None or o.picture.wcs is None:
            return
        stem = Path(self.state.name).stem
        path = exports.ask_path(self, "Export the wall", f"{stem} targets", ".png", "Picture")
        if path is None:
            return
        self.save_png(path)

    def save_png(self, path: Path) -> None:
        o = self.state.now
        assert o is not None
        targets, furthest, heading = list(self.targets), self.furthest, dict(FILTERS)[self.filter.key]
        shown = [t for t in o.found.things if t.kind in self.kinds]
        title = o.picture.exposure.object_name or Path(self.state.name).stem
        self.saved.show()
        self.saved.working("Saving the picture")
        self.export.setEnabled(False)

        def done(_n: int) -> None:
            self.saved.saved(path)
            self._tools(True)

        def failed(exc: Exception) -> None:
            self.saved.failed(exc)
            self._tools(True)

        run(self, lambda: export_png(o, targets, heading, shown, furthest, title, path), done, failed)

    def _about(self) -> None:
        inform(self, "About Deep Sky", (
            "Names, distances, sizes and brightness come from catalogues, not from your image. Galaxies: HyperLEDA and GLADE+, with measured "
            "distances from Cosmicflows-4 and redshifts from SDSS DR16, which covers about a third of the sky. Nebulae and clusters: NGC, Sharpless, Barnard, Lynds, van den Bergh and other lists in VizieR. Stars: Gaia and Hipparcos. SIMBAD adds to them when it answers.\n\n"
            "Visible means that something was detected in your image at the galaxy's place that is not a known star. A dotted outline means it is only "
            "in a catalogue.\n\n"
            f"Distances of far galaxies are light travel times. {dist.ASSUMPTIONS}\n\n"
            "Images opened here are only read. They are not added to a dataset and never used to measure changes in brightness."))  # fmt: skip
