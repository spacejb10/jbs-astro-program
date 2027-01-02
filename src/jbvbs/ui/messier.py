"""The Messier collection: a part of the Deep Sky page with a card for each of the 110 objects, filled with the user's own pictures."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QAbstractListModel,
    QBuffer,
    QByteArray,
    QDate,
    QIODevice,
    QModelIndex,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDateEdit,
    QFileDialog,
    QLabel,
    QListView,
    QProgressBar,
    QStyle,
    QStyledItemDelegate,
    QWidget,
)

from ..core.errors import JbvbsError
from ..ingest import collection
from ..planning import finder as fi
from ..planning import messier as ms
from ..planning import tonight as tn
from . import exports, kit, palettes, theme
from .background import Latest, run
from .context import AppContext
from .deep_sky_scene import cut_out
from .deep_sky_state import DeepSky, Opened, shown
from .planetary import PlaceForm, site_of
from .sky_events import now_jd
from .tonight import clock, size_text
from .viewer_scene import _curves
from .widgets import Dialog, KeyValues, button, column, confirm, inform, label, plain_tip, row

KEPT = 900  # longest side of the copies, in pixels
LEAST_CUT = 300  # a tiny nebula keeps some sky around it instead of being blown up
ALL, HAVE, MISSING, NEXT = "all", "have", "missing", "next"
CROP_W, CROP_H = 150, 112
CARD = QSize(CROP_W + 18, CROP_H + 64)
PLACE_WHY = "Which objects are up tonight, and their best months, depend on where you are."


def jpeg(image: QImage) -> bytes:
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, "JPEG", 90):  # type: ignore[call-overload]
        raise JbvbsError("The small copy of the picture could not be made.")
    return bytes(data.data())


def smaller(image: QImage, side: int = KEPT) -> QImage:
    if max(image.width(), image.height()) <= side:
        return image
    return image.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def cut(o: Opened, t: tn.Target, x: float, y: float) -> QImage:
    """The object with some sky around it. What does not fit is cut at the edge of the picture, never filled with black."""
    h, w = o.picture.shape
    side = max((t.size or 0) * 60 * 1.5 / o.picture.scale, LEAST_CUT)
    cw, ch = min(round(side), w), min(round(side), h)
    x0, y0 = min(max(0, round(x - cw / 2)), w - cw), min(max(0, round(y - ch / 2)), h - ch)
    return cut_out(o.picture, o.display, _curves(o.display), x0, y0, cw, ch, min(KEPT, max(cw, ch)))


def taken_on(picture: Any) -> date | None:
    from .then_now import date_taken

    day, only_file = date_taken(picture)
    return None if only_file else day


def add_from(o: Opened, chosen: Sequence[tuple[tn.Target, float, float]]) -> int:
    """Put these objects of an open picture into the collection. For a background thread."""
    day = taken_on(o.picture)
    for t, x, y in chosen:
        collection.put(ms.number(t), jpeg(cut(o, t, x, y)), o.picture.path.name, day)
    return len(chosen)


def add_whole(path: Path, n: int) -> None:
    """A picture chosen by hand: all of it, because nothing may be known about where it points. For a background thread."""
    from ..ingest.pictures import open_picture
    from .deep_sky_scene import image_of

    p = open_picture(path)
    collection.put(n, jpeg(smaller(image_of(shown(p).data))), path.name, taken_on(p))


def day_text(e: collection.Entry) -> str:
    if not e.taken:
        return "Date not known"
    d = date.fromisoformat(e.taken)
    return f"{d.day} {d:%b %Y}"


class AddDialog(Dialog):
    """Which of the objects in a picture go into the collection."""

    def __init__(self, parent: QWidget | None, found: Sequence[tuple[tn.Target, float, float]], have: dict[int, collection.Entry]):
        super().__init__(parent, "Add to your Messier collection", "A small copy of each is cut out of your image. Your file is not changed.", "Add")
        self.boxes: list[tuple[QCheckBox, tuple[tn.Target, float, float]]] = []
        for f in found:
            old = have.get(ms.number(f[0]))
            box = QCheckBox(f[0].title + (f" (replaces your picture: {day_text(old).lower() if not old.taken else day_text(old)})" if old else ""))
            box.setChecked(old is None)
            self.boxes.append((box, f))
            self.fields.addWidget(box)
        self.validate = lambda: None if self.chosen() else "Choose at least one."

    def chosen(self) -> list[tuple[tn.Target, float, float]]:
        return [f for box, f in self.boxes if box.isChecked()]


# ---- the cards -----------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Ink:
    text: str
    dim: str
    faint: str
    empty: str
    line: str


def draw_card(p: QPainter, area: QRectF, t: tn.Target, image: QImage | None, line: str, ink: Ink, px: int) -> None:
    """A picture, or the number in grey, and below it the name and one more line."""
    k = px / 12
    box = QRectF(area.x(), area.y(), area.width(), area.width() * CROP_H / CROP_W)
    if image is None:
        p.setPen(QPen(QColor(ink.line), max(1.0, k)))
        p.setBrush(QColor(ink.empty))
        p.drawRect(box.adjusted(0.5, 0.5, -0.5, -0.5))
        p.setFont(theme.ui_font(round(px * 2.1)))
        p.setPen(QColor(ink.faint))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, t.name)
    else:
        share = min(image.width() / box.width(), image.height() / box.height())
        w, h = box.width() * share, box.height() * share
        p.drawImage(box, image, QRectF((image.width() - w) / 2, (image.height() - h) / 2, w, h))
    y = box.bottom() + 5 * k
    for text, color, weight in ((t.title, ink.text if image is not None else ink.dim, theme.QFont.Weight.DemiBold), (line, ink.dim if image is not None else ink.faint, theme.QFont.Weight.Normal)):
        p.setFont(theme.ui_font(px, weight))
        p.setPen(QColor(color))
        p.drawText(QRectF(area.x(), y, area.width(), 18 * k), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(area.width())))  # fmt: skip
        y += 18 * k


class Cards(QAbstractListModel):
    def __init__(self) -> None:
        super().__init__()
        self.shown: list[tn.Target] = []
        self.have: dict[int, collection.Entry] = {}
        self.lines: dict[int, str] = {}
        self._images: dict[tuple[str, int], QImage] = {}

    def set_cards(self, shown: list[tn.Target], have: dict[int, collection.Entry], lines: dict[int, str]) -> None:
        self.beginResetModel()
        self.shown, self.have, self.lines = shown, have, lines
        self.endResetModel()

    def rowCount(self, parent: Any = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.shown)

    def line(self, t: tn.Target) -> str:
        e = self.have.get(ms.number(t))
        return self.lines.get(ms.number(t)) or (day_text(e) if e else t.kind)

    def data(self, index: Any, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not (index.isValid() and 0 <= index.row() < len(self.shown)):
            return None
        t = self.shown[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return t.name
        if role in (Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.AccessibleTextRole):
            text = f"{t.title}\n{t.kind}\n{'In your collection' if ms.number(t) in self.have else 'Not in your collection yet'}"
            return plain_tip(text) if role == Qt.ItemDataRole.ToolTipRole else text
        return None

    def image(self, t: tn.Target, width: int) -> QImage | None:
        e = self.have.get(ms.number(t))
        if e is None:
            return None
        key = (e.file, width)
        if key not in self._images:
            self._images[key] = read_small(e.path, width)
        return None if self._images[key].isNull() else self._images[key]


def read_small(path: Path, width: int) -> QImage:
    """Just large enough to fill a card of this width."""
    reader = QImageReader(str(path))
    size = reader.size()
    if size.isValid():
        k = max(width / size.width(), width * CROP_H / CROP_W / size.height())
        if k < 1:
            reader.setScaledSize(QSize(max(1, round(size.width() * k)), max(1, round(size.height() * k))))
    return reader.read()


class CardDelegate(QStyledItemDelegate):
    def sizeHint(self, _option: Any, _index: Any) -> QSize:
        return CARD

    def paint(self, p: QPainter, option: Any, index: Any) -> None:
        model: Cards = index.model()
        t = model.shown[index.row()]
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRect(option.rect).adjusted(3, 3, -3, -3)
        chosen, over = option.state & QStyle.StateFlag.State_Selected, option.state & QStyle.StateFlag.State_MouseOver
        p.setPen(QPen(QColor(theme.FOCUS), 2) if chosen else Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT_SOFT if chosen else theme.ROW_HOVER) if chosen or over else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, theme.RADIUS, theme.RADIUS)
        image = model.image(t, round(CROP_W * p.device().devicePixelRatioF()))
        draw_card(p, QRectF(r.x() + 6, r.y() + 6, CROP_W, r.height() - 8), t, image, model.line(t),
                  Ink(theme.TEXT, theme.TEXT_DIM, theme.TEXT_FAINT, theme.SURFACE, theme.LINE), 12)  # fmt: skip
        p.restore()


class Grid(QListView):
    picked = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.cards = Cards()
        self.setModel(self.cards)
        self.setItemDelegate(CardDelegate(self))
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setSpacing(theme.S1)
        self.setMouseTracking(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.verticalScrollBar().setSingleStep(40)
        self.setFrameShape(QListView.Shape.NoFrame)
        self.setAccessibleName("The 110 Messier objects")
        self.clicked.connect(lambda i: self.picked.emit(self.cards.shown[i.row()]))
        self.activated.connect(lambda i: self.picked.emit(self.cards.shown[i.row()]))

    def minimumSizeHint(self) -> QSize:
        return QSize(200, 80)

    def show_chosen(self, t: tn.Target | None) -> None:
        at = next((i for i, g in enumerate(self.cards.shown) if g is t), None)
        self.clearSelection()
        self.setCurrentIndex(QModelIndex() if at is None else self.cards.index(at))


def next_night(now: float, site: tn.Site, wanted: Callable[[], bool] = lambda: True) -> fi.Night:
    return fi.search(now, site, fi.Wanted(), None, wanted, ms.objects())


# ---- the part of the page ------------------------------------------------------------------------
class MessierView(QWidget):
    framing = Signal(str)  # show this object in the frame of the camera
    changed = Signal()  # the collection

    def __init__(self, ctx: AppContext, state: DeepSky):
        super().__init__()
        self.ctx, self.state = ctx, state
        self.have: dict[int, collection.Entry] = {}
        self.night: fi.Night | None = None
        self.seasons: dict[int, ms.Season] = {}
        self.no_place = False
        self.chosen: tn.Target | None = None
        self._asked = 0.0  # when tonight was worked out
        self._latest = Latest(self)
        self._build()
        ctx.settings_changed.connect(self._settings_changed)
        self.reload()

    def _build(self) -> None:
        self.head = label(role="title")
        self.bar = QProgressBar()
        self.bar.setRange(0, ms.COUNT)
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName("How much of the collection is complete")
        self.hint = label("Open an image under My image, and the Messier objects in it can be added with one click. Or click a card to add a picture by hand.", "dim", wrap=True)
        self.filter = kit.ChipRow("Which objects")
        self.filter.chosen.connect(lambda _key: self._fill())
        self.save = button("Save as one picture", self._save, "quiet", "export", "All 110 cards as one picture, to share or print")
        self.note = label(role="dim", wrap=True)
        self.grid = Grid()
        self.grid.picked.connect(self.choose)
        self.place = PlaceForm(self.ctx, PLACE_WHY)
        self.saved = exports.SavedNote()
        top = QWidget()
        line = row(self.filter, self.save, spacing=theme.S3)
        line.setStretch(0, 1)
        top.setLayout(column(self.head, self.bar, self.hint, line, self.note, spacing=theme.S2, margins=(theme.S4, theme.S3, theme.S4, theme.S2)))
        main = QWidget()
        main.setLayout(column(top, self.grid, self.place, self.saved, spacing=0))
        main.layout().setStretch(1, 1)
        self.panel = kit.SidePanel(width=400)
        self.panel.add("object", "Object", self._build_details())
        self.panel.changed.connect(self._panel_changed)
        self.host = kit.PanelHost(main, self.panel, replace_below=760)
        self.setLayout(column(self.host, spacing=0))

    def _build_details(self) -> QWidget:
        self.name = label(role="title", wrap=True, selectable=True)
        self.photo = QLabel()
        self.large = button("Show it large", self._show_large, "link")
        self.facts = KeyValues(112)
        self.about = label(role="dim", wrap=True)
        self.add = button("Add a picture", self._choose_file, "primary")
        self.dated = button("Change the date", self._change_date)
        self.frame = button("See it in the frame of my camera", lambda: self.chosen and self.framing.emit(self.chosen.name), "link")
        self.drop = button("Remove from the collection", self._remove, "link")
        self.busy = label(role="dim", wrap=True)
        self.busy.hide()
        box = QWidget()
        box.setLayout(column(self.name, self.photo, self.large, self.facts, self.about, self.busy, row(self.add, self.dated, None, spacing=theme.S2), self.frame, self.drop, None, spacing=theme.S3))
        return box

    # ---- what is known -------------------------------------------------------------------------
    def reload(self) -> None:
        try:
            self.have = collection.load()
        except JbvbsError as exc:
            self.note.setText(str(exc))
            return
        self._fill()
        self.changed.emit()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if now_jd() - self._asked > 1 / 48:
            self._ask()

    def _settings_changed(self) -> None:
        self._asked = 0.0
        if self.isVisible():
            self._ask()

    def _ask(self) -> None:
        """Tonight and the best months, for the user's place."""
        self._asked = now_jd()
        find, now = site_of(self.ctx), self._asked

        def work(wanted: Callable[[], bool]) -> tuple[fi.Night, dict[int, ms.Season]] | None:
            site = find()
            return None if site is None else (next_night(now, site, wanted), ms.seasons(site, datetime.now().year, wanted))

        def have(got: tuple[fi.Night, dict[int, ms.Season]] | None) -> None:
            self.no_place = got is None
            self.night, self.seasons = got or (None, {})
            self._fill()

        self._latest.run(work, have, lambda _exc: None)

    def tonight(self) -> dict[int, fi.Found]:
        """What is missing and well placed tonight, best first."""
        return {ms.number(f.target): f for f in (self.night.found if self.night else []) if ms.number(f.target) not in self.have}

    def _fill(self) -> None:
        n, up, key = len(self.have), self.tonight(), self.filter.key or ALL
        self.head.setText(f"{n} of {ms.COUNT} collected" if n < ms.COUNT else "All 110 collected!")
        self.bar.setValue(n)
        self.hint.setVisible(n == 0)
        self.filter.set_chips([(ALL, "All", ms.COUNT), (HAVE, "Collected", n), (MISSING, "Missing", ms.COUNT - n), (NEXT, "Get next", len(up) if self.night else None)], key)
        every, lines = ms.objects(), {}
        if key == NEXT:
            found = [f.target for f in up.values()]
            lines = {i: f"{f.pick.verdict}, {clock(f.pick.begin)} to {clock(f.pick.end)}" for i, f in up.items()}
        else:
            found = [t for t in every if key == ALL or (ms.number(t) in self.have) == (key == HAVE)]
        self.grid.cards.set_cards(found, self.have, lines)
        asking = key == NEXT and self.no_place
        self.place.setVisible(asking)
        self.grid.setVisible(not asking)
        self.note.setText("" if asking else self._why(key, len(found)))
        self.note.setVisible(bool(self.note.text()))
        self.grid.show_chosen(self.chosen)
        self._describe()

    def _why(self, key: str, n: int) -> str:
        if key == HAVE and not n:
            return "Nothing collected yet."
        if key == MISSING and not n:
            return "Nothing is missing. You have them all."
        if key != NEXT:
            return ""
        if self.night is None:
            return "Looking at tonight's sky"
        if self.night.begin is None:
            return "It does not get dark enough for deep-sky pictures tonight."
        return "Missing in your collection, and at least 30° high for an hour in the dark tonight. Best first." if n else "None of the missing ones gets 30° high for an hour in the dark tonight."

    # ---- one of them ---------------------------------------------------------------------------
    def choose(self, t: tn.Target) -> None:
        self.chosen = t
        self.busy.hide()
        self._describe()
        self.grid.show_chosen(t)
        self.panel.open("object")

    def _panel_changed(self, key: str | None) -> None:
        if key is None:
            self.chosen = None
            self.grid.show_chosen(None)

    def _describe(self) -> None:
        t = self.chosen
        if t is None:
            return
        n = ms.number(t)
        e, up = self.have.get(n), next((f for f in (self.night.found if self.night else []) if f.target is t), None)
        self.name.setText(t.title)
        picture = QPixmap(str(e.path)) if e else QPixmap()
        for w in (self.photo, self.large):
            w.setVisible(not picture.isNull())
        if not picture.isNull():
            ratio = self.devicePixelRatioF()
            picture = picture.scaled(round(350 * ratio), round(350 * ratio), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            picture.setDevicePixelRatio(ratio)
            self.photo.setPixmap(picture)
        facts = [("What it is", t.kind)]
        if e is not None:
            facts += [("Your picture", day_text(e))] + ([("From", e.source)] if e.source else [])
        facts += [("Also called", t.other)] if t.other else []
        facts += [("Size", size_text(t.size) or "Not known"), ("Magnitude", "Not known" if t.mag is None else f"{t.mag:.1f}")]
        if n in self.seasons:
            facts.append(("Best months", ms.season_text(self.seasons[n])))
        if self.night is not None:
            facts.append(("Tonight", f"{up.pick.verdict}, {clock(up.pick.begin)} to {clock(up.pick.end)}, {up.pick.altitude:.0f}° at best" if up else "Not well placed"))
        self.facts.set_rows(facts)
        self.about.setText(ms.NOTES.get(n, ""))
        self.about.setVisible(n in ms.NOTES)
        self.add.setText("Use another picture" if e else "Add a picture")
        self.dated.setVisible(e is not None)
        self.drop.setVisible(e is not None)
        self.frame.setVisible(up is not None and any(g.name == t.name for g in tn.targets()))

    def _choose_file(self) -> None:
        from .deep_sky import FILES
        from .deep_sky_state import RECENT

        if self.chosen is None:
            return
        recent = kit.recall(RECENT, [])
        path, _ = QFileDialog.getOpenFileName(self, f"Your picture of {self.chosen.title}", str(Path(recent[0]).parent) if recent else str(Path.home()), FILES)
        if path:
            self.add_file(Path(path))

    def add_file(self, path: Path) -> None:
        if self.chosen is None:
            return
        n, lock = ms.number(self.chosen), self.state._lock
        self._busy(f"Making a small copy of {path.name}")

        def work() -> None:
            with lock:  # one large picture in memory at a time
                add_whole(path, n)

        run(self, work, lambda _none: self._added(), self._not_added)

    def _busy(self, text: str) -> None:
        self.busy.setText(text)
        self.busy.setVisible(bool(text))
        self.add.setEnabled(not text)

    def _added(self) -> None:
        self._busy("")
        self.reload()

    def _not_added(self, exc: Exception) -> None:
        self._busy("")
        inform(self, "The picture was not added", str(exc) if isinstance(exc, JbvbsError) else "Something unexpected went wrong. The log file has the details.")

    def _change_date(self) -> None:
        t = self.chosen
        e = self.have.get(ms.number(t)) if t else None
        if t is None or e is None:
            return
        d = Dialog(self, "When was it taken?", "Only the note in your collection changes, not your file.", "Save")
        field = QDateEdit()
        field.setCalendarPopup(True)
        field.setDisplayFormat("d MMM yyyy")
        field.setDateRange(QDate(1840, 1, 1), QDate.currentDate())
        field.setDate(QDate.fromString(e.taken, "yyyy-MM-dd") if e.taken else QDate.currentDate())
        field.setAccessibleName("Date of the picture")
        d.fields.addWidget(field)
        if d.exec():
            v = field.date()
            self._do(lambda: collection.set_date(ms.number(t), date(v.year(), v.month(), v.day())))

    def _remove(self) -> None:
        t = self.chosen
        if t is not None and confirm(self, f"Remove {t.name}?", "The small copy in your collection is deleted. Your own file is not touched.", "Remove", danger=True):
            self._do(lambda: collection.remove(ms.number(t)))

    def _do(self, change: Callable[[], None]) -> None:
        try:
            change()
        except (OSError, JbvbsError) as exc:
            inform(self, "The collection could not be changed", str(exc))
        self.reload()

    def _show_large(self) -> None:
        t = self.chosen
        e = self.have.get(ms.number(t)) if t else None
        if t is None or e is None:
            return
        d = Dialog(self, t.title, day_text(e), "Close", None)
        picture, ratio = QPixmap(str(e.path)), self.devicePixelRatioF()
        room = self.screen().availableSize()
        picture = picture.scaled(round(min(KEPT, room.width() - 160) * ratio), round(min(KEPT, room.height() - 240) * ratio), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        picture.setDevicePixelRatio(ratio)
        view = QLabel()
        view.setPixmap(picture)
        d.fields.addWidget(view)
        d.exec()

    # ---- all of it as one picture ----------------------------------------------------------------
    def _save(self) -> None:
        path = exports.ask_path(self, "Save your collection as a picture", "My Messier collection", ".png", "Picture", "messier.folder", exports.pictures_dir())
        if path is not None:
            self.save_png(path)

    def save_png(self, path: Path) -> None:
        have = dict(self.have)
        self.saved.working("Saving the picture")
        self.save.setEnabled(False)

        def over(say: Callable[[], None]) -> None:
            self.save.setEnabled(True)
            say()

        run(self, lambda: export_png(have, path), lambda _none: over(lambda: self.saved.saved(path)), lambda exc: over(lambda: self.saved.failed(exc)))


COLUMNS, WIDTH, MARGIN, GAP = 11, 2640, 50, 18


def export_png(have: dict[int, collection.Entry], path: Path) -> None:
    """Eleven columns and ten rows. Only names, dates and pictures: nothing about the user or the place. For a background thread."""
    ink = palettes.INSTRUMENT
    side = (WIDTH - 2 * MARGIN - GAP * (COLUMNS - 1)) / COLUMNS
    px = 16
    tall = side * CROP_H / CROP_W + 5 * px / 12 + 2 * 18 * px / 12 + GAP
    top = MARGIN + 130
    out = QImage(WIDTH, round(top + tall * (ms.COUNT // COLUMNS) + MARGIN - GAP), QImage.Format.Format_RGB32)
    if out.isNull():
        raise JbvbsError("There is not enough free memory for the picture.")
    out.fill(QColor(ink.BG))
    p = QPainter(out)
    for hint in (QPainter.RenderHint.Antialiasing, QPainter.RenderHint.SmoothPixmapTransform, QPainter.RenderHint.TextAntialiasing):
        p.setRenderHint(hint)
    for text, y, size, color in (("My Messier collection", MARGIN, 48, ink.TEXT), (f"{len(have)} of {ms.COUNT}", MARGIN + 66, 30, ink.TEXT_DIM)):
        p.setFont(theme.ui_font(size, theme.QFont.Weight.DemiBold))
        p.setPen(QColor(color))
        p.drawText(QRectF(MARGIN, y, WIDTH - 2 * MARGIN, 64), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, text)
    colors = Ink(ink.TEXT, ink.TEXT_DIM, ink.TEXT_FAINT, ink.SURFACE, ink.LINE)
    for i, t in enumerate(ms.objects()):
        e = have.get(ms.number(t))
        image = read_small(e.path, round(side)) if e else None
        area = QRectF(MARGIN + i % COLUMNS * (side + GAP), top + i // COLUMNS * tall, side, tall)
        draw_card(p, area, t, None if image is None or image.isNull() else image, (day_text(e) if e.taken else t.kind) if e else t.kind, colors, px)
    p.end()
    tmp = path.with_name(path.name + ".part")
    if not out.save(str(tmp), "PNG"):  # type: ignore[call-overload]
        raise JbvbsError("The picture could not be saved there. Choose another folder.")
    tmp.replace(path)
