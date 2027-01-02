"""Everything stored about one candidate: what was seen, why it is rated so, and what else could explain it.

One plain sentence comes first, then the picture. The numbers behind it wait under "Show the maths".
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from ..core.models import Candidate, Category, Exposure, HistoryEntry, LightCurve, Measurement, Provenance
from ..reporting import identity as idn
from ..reporting import text as tx
from ..reporting.content import seen_in
from . import format as fmt
from . import kit, mpc_form, names, theme
from .candidates_table import first_position
from .context import AppContext
from .curve_plot import CurvePlot, Options
from .cutouts import CutoutStrip, centre_and_half, line_of, pick
from .figure_strip import measurement_tip
from .moving_clip import MovingClip, can_move
from .names import about_asteroid, asteroid_facts, asteroid_name
from .place import turn_on_lookups
from .rows import RowColumn, RowsModel
from .widgets import (
    NoteList,
    Scroll,
    Section,
    button,
    clear_layout,
    column,
    label,
    make_table,
    plain_tip,
    row,
)


def stack_picture(c: Candidate, side: int = 180) -> QPixmap | None:
    """The sum of the exposures that the faint search keeps with a finding."""
    kept = c.extra.get("stack")
    if not isinstance(kept, dict):
        return None
    try:
        n, grey = int(kept["side"]), base64.b64decode(kept["grey"])
    except (KeyError, TypeError, ValueError):
        return None
    if len(grey) != n * n:
        return None
    image = QPixmap.fromImage(QImage(grey, n, n, n, QImage.Format.Format_Grayscale8))
    return image.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


# Things in the sky, which a catalogue could know. The others come from the camera, the air or something passing by.
SKY = (Category.VARIABLE_STAR, Category.TRANSIT, Category.MOVING_OBJECT, Category.TRANSIENT, Category.ANOMALY)
# The numbers worth reading first. Whatever a module stored first fills the places that are left.
KEY_VALUES: dict[str, tuple[str, ...]] = {
    Category.COSMIC_RAY: ("Pixels", "Length", "Brightest pixel", "Total charge", "Frames with the same pixel raised"),
    Category.SATELLITE: ("Angular length", "Speed at least", "Width relative to the stars", "Position angle on the sky"),
    Category.VARIABLE_STAR: (
        "Brightness range (5th to 95th percentile)", "Scatter (robust)", "Scatter expected from noise", "Measurements used",
    ),
}  # fmt: skip
N_KEY = 5


@dataclass(slots=True)
class Detail:
    candidate: Candidate
    history: list[HistoryEntry] = field(default_factory=list)
    curve: LightCurve | None = None


def sky_position(c: Candidate) -> tuple[float, float] | None:
    """The stored position, or for a moving object that of its middle sighting."""
    if c.ra_deg is not None and c.dec_deg is not None:
        return c.ra_deg, c.dec_deg
    own = [(s.values.get("ra_deg"), s.values.get("dec_deg")) for s in c.sightings]
    placed = [(float(a), float(d)) for a, d in own if isinstance(a, (int, float)) and isinstance(d, (int, float))]
    return placed[len(placed) // 2] if placed else None


def in_the_sky(c: Candidate) -> bool:
    return c.category in SKY or sky_position(c) is not None


def catalogue_blocker(c: Candidate, online: bool) -> str | None:
    """Why the catalogues cannot be asked, or None."""
    if not in_the_sky(c):
        return "This is not something in the sky, so no catalogue can know it."
    if sky_position(c) is None:
        return (
            "This candidate has no sky coordinates, because its exposures hold no usable plate solution. The Datasets "
            "page can work one out from the stars. Run the analysis again afterwards."
        )
    if not online:
        return "Online lookups are switched off. You can allow them in Settings, which also says what is sent."
    return None


def time_span(c: Candidate) -> str:
    times = sorted(s.jd_utc_mid for s in c.sightings if s.jd_utc_mid is not None)
    if not times:
        return fmt.NOT_RECORDED
    first, last = (fmt.date_time(tx.jd_to_iso(t)) for t in (times[0], times[-1]))
    return f"{first} UTC" if first == last else f"{first} to {last} UTC"


def position_text(c: Candidate) -> str:
    s = first_position(c)
    if s is None or s.x is None or s.y is None:
        return "Not tied to one position"
    return f"x {s.x:.1f}, y {s.y:.1f}"


def key_values(c: Candidate) -> list[Measurement]:
    own = [m for m in c.measurements if m.provenance != Provenance.CATALOGUE and not fmt.missing(m.value)]
    wanted = [m for name in KEY_VALUES.get(c.category, ()) for m in own if m.name == name]
    return (wanted + [m for m in own if m not in wanted])[: max(len(wanted), min(N_KEY, 4 if wanted else N_KEY))]


def sighting_columns(c: Candidate, exposures: dict[int, Exposure]) -> list[RowColumn]:
    def name(s: Any) -> str:
        e = exposures.get(s.exposure_id)
        return e.name if e else f"Exposure {s.exposure_id} (removed)"

    cols = [
        RowColumn("File", name, width=230, tip=lambda s: exposures[s.exposure_id].path if s.exposure_id in exposures else ""),
        RowColumn("Middle of exposure (UTC)", lambda s: fmt.date_time(tx.jd_to_iso(s.jd_utc_mid)), lambda s: s.jd_utc_mid, width=170),
        RowColumn("x (raw px)", lambda s: "–" if s.x is None else f"{s.x:.1f}", lambda s: s.x, right=True, width=84),
        RowColumn("y (raw px)", lambda s: "–" if s.y is None else f"{s.y:.1f}", lambda s: s.y, right=True, width=84),
    ]
    for key in dict.fromkeys(k for s in c.sightings for k in s.values):
        title = {"rel_flux": "Relative flux", "rel_flux_err": "Uncertainty"}.get(key, tx.column_title(key))
        cols.append(RowColumn(title, lambda s, k=key: "–" if fmt.missing(s.values.get(k)) else fmt.number(s.values.get(k), 5),
                              lambda s, k=key: s.values.get(k), right=True, width=112))  # fmt: skip
    return cols


class MeasurementGrid(QWidget):
    """Name, value with uncertainty, and where the number comes from. ``notes``: also what the module wrote about it."""

    NAME_W = 210  # longer names wrap
    VALUE_W = 190
    LEAST_NAME, LEAST_VALUE = 84, 60  # in a narrow panel, where both wrap

    def __init__(self, items: Sequence[Measurement], notes: bool = True):
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(theme.S4)
        grid.setVerticalSpacing(6)
        # Names end where the values begin, and whatever room is left stays at the right.
        grid.setHorizontalSpacing(theme.S3)
        grid.setColumnStretch(3, 1)
        top = Qt.AlignmentFlag.AlignTop
        metrics = self.fontMetrics()
        self._name_w = name_w = min(self.NAME_W, max((metrics.horizontalAdvance(m.name) + 12 for m in items), default=0))
        self._names: list[QLabel] = []
        self._values: list[tuple[QLabel, int]] = []  # with the width each would like
        self._tag_w = 0
        for r, m in enumerate(items):
            value = label(fmt.measurement(m), "missing" if fmt.missing(m.value) else None, wrap=True, selectable=True)
            value.setFont(theme.ui_font(13, tabular=True))
            wish = min(self.VALUE_W, value.fontMetrics().horizontalAdvance(value.text()) + 4)
            value.setMinimumWidth(wish)
            name = label(m.name, "dim", wrap=True)
            name.setFixedWidth(name_w)
            name.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            for w in (name, value):
                w.setToolTip(plain_tip(measurement_tip(m)))
            grid.addWidget(name, 2 * r, 0, top)
            grid.addWidget(value, 2 * r, 1, top)
            tag = kit.origin_tag(m.provenance)
            grid.addWidget(tag, 2 * r, 2, top)
            self._names.append(name)
            self._values.append((value, wish))
            self._tag_w = max(self._tag_w, tag.sizeHint().width())
            if m.note and notes:
                grid.addWidget(label(m.note, "faint", wrap=True), 2 * r + 1, 0, 1, 4)
        grid.setRowStretch(2 * len(items), 1)

    def minimumSizeHint(self) -> QSize:
        least = self.LEAST_NAME + self.LEAST_VALUE + self._tag_w + 3 * theme.S3
        return QSize(min(least, super().minimumSizeHint().width()), super().minimumSizeHint().height())

    def resizeEvent(self, event: Any) -> None:
        """Share a narrow panel between names and values instead of reaching past its edge."""
        super().resizeEvent(event)
        room = self.width() - self._tag_w - 3 * theme.S3
        widest = max((wish for _, wish in self._values), default=0)
        name_w = min(self._name_w, max(self.LEAST_NAME, room - widest, room // 2))
        for name in self._names:
            name.setFixedWidth(name_w)
        for value, wish in self._values:
            value.setMinimumWidth(min(wish, max(self.LEAST_VALUE, room - name_w)))


def bullets(texts: Sequence[str]) -> QWidget:
    w = QWidget()
    w.setLayout(column(*(label(t, wrap=True, selectable=True) for t in texts), spacing=6))
    return w


class TextGrid(QWidget):
    """Rows of short texts, with an optional line of column names."""

    def __init__(self, rows: Sequence[Sequence[str]], head: Sequence[str] = (), stretch: Sequence[int] = (1, 3)):
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(theme.S4)
        grid.setVerticalSpacing(6)
        for i, k in enumerate(stretch):
            grid.setColumnStretch(i, k)
        for i, text in enumerate(head):
            grid.addWidget(label(text, "faint", wrap=True), 0, i)
        for r, cells in enumerate(rows, 1):
            for i, text in enumerate(cells):
                w = label(text, "dim" if i == 0 else None, wrap=True, selectable=i > 0)
                grid.addWidget(w, r, i, Qt.AlignmentFlag.AlignTop)


class DetailView(Scroll):
    def __init__(self, ctx: AppContext, check: Callable[[], None]):
        """``check`` starts a catalogue lookup."""
        super().__init__()
        self.ctx, self._check = ctx, check
        self.detail: Detail | None = None
        self.exposures: dict[int, Exposure] = {}
        self.catalogue_messages: dict[int, list[str]] = {}
        self._pixels: dict[str, Any] = {}  # see CutoutStrip.kept
        self._clips: dict[int, Any] = {}  # see MovingClip
        self._built: Any = None
        self._lay = QVBoxLayout(self.inner)
        self._lay.setContentsMargins(theme.S5, theme.S4, theme.S5, theme.S5)
        self._lay.setSpacing(theme.S5)

    def minimumSizeHint(self) -> QSize:
        return QSize(420, 80)  # what its tables need: the divider stops here instead of cutting text off

    def say(self, title: str, text: str) -> None:
        self.detail = None
        clear_layout(self._lay)
        self._lay.addWidget(label(title, "heading", wrap=True))
        self._lay.addWidget(label(text, "dim", wrap=True))
        self._lay.addStretch(1)

    def show_detail(self, d: Detail, exposures: dict[int, Exposure]) -> None:
        c, place = d.candidate, self.verticalScrollBar().value()
        # A running analysis refreshes the page after every module. Nothing may flicker when nothing changed.
        curve = (d.curve.id, d.curve.run_id) if d.curve else None
        state = (repr(c), repr(d.history), curve, sorted(exposures), self.catalogue_messages.get(c.id or -1), self.ctx.settings.online_enabled)
        if self.detail is not None and state == self._built:
            return
        self._built = state
        same = self.detail is not None and self.detail.candidate.id == c.id
        self.detail, self.exposures = d, exposures
        clear_layout(self._lay)
        first = label(names.opening(c), "heading", wrap=True, selectable=True)
        parts = [first, self._seen(d), self._causes(c), self._interpretation(c)]
        if in_the_sky(c) and c.id is not None:
            parts.insert(3, self._catalogues(c))
        for w in parts:
            if w is not None:
                self._lay.addWidget(w)
        folds = QWidget()
        folds.setLayout(column(*(f for f in self._folds(d) if f is not None), spacing=0))
        self._lay.addWidget(folds)
        self._lay.addStretch(1)
        QTimer.singleShot(0, self, lambda: self.verticalScrollBar().setValue(place if same else 0))  # after the layout

    # ---- open parts ----------------------------------------------------------------------------
    def _seen(self, d: Detail) -> QWidget:
        """The picture or the light curve, and when it was seen."""
        c = d.candidate
        box = QWidget()
        parts: list[Any] = []
        if d.curve is not None:
            plot = CurvePlot(compact=True)
            plot.set_data([d.curve], c, Options())
            plot.graphics.setFixedHeight(max(190, 180 * len(plot.nights)))  # the legend comes on top, however many lines it needs
            plot.setToolTip("Open this light curve")
            plot.opened.connect(self.open_curve)
            parts.append(plot)
            if plot.nights and len(plot.nights) < (total := plot.nights[0].total):
                parts.append(label(f"{len(plot.nights)} of {total} nights are shown here. Click the graph to see all of them.", "dim", wrap=True))
        facts = QWidget()
        line = f"Seen in {seen_in(c)}, {time_span(c)}." if c.sightings else "Not tied to an exposure."
        lines: list[Any] = [label(line, "dim", wrap=True, selectable=True)]
        if about := about_asteroid(c):
            lines.insert(0, label(about, wrap=True, selectable=True))
        if known := asteroid_facts(c):
            lines.append(label(f"About {asteroid_name(c)}", "heading"))
            lines.append(TextGrid(known))
            lines.append(label("From the catalogues of IMCCE and NASA/JPL, not measured in your pictures. It is a possible match and does not change the rating.", "faint", wrap=True))
        if (stack := stack_picture(c)) is not None:
            shown = QLabel()
            shown.setPixmap(stack)
            shown.setAccessibleName("The exposures added up along the motion")
            note = "All exposures added up along its motion: the dot in the middle is the object. The pictures of single exposures show only its calculated place."
            lines.append(row(shown, label(note, "dim", wrap=True), spacing=theme.S4))
        facts.setLayout(column(*lines, None, spacing=theme.S3))
        placed = [s for s in c.sightings if centre_and_half(s) is not None and s.exposure_id in self.exposures]
        if placed:
            strip = CutoutStrip(self.ctx)
            strip.kept = self._pixels
            strip.show_candidate(c, self.exposures)
            if len(pick(placed)) == 1 and line_of(placed[0]) is None:
                strip.setFixedWidth(212)
                beside = row(strip, facts, spacing=theme.S5)
                beside.setStretch(1, 1)
                parts.append(beside)
            else:
                parts += [facts, strip] if d.curve is not None else [strip, facts]
        else:
            parts.append(facts)
        if c.category == Category.MOVING_OBJECT and placed and can_move(c):
            parts.append(MovingClip(self.ctx, c, self.exposures, self._clips))
        box.setLayout(column(*parts, spacing=theme.S3))
        return box

    def _maths(self, c: Candidate) -> QWidget:
        """Every number and how it was found, for those who want to check them."""
        f = kit.Fold("Show the maths", "The measurements, and why the evidence has this rating", memory="candidate.maths")
        if c.quality_reasons:
            s = Section("What your own data show" if c.category in idn.IDENTIFIED else "Why the evidence has this rating", kit.evidence_tag(c.quality))
            s.add(bullets(c.quality_reasons))
            f.add(s)
        where = []
        if (at := position_text(c)).startswith("x"):
            # The title of a particle hit names its brightest pixel, which need not be in the middle.
            where.append(f"Middle at {at}." if c.category == Category.COSMIC_RAY else f"First position {at}.")
        if (sky := sky_position(c)) is not None:
            where.append(f"RA {fmt.ra(sky[0])}, Dec {fmt.dec(sky[1])} (calculated).")
        if c.measurements or where:
            s = Section("Measurements")
            if where:
                s.add(label(" ".join(where), "dim", wrap=True, selectable=True))
            key = key_values(c)
            s.add(MeasurementGrid([*key, *(m for m in c.measurements if not any(m is k for k in key))]))
            f.add(s)
        if (more := self._statements(c)) is not None:
            f.add(more)
        if c.method:
            s = Section("Method")
            s.add(label(c.method, "dim", wrap=True, selectable=True))
            f.add(s)
        return f

    def _causes(self, c: Candidate) -> QWidget | None:
        rows = idn.checks(c)
        if not rows and not c.alternatives:
            return None
        s = Section("Ordinary causes")
        if rows:
            s.add(kit.origin_tag(Provenance.CALCULATED))
            s.add(TextGrid(rows, ("Cause", "Result", "Why"), (2, 2, 5)))
        if c.alternatives:
            if rows:
                s.add(label("Also to rule out", "section"))
            s.add(bullets(c.alternatives))
        return s

    def _interpretation(self, c: Candidate) -> QWidget | None:
        texts = [e.text for e in c.evidence if e.provenance == Provenance.INTERPRETATION]
        if not texts:
            return None
        s = Section("Interpretation", label("A possible reading, not verified", "faint"))
        s.add(bullets(texts))
        return s

    def _catalogues(self, c: Candidate) -> QWidget:
        s = Section("What the catalogues say", label("Not measured by your telescope", "faint"))
        i = idn.identity(c)
        texts = [e.text for e in c.evidence if e.provenance == Provenance.CATALOGUE]
        if c.category in idn.IDENTIFIED:
            if i is None:
                s.add(label(idn.NOT_ASKED, "dim", wrap=True))
            else:
                self._identity(s, c, i)
            s.add(label(idn.SEPARATE, "faint", wrap=True))
        elif texts:
            s.add(bullets(texts))
        else:
            s.add(label("The catalogues have not been asked about this candidate.", "dim", wrap=True))
        self._check_row(c, s, again=i is not None)
        if c.category == Category.MOVING_OBJECT and "added_up" not in c.extra:
            tell = button("Report to the Minor Planet Center", lambda: mpc_form.report(self.ctx, self, tell, c, self.exposures))
            tell.setToolTip("Measures its exact places and saves a file that you can upload there. JBAP sends nothing.")
            s.box.addLayout(row(tell, None))
        self._links(c, s)
        return s

    def _identity(self, s: Section, c: Candidate, i: dict[str, Any]) -> None:
        s.add(label(idn.class_label(c), "strong", wrap=True, selectable=True))
        if i.get("headline"):
            s.add(label(i["headline"], wrap=True, selectable=True))
        if i.get("reasons"):
            s.add(bullets(i["reasons"]))
        for t in i.get("transits") or []:
            s.add(label(f"Predicted transit of {t.get('planet')}", "section", wrap=True))
            s.add(label(idn.VERDICTS.get(t.get("verdict", ""), str(t.get("verdict"))), "strong", wrap=True))
            if t.get("summary"):
                s.add(label(t["summary"], wrap=True, selectable=True))
            if rows := idn.transit_facts(t):
                s.add(TextGrid(rows, ("", "Published", "Your data"), (1, 2, 2)))
            s.add(TextGrid(idn.transit_notes(t)))
            if t.get("reasons"):
                s.add(bullets(t["reasons"]))
            if t.get("warnings"):
                s.add(NoteList(t["warnings"]))
            if t.get("reference_url"):
                s.add(self._link("Open the reference in your browser", t["reference_url"]))
        f = kit.Fold("How the star was looked up", memory="candidate.lookup")
        f.add(TextGrid(idn.overview(i)))
        s.add(f)
        for m in i.get("matches") or []:
            f = kit.Fold(idn.match_title(m), idn.match_facts(m)[0][1])
            f.add(TextGrid(idn.match_facts(m)))
            if m.get("url"):
                f.add(self._link("Open this entry in your browser", m["url"]))
            s.add(f)

    def _check_row(self, c: Candidate, s: Section, again: bool = False) -> None:
        """The button that asks the catalogues, with its last messages and whatever stands in its way."""
        if messages := self.catalogue_messages.get(c.id or -1, []):
            s.add(NoteList(messages, "info"))
        blocker = catalogue_blocker(c, self.ctx.settings.online_enabled)
        check = button("Check catalogues again" if again else "Check catalogues", self._check)
        check.setEnabled(blocker is None)
        settings = button("Turn on lookups", lambda: turn_on_lookups(self, self.ctx), "link")
        settings.setVisible(blocker is not None and sky_position(c) is not None and self.ctx.has_page("settings"))
        s.box.addLayout(row(check, settings, None))
        if blocker:
            s.add(label(blocker, "faint", wrap=True))

    def _links(self, c: Candidate, s: Section) -> None:
        from ..catalogues.links import links_for

        sky = sky_position(c)
        times = sorted(x.jd_utc_mid for x in c.sightings if x.jd_utc_mid is not None)
        links = links_for(*sky, times[len(times) // 2] if times else None) if sky else []
        if not links:
            return
        f = kit.Fold("Look it up by hand", fmt.count(len(links), "website"), memory="candidate.links")
        f.add(label("A link opens your browser and sends the sky coordinates to that site.", "faint", wrap=True))
        for name, url, enter in links:
            f.add(self._link(name, url))
            if enter:  # a line of its own, because it must be readable in full and can be copied
                f.add(label(f"Enter there: {enter}", "faint", wrap=True, selectable=True))
        s.add(f)

    @staticmethod
    def _link(name: str, url: str) -> QWidget:
        return button(name, lambda: QDesktopServices.openUrl(QUrl(url)), "link", tip=url)

    # ---- folded parts --------------------------------------------------------------------------
    def _folds(self, d: Detail) -> list[QWidget | None]:
        c = d.candidate
        return [
            self._maths(c),
            self._fold("Suggested follow-up", "next", c.follow_up, lambda: bullets(c.follow_up)),
            self._fold("Exposures", "exposures", c.sightings, lambda: self._sightings(c), seen_in(c)),
            self._log(d) if c.id is not None else None,
        ]

    @staticmethod
    def _fold(title: str, memory: str, items: Sequence[Any], build: Callable[[], QWidget], summary: str | None = None) -> QWidget | None:
        if not items:
            return None
        f = kit.Fold(title, str(len(items)) if summary is None else summary, memory=f"candidate.{memory}")
        f.add(build())
        return f

    @staticmethod
    def _statements(c: Candidate) -> QWidget | None:
        """One block per origin, so that a fact is never mistaken for a reading of it. Interpretations stand above."""
        groups = {p: [e.text for e in c.evidence if e.provenance == p] for p in Provenance}
        del groups[Provenance.INTERPRETATION]
        if c.category not in idn.IDENTIFIED:
            del groups[Provenance.CATALOGUE]  # already shown with the catalogues
        n = sum(map(len, groups.values()))
        if not n:
            return None
        f = kit.Fold("Evidence in detail", fmt.count(n, "statement"), memory="candidate.evidence")
        for p, texts in groups.items():
            if texts:
                f.add(kit.origin_tag(p))
                f.add(bullets(texts))
        return f

    def _sightings(self, c: Candidate) -> QWidget:
        model = RowsModel(sighting_columns(c, self.exposures))
        table = make_table(model)
        table.setAccessibleName("Exposures of this candidate")
        table.setToolTip("Double-click a row to open the exposure")
        for i, col in enumerate(model.columns):
            table.setColumnWidth(i, col.width)
        table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        model.setParent(table)  # the view does not keep its model alive
        model.set_rows(c.sightings)
        table.setFixedHeight(theme.ROW_H * min(8, len(c.sightings)) + 48)
        table.doubleClicked.connect(lambda i: self.open_sighting(model.rows[i.row()]))
        table.activated.connect(lambda i: self.open_sighting(model.rows[i.row()]))
        return table

    @staticmethod
    def _log(d: Detail) -> QWidget:
        notes = [h for h in d.history if h.action == "note"]
        f = kit.Fold("Notes and history", fmt.count(len(notes), "note") if notes else "No notes", is_open=bool(notes))
        for h in notes:
            f.add(label(h.detail, wrap=True, selectable=True))
            f.add(label(f"Note of {fmt.date_time(h.when, False)} UTC", "faint"))
        for h in d.history:
            if h.action != "note":
                f.add(label(f"{fmt.date_time(h.when, False)} UTC. {h.action.capitalize()}{': ' + h.detail if h.detail else ''}", "faint", wrap=True, selectable=True))
        return f

    # ---- links ---------------------------------------------------------------------------------
    def open_curve(self) -> None:
        if self.detail and self.ctx.has_page("lightcurves"):
            self.ctx.navigate("lightcurves", candidate_id=self.detail.candidate.id)

    def open_image(self) -> None:
        if self.detail and (s := first_position(self.detail.candidate)):
            self.open_sighting(s)

    def open_sighting(self, s: Any) -> None:
        if self.detail is None or not self.ctx.has_page("viewer"):
            return
        kwargs: dict[str, Any] = {"exposure_id": s.exposure_id}
        if self.detail.candidate.id is not None:
            kwargs["candidate_id"] = self.detail.candidate.id
        if s.x is not None and s.y is not None:
            kwargs.update(x=s.x, y=s.y)
        self.ctx.navigate("viewer", **kwargs)


def kind_and_state(c: Candidate) -> str:
    """ "Possible cosmic-ray event. Dismissed: thin cloud"."""
    if c.id is None:
        return "Too uncertain to be listed"
    state = fmt.STATUS_LABELS.get(c.status, c.status) + (f": {c.status_reason}" if c.status_reason else "")
    return f"{names.kind_name(c.category)}. {state}"
