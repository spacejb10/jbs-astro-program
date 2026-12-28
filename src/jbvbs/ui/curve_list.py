"""The list of stars beside the light curves: one row per star, from the latest results, one run or a whole measurement."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QItemSelectionModel, QSize, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QComboBox, QLineEdit, QWidget

from ..core.models import Candidate, LightCurve, Run
from ..reporting import curves as cv
from . import format as fmt
from . import kit, theme
from .choices import usual_order
from .curve_plot import MAX_CURVES, star_name
from .names import display_title, module_name
from .rows import RowColumn, RowsModel
from .widgets import column, label, make_table, plain_tip, row

LATEST, RUN, SET = "latest", "run", "set"  # kinds of source
CANDIDATE, CHECK, COMPARISON = "Candidate", "Check", "Comparison"
_ROLE_ORDER = {CANDIDATE: 0, COMPARISON: 1, CHECK: 2}
_ROLE_TIPS = {
    CANDIDATE: "A finding belongs to this star",
    CHECK: "Shown to judge how precise the measurements are. No dip was found in it.",
    COMPARISON: "The brightness of the other stars is measured against stars like this one",
    "": "Measured, with nothing special about it",
}
Source = tuple[str, Any]


@dataclass(slots=True)
class Entry:
    """One line of the star list: a stored curve, or a star of a photometry set."""

    key: tuple[Any, ...]
    name: str
    x: float | None
    y: float | None
    brightness: float | None = None
    rms: float | None = None
    expected: float | None = None
    n: int = 0
    note: str = ""
    row: int | None = None  # row of the photometry set
    star_id: int | None = None
    curve: LightCurve | None = None
    candidate: Candidate | None = None
    distance: float | None = None
    role: str = ""
    slot: int | None = None  # its place in the graph

    @property
    def title(self) -> str:
        """The name of the finding when there is one, so that a star has the same name on every page."""
        return display_title(self.candidate) if self.candidate else self.name


def parse_pixel(text: str) -> tuple[float, float] | None:
    """ "1024, 887" as raw pixel coordinates."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[,;\s]\s*(\d+(?:\.\d+)?)\s*", text)
    return (float(m[1]), float(m[2])) if m else None


def distance(e: Entry, at: tuple[float, float] | None) -> float | None:
    return math.hypot(e.x - at[0], e.y - at[1]) if at and e.x is not None and e.y is not None else None


def matches(e: Entry, words: Sequence[str]) -> bool:
    where = f" {e.x:.0f} {e.y:.0f}" if e.x is not None and e.y is not None else ""
    text = f"{e.name} {e.title} {e.role} {e.note}{where}".casefold()
    return all(w in text for w in words)


def stored_entry(lc: LightCurve, cand: Candidate | None, same_star: bool = False) -> Entry:
    """``same_star``: a finding belongs to this star, but was made from another run's curve."""

    def stat(name: str) -> float | None:
        v = lc.stats.get(name)
        return float(v) if isinstance(v, (int, float)) and not fmt.missing(v) else None

    values = [v for v in lc.aux.get("raw_flux", []) if v is not None]
    middle = sorted(values)[len(values) // 2] if values else None
    n = sum(1 for f in lc.rel_flux if f is not None)
    if cand or same_star:
        role = CANDIDATE
    elif lc.label.startswith("Precision check"):
        role = CHECK
    else:
        role = COMPARISON if lc.stats.get("is_comparison_star") == "yes" else ""
    note = f"{cand.uid}, run {lc.run_id}" if cand else f"Run {lc.run_id}"
    return Entry(("stored", lc.id), star_name(lc), lc.x, lc.y, middle, stat("rms"), stat("expected_rms"), n, note,
                 curve=lc, candidate=cand, role=role)  # fmt: skip


def in_order(entries: Iterable[Entry]) -> list[Entry]:
    """Findings first, then comparison stars, then checks, each by the number of the star."""

    def number(e: Entry) -> tuple[int, str]:
        m = re.search(r"\d+", e.name)
        return (int(m[0]) if m else 10**9, e.name)

    return sorted(entries, key=lambda e: (_ROLE_ORDER.get(e.role, 3), number(e)))


def latest_per_star(entries: Iterable[Entry]) -> list[Entry]:
    """One row per star: the curve its finding was made from, otherwise the newest one. Expects the newest first."""
    out: dict[str, Entry] = {}
    findings: list[Entry] = []
    for e in entries:
        if e.candidate is not None:
            findings.append(e)
        elif e.curve is not None:
            out.setdefault(e.curve.key, e)
    taken = {e.curve.key for e in findings if e.curve is not None}
    return in_order([*findings, *(e for k, e in out.items() if k not in taken)])


def sources(entries: Sequence[Entry], runs: Sequence[Run], sets: Sequence[tuple[str, Any]]) -> list[tuple[Source, str]]:
    out: list[tuple[Source, str]] = []
    if entries:
        out.append(((LATEST, ""), f"Latest results, {fmt.count(len(latest_per_star(entries)), 'star')}"))
    for key, _path in sets:
        out.append(((SET, key), "All measured stars" + (f", {key}" if len(sets) > 1 else "")))
    known = {r.id: r for r in runs}
    for rid in sorted({e.curve.run_id for e in entries if e.curve and e.curve.run_id is not None}, reverse=True):
        r = known.get(rid)
        out.append(((RUN, rid), f"Run {rid}" + (f", {module_name(r.engine)}, {fmt.short_time(r.started)}" if r else "")))
    return out


def _percent(v: float | None) -> str:
    return "–" if v is None or fmt.missing(v) else f"{100 * v:.2f} %"


def _mark(e: Entry) -> QPixmap | None:
    """The colour of this star in a graph that shows several."""
    if e.slot is None:
        return None
    pm = QPixmap(20, 20)
    pm.fill(theme.PLOT_SERIES[e.slot])
    pm.setDevicePixelRatio(2)
    return pm


def _tip(e: Entry) -> str:
    lines = [e.title, *([e.name] if e.title != e.name else []), e.note]
    if e.x is not None and e.y is not None:
        lines.append(f"Pixel {e.x:.0f}, {e.y:.0f} of the reference exposure")
    return "\n".join(t for t in lines if t)


COLUMNS = (
    RowColumn("Star", lambda e: e.name, lambda e: e.star_id if e.star_id is not None else e.name, width=74, tip=_tip, icon=_mark),
    RowColumn("Role", lambda e: e.role, width=106, tip=lambda e: _ROLE_TIPS.get(e.role, "")),
    RowColumn("Scatter", lambda e: _percent(e.rms), lambda e: e.rms, right=True, width=68,
              tip=lambda e: f"How much the measured brightness scatters, calculated. Expected from noise alone: {_percent(e.expected)}"),
    RowColumn("Distance", lambda e: "" if e.distance is None else f"{e.distance:.0f} px", lambda e: e.distance, right=True, width=74,
              tip=lambda _e: "Pixels from the position typed above"),
    RowColumn("Brightness", lambda e: "–" if e.brightness is None else f"{e.brightness:,.0f}", lambda e: e.brightness, right=True, width=88,
              tip=lambda _e: "Median light of the star without the sky, in the camera's own units (ADU), calculated"),
    RowColumn("Used", lambda e: f"{e.n:,}", lambda e: e.n, right=True, width=54, tip=lambda _e: "Exposures with a measurement"),
    RowColumn("x", lambda e: "" if e.x is None else f"{e.x:.0f}", lambda e: e.x, right=True, width=54,
              tip=lambda _e: "Pixel in the reference exposure"),
    RowColumn("y", lambda e: "" if e.y is None else f"{e.y:.0f}", lambda e: e.y, right=True, width=54,
              tip=lambda _e: "Pixel in the reference exposure"),
)  # fmt: skip
DISTANCE = 3
EXTRA = {"Brightness": (4,), "Exposures used": (5,), "Pixel position": (6, 7)}


class StarList(QWidget):
    """Tells the page which stars are selected and which source was chosen. Reads nothing itself."""

    selection_changed = Signal()
    source_chosen = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[Entry] = []
        self.setMinimumWidth(200)
        self.source_box = QComboBox()
        self.source_box.setAccessibleName("Which measurements are listed")
        self.source_box.setToolTip("The latest results, the results of one run, or every star that was measured")
        self.source_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.source_box.activated.connect(self._source_picked)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Star, or pixel x, y")
        self.search.setToolTip("Type a part of the name or role. Two numbers, for example 1024, 887, list the stars nearest to that pixel first.")
        self.search.setAccessibleName("Search the stars, or sort them by distance to a pixel")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        shown = kit.recall("curves.columns", [])
        self.more = kit.more_button([(name, lambda on, n=name: self._show_column(n, on), name in shown) for name in EXTRA], "Columns of this list")
        self.model = RowsModel(COLUMNS)
        self.table = make_table(self.model)
        self.table.setAccessibleName("Stars")
        for i, c in enumerate(COLUMNS):
            self.table.setColumnWidth(i, c.width)
        self.table.setColumnHidden(DISTANCE, True)
        for name, places in EXTRA.items():
            for i in places:
                self.table.setColumnHidden(i, name not in shown)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table.setMinimumWidth(160)
        self.table.selectionModel().selectionChanged.connect(self._selected)
        self.note = label(role="faint", wrap=True)
        search_row = row(self.search, self.more, spacing=theme.S1)
        search_row.setStretch(0, 1)
        head = column(self.source_box, search_row, margins=(theme.S3, theme.S3, theme.S2, theme.S2))
        foot = column(self.note, margins=(theme.S3, theme.S2, theme.S3, theme.S2))
        lay = column(head, self.table, foot, spacing=0)
        lay.setStretch(1, 1)
        self.setLayout(lay)

    def sizeHint(self) -> QSize:
        return QSize(256, 300)

    # ---- filling -------------------------------------------------------------------------------
    def set_sources(self, items: Sequence[tuple[Source, str]]) -> None:
        self.source_box.blockSignals(True)
        self.source_box.clear()
        for source, text in items:
            self.source_box.addItem(text, source)
            self.source_box.setItemData(self.source_box.count() - 1, plain_tip(text), Qt.ItemDataRole.ToolTipRole)
        self.source_box.blockSignals(False)

    def available(self) -> list[Source]:
        return [tuple(self.source_box.itemData(i)) for i in range(self.source_box.count())]  # type: ignore[misc]

    def show_source(self, source: Source) -> None:
        if source in (found := self.available()):
            self.source_box.setCurrentIndex(found.index(source))

    def set_entries(self, entries: list[Entry], wanted: Iterable[tuple[Any, ...]] = ()) -> None:
        """List these stars and select the wanted ones, or the first."""
        self.entries = entries
        keys = set(wanted)
        self._filter()
        self.select([n for n, e in enumerate(self.model.rows) if e.key in keys] or ([0] if self.model.rows else []))

    def select(self, rows: Sequence[int], tell: bool = True) -> None:
        m = self.table.selectionModel()
        m.blockSignals(True)
        m.clearSelection()
        for n in rows:
            m.select(self.model.index(n, 0), QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
        if rows:
            m.setCurrentIndex(self.model.index(rows[0], 0), QItemSelectionModel.SelectionFlag.NoUpdate)
        m.blockSignals(False)
        self.table.viewport().update()
        if rows:
            self.table.scrollTo(self.model.index(rows[0], 0))
        if tell:
            self.selection_changed.emit()

    def selected(self) -> list[Entry]:
        return [self.model.rows[i.row()] for i in self.table.selectionModel().selectedRows()]

    def mark(self, drawn: Sequence[Entry]) -> None:
        """Show in the list which colour each star has in the graph."""
        several = 1 < len(drawn) <= 3
        for e in self.entries:
            e.slot = next((n for n, d in enumerate(drawn) if d.key == e.key), None) if several else None
        self.table.viewport().update()

    # ---- the controls --------------------------------------------------------------------------
    def _selected(self) -> None:
        self.selection_changed.emit()

    def _source_picked(self, i: int) -> None:
        self.source_chosen.emit(tuple(self.source_box.itemData(i)))

    def _show_column(self, name: str, on: bool) -> None:
        for i in EXTRA[name]:
            self.table.setColumnHidden(i, not on)
        shown = [n for n in kit.recall("curves.columns", []) if n != name]
        kit.remember("curves.columns", [*shown, name] if on else shown)

    def _filter(self, _text: str = "") -> None:
        at = parse_pixel(self.search.text())
        words = [] if at else self.search.text().casefold().split()
        kept = {e.key for e in self.selected()}
        for e in self.entries:
            e.distance = distance(e, at)
        rows = [e for e in self.entries if matches(e, words)]
        if at:
            usual_order(self.table)
            rows.sort(key=lambda e: math.inf if e.distance is None else e.distance)
        self.table.setColumnHidden(DISTANCE, at is None)
        self.model.set_rows(rows)
        self.select([n for n, e in enumerate(self.model.rows) if e.key in kept], tell=False)
        total = len(self.entries)
        if not total:
            self.note.setText("No stars to list.")
        elif not rows:
            self.note.setText("No star matches the search.")
        else:
            text = fmt.count(total, "star") if len(rows) == total else f"{len(rows):,} of {fmt.count(total, 'star')}"
            self.note.setText(f"{text}. Hold Ctrl to compare up to {MAX_CURVES}.")


def set_entries(phot: Any, group: str, path: str, candidates: Iterable[Candidate]) -> list[Entry]:
    """Every star of a stored measurement. Slow for many stars: call it from a background thread."""
    found = {c.lightcurve_key: c for c in candidates if c.lightcurve_key}
    out = []
    for s in cv.star_rows(phot):
        c = found.get(f"{group}:star{s.star_id}")
        out.append(Entry((SET, group, path, s.star_id), f"Star {s.star_id}", s.x, s.y, s.brightness, s.rms, s.expected, s.n_used,
                         f"See {c.uid} in the latest results" if c else "", row=s.row, star_id=s.star_id,
                         role=CANDIDATE if c else COMPARISON if s.comparison else ""))  # fmt: skip
    return out
