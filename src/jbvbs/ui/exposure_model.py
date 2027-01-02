"""Table model for exposures: filters and sorts thousands of index records without a proxy model."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor

from ..core.models import Exposure, Run
from . import format as fmt
from . import icons, theme
from .widgets import Index, plain_tip, sort_missing_last

RATINGS = {"good": "Good", "check": "To check", "poor": "Poor"}


@dataclass
class Extra:
    """What the table shows beside the exposure records themselves."""

    sessions: dict[int, str] = field(default_factory=dict)
    star_size: dict[int, float] = field(default_factory=dict)  # exposure id -> pixels, from the latest Camera and sharpness
    rating: dict[int, str] = field(default_factory=dict)  # exposure id -> good, check or poor, as stored
    sky: dict[int, float] = field(default_factory=dict)  # exposure id -> stored value of the empty sky, from the same run
    number: dict[int, int] = field(default_factory=dict)  # exposure id -> its place in a run, from 1
    note: dict[int, str] = field(default_factory=dict)  # exposure id -> why it cannot be shown


def measured_by(runs: Iterable[Run], extra: Extra) -> None:
    """Fill in what the latest finished Camera and sharpness measured. ``runs`` are newest first."""
    checked = next((r for r in runs if r.engine == "forensics" and r.status == "completed"), None)
    for r in checked.tables.get("frames", []) if checked else []:
        for key, into in (("fwhm_px", extra.star_size), ("sky_adu", extra.sky)):
            if isinstance(r.get(key), (int, float)) and not fmt.missing(r[key]):
                into[r["exposure_id"]] = r[key]
        extra.rating[r["exposure_id"]] = r.get("quality") or ""


FILTERS: dict[str, tuple[str, Callable[[Exposure, Extra], bool]]] = {
    "all": ("All exposures", lambda e, x: True),
    "included": ("Used in analysis", lambda e, x: not e.excluded and e.is_light),
    "excluded": ("Excluded by you", lambda e, x: e.excluded),
    "issues": ("With header issues", lambda e, x: bool(e.issues)),
    "check": ("Rated to check or poor", lambda e, x: x.rating.get(e.id or 0) in ("check", "poor")),
    "light": ("Light exposures", lambda e, x: e.image_type == "light"),
    "unknown": ("Type not labelled", lambda e, x: e.image_type == "unknown"),
    "calibration": ("Darks, flats and bias", lambda e, x: not e.is_light),
}
ALL_SESSIONS = -1
NO_SESSION = -2


@dataclass(frozen=True, slots=True)
class Column:
    key: str
    title: str
    text: Callable[[Exposure, Extra], str]
    sort: Callable[[Exposure, Extra], Any]
    right: bool = False
    width: int = 110
    shown: bool = False  # at first; the Columns menu changes it
    tip: str = ""


def status(e: Exposure) -> str:
    if e.excluded:
        return f"Excluded: {e.exclude_reason}" if e.exclude_reason else "Excluded"
    if not e.is_light:
        return f"Not analysed: {fmt.IMAGE_TYPE_LABELS.get(e.image_type, e.image_type).lower()}"
    return f"Used, {fmt.count(len(e.issues), 'issue')}" if e.issues else "Used"


def _star_size(e: Exposure, x: Extra) -> str:
    value = x.star_size.get(e.id or 0)
    return "Not measured" if value is None else f"{value:.1f} px"


COLUMNS: tuple[Column, ...] = (
    Column("start", "Start (UTC)", lambda e, x: fmt.date_time(e.date_obs), lambda e, x: e.date_obs, width=150, shown=True),
    Column("exposure", "Exposure", lambda e, x: fmt.with_unit(e.exposure_s, "s"), lambda e, x: e.exposure_s, True, 96, True,
           "Exposure time"),
    Column("status", "Status", lambda e, x: status(e), lambda e, x: status(e), width=210, shown=True),
    Column("star_size", "Star size", _star_size, lambda e, x: x.star_size.get(e.id or 0), True, 124, True,
           "Typical width of the stars (FWHM) in pixels, measured by Camera and sharpness. Smaller is sharper."),
    Column("rating", "Rating", lambda e, x: RATINGS.get(x.rating.get(e.id or 0, ""), "Not measured"),
           lambda e, x: {"good": 0, "check": 1, "poor": 2}.get(x.rating.get(e.id or 0, "")), width=128,
           tip="As rated by Camera and sharpness"),
    Column("filter", "Filter", lambda e, x: e.filter or fmt.NOT_RECORDED, lambda e, x: e.filter),
    Column("type", "Type", lambda e, x: fmt.IMAGE_TYPE_LABELS.get(e.image_type, e.image_type), lambda e, x: e.image_type,
           width=100),
    Column("object", "Object", lambda e, x: e.object_name or fmt.NOT_RECORDED, lambda e, x: e.object_name, width=120),
    Column("session", "Session", lambda e, x: x.sessions.get(e.session_id or 0, "None"),
           lambda e, x: x.sessions.get(e.session_id or 0), width=170),
    Column("gain", "Gain", lambda e, x: fmt.number(e.gain), lambda e, x: e.gain, True, 96),
    Column("temperature", "Sensor temp.", lambda e, x: fmt.with_unit(e.ccd_temp, "°C", 3), lambda e, x: e.ccd_temp, True, 116),
    Column("camera", "Camera", lambda e, x: e.camera or fmt.NOT_RECORDED, lambda e, x: e.camera, width=160),
    Column("file", "File", lambda e, x: e.name, lambda e, x: e.name, width=280, shown=True),
)  # fmt: skip
AT = {c.key: i for i, c in enumerate(COLUMNS)}
_MISSING = (fmt.NOT_RECORDED, "Not measured", "None")


class ExposureModel(QAbstractTableModel):
    def __init__(self, columns: Sequence[Column] = COLUMNS) -> None:
        super().__init__()
        self.columns = columns
        self._at = {c.key: i for i, c in enumerate(columns)}
        self._all: list[Exposure] = []
        self._rows: list[Exposure] = []
        self.extra = Extra()
        self._filter: tuple[str, str, int] = ("", "all", ALL_SESSIONS)
        self._sort: tuple[int, bool] = (self._at["start"], False)
        self._mono = theme.mono_font()
        self._tabular = theme.ui_font(13, tabular=True)
        self._faint, self._warn = QColor(theme.TEXT_FAINT), QColor(theme.WARN)
        self._marks = {
            "used": icons.pixmap("check", theme.TEXT_FAINT, 14),
            "excluded": icons.pixmap("close", theme.WARN, 14),
            "issues": icons.pixmap("warning", theme.WARN, 14),
        }

    # ---- content -------------------------------------------------------------------------------
    @property
    def total(self) -> int:
        return len(self._all)

    @property
    def everything(self) -> list[Exposure]:
        """All exposures of the dataset, whatever the filter shows."""
        return self._all

    @property
    def rows(self) -> list[Exposure]:
        return self._rows

    def set_exposures(self, exposures: Iterable[Exposure], extra: Extra | None = None) -> None:
        self.beginResetModel()
        self._all, self.extra = list(exposures), extra or Extra()
        self._rebuild()
        self.endResetModel()

    def set_filter(self, text: str = "", kind: str = "all", session: int = ALL_SESSIONS) -> None:
        self.beginResetModel()
        self._filter = (text.strip().casefold(), kind, session)
        self._rebuild()
        self.endResetModel()

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if not 0 <= column < len(self.columns):
            return
        self.layoutAboutToBeChanged.emit()
        old = self.persistentIndexList()
        ids = [self._rows[i.row()].id for i in old]
        self._sort = (column, order == Qt.SortOrder.DescendingOrder)
        self._rows = self._sorted(self._rows)
        where = {e.id: n for n, e in enumerate(self._rows)}
        self.changePersistentIndexList(
            old, [self.index(where[i], o.column()) for i, o in zip(ids, old, strict=True)]
        )
        self.layoutChanged.emit()

    def _sorted(self, rows: list[Exposure]) -> list[Exposure]:
        column, descending = self._sort
        return sort_missing_last(rows, lambda e: self.columns[column].sort(e, self.extra), descending)

    def _rebuild(self) -> None:
        text, kind, session = self._filter
        keep = FILTERS[kind][1]
        rows = [e for e in self._all if keep(e, self.extra)]
        if session == NO_SESSION:
            rows = [e for e in rows if e.session_id is None]
        elif session != ALL_SESSIONS:
            rows = [e for e in rows if e.session_id == session]
        for word in text.split():
            rows = [
                e
                for e in rows
                if any(
                    word in v.casefold()
                    for v in (e.name, e.object_name, e.filter, e.camera, e.exclude_reason, e.date_obs)
                    if v
                )
            ]
        self._rows = self._sorted(rows)

    def row_of(self, exposure_id: int) -> int | None:
        return next((n for n, e in enumerate(self._rows) if e.id == exposure_id), None)

    # ---- Qt interface --------------------------------------------------------------------------
    def rowCount(self, parent: Index = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent: Index = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.columns)

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        if orientation is Qt.Orientation.Horizontal and 0 <= section < len(self.columns):
            if role == Qt.ItemDataRole.DisplayRole:
                return self.columns[section].title
            if role == Qt.ItemDataRole.ToolTipRole:
                return self.columns[section].tip or None
            if role == Qt.ItemDataRole.TextAlignmentRole and self.columns[section].right:
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def data(self, index: Index, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not (0 <= index.row() < len(self._rows) and 0 <= index.column() < len(self.columns)):
            return None
        e, c = self._rows[index.row()], self.columns[index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            return c.text(e, self.extra)
        if role == Qt.ItemDataRole.DecorationRole and c.key == "status":
            return self._marks["excluded" if e.excluded else "issues" if e.issues else "used"] if e.is_light or e.excluded else None
        if role == Qt.ItemDataRole.ToolTipRole:
            if c.key == "file":
                return plain_tip(e.path)
            return plain_tip("\n".join([status(e), *e.issues])) if c.key == "status" and (e.issues or e.excluded) else None
        if role == Qt.ItemDataRole.TextAlignmentRole and c.right:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.FontRole:
            return self._mono if c.key == "file" else self._tabular
        if role == Qt.ItemDataRole.ForegroundRole:
            if c.key == "status":
                return self._warn if e.excluded or e.issues else self._faint
            if e.excluded or c.text(e, self.extra) in _MISSING:
                return self._faint
        return None
