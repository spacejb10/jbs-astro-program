"""The list of candidates with similar findings folded into one line, so that nobody faces a list of 79."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QModelIndex, Qt

from ..core.models import Candidate, Category
from . import icons, kit, names
from .rows import RowColumn, RowsModel
from .widgets import Index

GROUP_FROM = 4  # fewer than this are quicker to read one by one
_ORDER = {"high": 0, "medium": 1, "low": 2}
_CHANGING = re.compile(r" (?:near|at) \(\d+, \d+\)| of \d+ pixels?\b| and \d+ more\b")

Key = tuple[Any, ...]


@dataclass(slots=True, eq=False)
class Group:
    """One line that stands for several findings. The strongest is the first member."""

    key: Key
    title: str
    is_open: bool = False
    members: list[Candidate] = field(default_factory=list)

    @property
    def quality(self) -> str:
        return min((c.quality for c in self.members), key=lambda q: _ORDER.get(q, 9))


def is_uncertain(c: Candidate) -> bool:
    """A line that a run could not decide on. It is shown on request only and has no number."""
    return bool(c.extra.get("uncertain"))


def is_stale(c: Candidate, newest: Mapping[str, int]) -> bool:
    """The module that found it has completed a later run which did not list it again. ``newest``: run of each module."""
    return c.run_id is not None and newest.get(c.engine or "", 0) > c.run_id


def row_key(r: Candidate | Group) -> Any:
    return r.key if isinstance(r, Group) else r.id if r.id is not None else r.dedupe_key


def members_of(r: Candidate | Group) -> list[Candidate]:
    return r.members if isinstance(r, Group) else [r]


def kind_of(c: Candidate) -> str:
    """The title without what differs between similar findings: file, place, counts."""
    title = names.display_title(c)
    if title != c.title:
        return title  # a star with a name is no longer one of many
    title = _CHANGING.sub("", names.split_file(title)[0])
    return names.kind_name(c.category) if re.search(r"\d", title) else title


def group_key(c: Candidate, newest: Mapping[str, int]) -> Key:
    if is_stale(c, newest):
        return ("stale", c.category)
    # Hits are listed by size, and a strong trail must never hide among weak ones.
    return (is_uncertain(c), c.category, kind_of(c), "" if c.category == Category.COSMIC_RAY else c.quality)


def arrange(items: Sequence[Candidate], opened: set[Key], newest: Mapping[str, int]) -> list[Candidate | Group]:
    """Groups stand where their first member stood. What a newer run no longer lists comes last."""
    found: dict[Key, list[Candidate]] = {}
    for c in items:
        found.setdefault(group_key(c, newest), []).append(c)
    out: list[Candidate | Group] = []
    for key, members in sorted(found.items(), key=lambda kv: kv[0][0] == "stale"):
        if len(members) < GROUP_FROM:
            out += members
            continue
        title = f"{names.kind_name(members[0].category)}, not found again" if key[0] == "stale" else kind_of(members[0])
        out.append(Group(key, title, key in opened, members))
        if key in opened:
            out += members
    return out


class GroupedModel(RowsModel):
    """``items`` are the candidates in order, ``rows`` what the table shows: candidates and groups."""

    def __init__(self, columns: Sequence[RowColumn]):
        super().__init__(columns)
        self.items: list[Candidate] = []
        self.opened: set[Key] = set()
        self.newest: dict[str, int] = {}

    def set_rows(self, rows: Sequence[Any]) -> None:
        self.beginResetModel()
        self.items = self._sorted(list(rows))
        self.rows = arrange(self.items, self.opened, self.newest)
        self.endResetModel()

    def toggle(self, group: Group) -> None:
        self.opened ^= {group.key}
        self.set_rows(self.items)

    def reveal(self, candidate_id: int) -> int | None:
        """The row of a candidate, after opening the group it is in. None when it is not in the list."""
        c = next((c for c in self.items if c.id == candidate_id), None)
        if c is None:
            return None
        if not any(r is c for r in self.rows):
            self.opened.add(group_key(c, self.newest))
            self.set_rows(self.items)
        return next(n for n, r in enumerate(self.rows) if r is c)

    def data(self, index: Index, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        g = self.rows[index.row()] if 0 <= index.row() < len(self.rows) else None
        if not isinstance(g, Group):
            return super().data(index, role)
        column = index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return {0: f"{len(g.members):,} similar", 1: g.title, 2: kit.EVIDENCE_WORDS.get(g.quality, g.quality)}.get(column, "")
        if role == Qt.ItemDataRole.DecorationRole:
            if column == 0:
                return icons.icon("chevron-down" if g.is_open else "chevron-right")
            return kit.evidence_pixmap(g.quality) if column == 2 else None
        if role == Qt.ItemDataRole.ToolTipRole:
            return "Click to close this group" if g.is_open else "Click to see each of them"
        if role == Qt.ItemDataRole.FontRole:
            return self._tabular
        return None

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if not 0 <= column < len(self.columns):
            return
        self.layoutAboutToBeChanged.emit()
        old = self.persistentIndexList()
        keys = [row_key(self.rows[i.row()]) for i in old]
        self._sort = (column, order == Qt.SortOrder.DescendingOrder)
        self.items = self._sorted(self.items)
        self.rows = arrange(self.items, self.opened, self.newest)
        where = {row_key(r): n for n, r in enumerate(self.rows)}
        new = [self.index(where[k], o.column()) if k in where else QModelIndex() for k, o in zip(keys, old, strict=True)]
        self.changePersistentIndexList(old, new)
        self.layoutChanged.emit()
