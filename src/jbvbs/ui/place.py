"""The field in which the user says where they are, and the question whether the application may look things up online."""

from __future__ import annotations

from functools import cache

from PySide6.QtCore import QStringListModel, Qt, Signal
from PySide6.QtWidgets import QCompleter, QLineEdit, QWidget

from ..planning import towns
from .context import AppContext
from .widgets import confirm, inform

UNKNOWN = "That town is not in the list. Try the nearest larger one, or enter latitude and longitude."
LOOKUPS = (
    "Many pages need lists and pictures from public astronomy services: the Sun today, known variable stars and planets, the space station, "
    "the names of what is in your picture.\n\n"
    "Most of it is the same for everybody. To name something, its place in the sky is sent, or the middle of your picture; for findings of an analysis also the time they were seen. "
    "Your pictures, file names, name and place on Earth are never sent.\n\n"
    "You can switch it off again in Settings, under Online lookups. That page also lists who gets what."
)


@cache
def _titles() -> QStringListModel:
    """One for all fields: the list is long."""
    return QStringListModel([t.title for t in towns.towns()])


class TownField(QLineEdit):
    """A town, with suggestions while typing, or two coordinates."""

    found = Signal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.setAccessibleName("Town, or latitude and longitude")
        self.setPlaceholderText("Town, or latitude and longitude")
        self.setMinimumWidth(300)
        hints = QCompleter(_titles(), self)
        hints.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        hints.setFilterMode(Qt.MatchFlag.MatchStartsWith)
        hints.setMaxVisibleItems(8)
        hints.activated.connect(lambda _t: self.tell())
        self.setCompleter(hints)

    def place(self) -> tuple[float, float] | None:
        text = self.text()
        town = towns.find(text)
        return (town.lat, town.lon) if town else towns.coordinates(text)

    def tell(self) -> None:
        if (at := self.place()) is not None:
            self.found.emit(*at)


def turn_on_lookups(parent: QWidget, ctx: AppContext, text: str = LOOKUPS) -> bool:
    """Asks, and switches the setting on. Every page hears of it through ``settings_changed``."""
    if not confirm(parent, "Turn on online lookups?", text, "Turn on lookups"):
        return False
    cfg = ctx.settings
    cfg.online_enabled = True
    try:
        cfg.save()
    except OSError as exc:
        cfg.online_enabled = False
        inform(parent, "The setting could not be saved", f"{exc.strerror}. Check that the data folder is writable.")
        return False
    ctx.settings_changed.emit()
    return True
