"""Where the Great Red Spot is. It drifts through the clouds, so its place is always kept with the date it holds for."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime

from ..core import paths
from ..core.errors import InsufficientData

LIST_URL = "https://www.projectpluto.com/grs_lon.txt"  # measured by JUPOS, collected by Project Pluto
OLD_AFTER = 180  # days
BADLY_OLD_AFTER = 365
WANDERS = 1.0  # degrees a month by which it strays from a steady drift, seen in the list since 2010
MINUTES_PER_DEGREE = 9.925 * 60 / 360


@dataclass(frozen=True, slots=True)
class Spot:
    longitude: float  # degrees west, System II
    on: str  # date, year-month-day
    drift: float  # degrees a year
    source: str

    def at(self, jd: float) -> float:
        return (self.longitude + self.drift * self.age(jd) / 365.25) % 360

    def age(self, jd: float) -> float:
        """Days since it was there."""
        return jd - (date.fromisoformat(self.on).toordinal() + 1721424.5)

    def old(self, jd: float) -> bool:
        return self.age(jd) > OLD_AFTER

    def badly_old(self, jd: float) -> bool:
        return self.age(jd) > BADLY_OLD_AFTER

    def minutes_off(self, jd: float) -> int:
        """By how much the times may be wrong, to five minutes."""
        return max(5, round(max(2.0, abs(self.age(jd)) / 30.4 * WANDERS) * MINUTES_PER_DEGREE / 5) * 5)


DEFAULT = Spot(91.0, "2026-06-01", 21.0, "Sky & Telescope, from JUPOS measurements")


def file():
    return paths.home() / "red spot.json"


def load() -> Spot:
    try:
        raw = json.loads(file().read_text(encoding="utf-8"))
        spot = Spot(float(raw["longitude"]), str(raw["on"]), float(raw["drift"]), str(raw["source"])[:120])
        date.fromisoformat(spot.on)
    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT
    good = 0 <= spot.longitude < 360 and abs(spot.drift) <= 200
    # a position that came with a newer version of the application replaces an older one
    return spot if good and spot.on >= DEFAULT.on else DEFAULT


def save(spot: Spot) -> None:
    tmp = file().with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(spot), indent=2), encoding="utf-8")
    tmp.replace(file())


def checked(longitude: str, on: str, today: date | None = None) -> Spot:
    """A position typed in by hand. Raises InsufficientData with what is wrong."""
    try:
        lon = float(longitude.strip().replace(",", ".").rstrip("°"))
    except ValueError:
        lon = math.nan
    if not 0 <= lon <= 360:
        raise InsufficientData("The longitude must be a number from 0 to 360.")
    try:
        day = date.fromisoformat(on.strip())
    except ValueError:
        raise InsufficientData("Write the date as year-month-day, for example 2026-12-27.") from None
    if day > (today or datetime.now(UTC).date()):
        raise InsufficientData("The date lies in the future. Enter the day on which it was measured.")
    if day < date(2020, 1, 1):
        raise InsufficientData("That is too long ago to be of use.")
    return Spot(lon % 360, day.isoformat(), DEFAULT.drift, "Entered by you")


def read_list(text: str, today: date) -> Spot:
    """The newest measured line of Project Pluto's list. Its first line lies a thousand years ahead and is no measurement."""
    for line in text.splitlines():
        p = line.split()
        if len(p) < 4 or not all(x.lstrip("-").isdigit() for x in p[:3]):
            continue
        try:
            day, lon = date(*(int(x) for x in p[:3])), float(p[3])
        except ValueError:
            continue
        if day <= today:
            return Spot(lon % 360, day.isoformat(), DEFAULT.drift, "JUPOS measurements, collected by Project Pluto")
    raise InsufficientData("The answer holds no position of the Red Spot.")
