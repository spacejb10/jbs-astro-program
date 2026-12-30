"""What a camera behind a telescope covers, so that nobody has to look up a sensor.

The set-up comes from the user's own exposures, which name pixel size, picture size and focal length, or from a short list of cameras.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from ..core.models import Exposure
from .tonight import Field

OVERLAP = 0.15  # of two neighbouring pictures of a mosaic
MOST_PANELS = 8  # in one direction


@dataclass(frozen=True, slots=True)
class Camera:
    name: str
    width: int
    height: int
    pixel: float  # micrometres
    focal: float | None = None  # mm, where the telescope is built in


CAMERAS = (
    Camera("ZWO ASI585, Uranus-C, SV705C (IMX585)", 3840, 2160, 2.9),
    Camera("ZWO ASI533, QHY533, Ares (IMX533)", 3008, 3008, 3.76),
    Camera("ZWO ASI2600, QHY268, Poseidon (IMX571, APS-C)", 6248, 4176, 3.76),
    Camera("ZWO ASI6200, QHY600 (IMX455, full frame)", 9576, 6388, 3.76),
    Camera("ZWO ASI2400 (IMX410, full frame)", 6072, 4042, 5.94),
    Camera("ZWO ASI294, QHY294 (IMX294)", 4144, 2822, 4.63),
    Camera("ZWO ASI1600, QHY163 (MN34230)", 4656, 3520, 3.8),
    Camera("ZWO ASI183, QHY183 (IMX183)", 5496, 3672, 2.4),
    Camera("ZWO ASI071 (IMX071, APS-C)", 4944, 3284, 4.78),
    Camera("ZWO ASI676 (IMX676)", 3552, 3552, 2.0),
    Camera("ZWO ASI678 (IMX678)", 3840, 2160, 2.0),
    Camera("ZWO ASI662 (IMX662)", 1920, 1080, 2.9),
    Camera("ZWO ASI178 (IMX178)", 3096, 2080, 2.4),
    Camera("ZWO ASI174 (IMX174)", 1936, 1216, 5.86),
    Camera("ZWO ASI224 (IMX224)", 1304, 976, 3.75),
    Camera("Seestar S50", 1080, 1920, 2.9, 250),
    Camera("Seestar S30", 1080, 1920, 2.9, 150),
    Camera("Dwarf 3", 3840, 2160, 2.0, 150),
    Camera("Canon DSLR or mirrorless, APS-C", 6000, 4000, 3.72),
    Camera("Nikon, Sony, Pentax or Fujifilm, APS-C", 6000, 4000, 3.92),
    Camera("Any full-frame DSLR or mirrorless", 6000, 4000, 6.0),
    Camera("Four Thirds camera (Olympus, Panasonic)", 4608, 3456, 3.75),
)


@dataclass(frozen=True, slots=True)
class Rig:
    camera: str
    width: int
    height: int
    pixel: float
    focal: float

    @property
    def scale(self) -> float:
        """Arcsec per pixel."""
        return 206.265 * self.pixel / self.focal

    @property
    def sides(self) -> tuple[float, float]:
        """Across and up, arcmin."""
        a, b = (math.degrees(2 * math.atan(n * self.pixel * 1e-3 / self.focal / 2)) * 60 for n in (self.width, self.height))
        return a, b

    @property
    def field(self) -> Field:
        return Field(max(self.sides), min(self.sides))


def rigs_of(exposures: Iterable[Exposure]) -> list[Rig]:
    """The set-ups that the user's exposures name, the newest first."""
    newest: dict[tuple, tuple[float, Rig]] = {}
    for e in exposures:
        if not (e.is_light and e.focal_length_mm and e.pixel_size_um and e.width and e.height) or e.is_stack:
            continue
        key = (e.camera, e.width, e.height, round(e.pixel_size_um, 2), round(e.focal_length_mm / 5))  # solvers vary the focal length a little
        jd = e.jd_utc_mid or 0.0
        if key not in newest or jd > newest[key][0]:
            newest[key] = jd, Rig(e.camera or "Your camera", e.width, e.height, e.pixel_size_um, e.focal_length_mm)
    return [r for _, r in sorted(newest.values(), key=lambda v: -v[0])]


def panels(long: float, short: float, rig: Rig) -> tuple[int, int]:
    """Pictures needed across and up for something ``long`` by ``short`` arcmin that lies along the longer side of the camera."""

    def needed(size: float, side: float) -> int:
        return 1 if size <= side else math.ceil((size - side) / (side * (1 - OVERLAP)) - 1e-9) + 1

    a, b = rig.sides
    return (needed(long, a), needed(short, b)) if a >= b else (needed(short, a), needed(long, b))


def along(angle: float | None, rig: Rig) -> float:
    """How to turn the camera so that its longer side lies along the object. 0: the picture is upright."""
    return 0.0 if angle is None else (angle - 90) % 180 if rig.width >= rig.height else angle % 180


def words(size: float | None, width: float | None, rig: Rig) -> str:
    """How something of that size sits in the picture."""
    if size is None:
        return "The catalogue gives no size for it."
    share = size / rig.field.long
    a, b = panels(size, width or size, rig)
    if a * b == 1:
        if share >= 0.6:
            return "Fills the picture nicely."
        return f"Fits. It takes up about {share * 100:.0f} % of the long side." if share >= 0.1 else "Fits, but it will look small."
    if max(a, b) > MOST_PANELS:
        return "Far larger than the picture. Good for a detail of it."
    return f"Larger than one picture. A mosaic of {a} by {b} would cover it."


def moved(ra: float, dec: float, east: float, north: float) -> tuple[float, float]:
    """The place that lies ``east`` and ``north`` arcmin from another one, on the flat picture around that."""
    x, y, d = math.radians(east / 60), math.radians(north / 60), math.radians(dec)
    down = math.cos(d) - y * math.sin(d)
    return (ra + math.degrees(math.atan2(x, down))) % 360, math.degrees(math.atan2(math.sin(d) + y * math.cos(d), math.hypot(x, down)))
