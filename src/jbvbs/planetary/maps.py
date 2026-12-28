"""The maps of the planets and the Moon that come with the application, and where they are from. All of it is in docs/CREDITS.md too."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent / "data" / "maps"
PUBLIC = "Public domain"
BY = "CC BY 4.0"


@dataclass(frozen=True, slots=True)
class Body:
    title: str
    flat: float  # polar over equatorial radius
    edge: float  # how it darkens towards the edge (Minnaert's k): 0.5 not at all with the Sun behind us, 1 like chalk
    picture: str = ""  # what the map was made from
    credit: str = ""
    licence: str = ""
    address: str = ""
    changes: str = ""
    haze: float = 0.025  # how far the light reaches past the edge of the day, as a sine
    colour: tuple[int, int, int] | None = None  # without a map: one plain colour


BODIES = {
    "jupiter": Body(
        "Jupiter", 0.93513, 0.95, "Hubble Space Telescope, 11 December 2025",
        "NASA, ESA, A. Simon (NASA GSFC) and the OPAL team", BY, "https://doi.org/10.17909/T9G593",
        "Red, green and blue filters (631, 502 and 467 nm) put together, contrast and colour strengthened. No data within about 10° of the poles: filled with one colour."),
    "saturn": Body(
        "Saturn", 0.90204, 0.9, "Hubble Space Telescope, September 2026 and August 2025; rings by Cassini, November 2008",
        "NASA, ESA, A. Simon (NASA GSFC) and the OPAL team; rings: NASA/JPL/Space Science Institute", f"globe {BY}, rings free to use with credit",
        "https://doi.org/10.17909/T9G593 and https://science.nasa.gov/photojournal/a-full-sweep-of-saturns-rings",
        "Averaged along each latitude, because the rings hide another strip each year. Colour set to Saturn's natural pale gold. How much light the rings let through is from published averages."),
    "mars": Body(
        "Mars", 0.99411, 0.68, "Viking orbiters, 1976 to 1980", "NASA, JPL and the U.S. Geological Survey", PUBLIC,
        "https://astrogeology.usgs.gov/search/map/mars_viking_colorized_global_mosaic_232m", "Made smaller, colour set closer to natural. The polar caps grow and shrink with the seasons: the map shows them as Viking did."),
    "moon": Body(
        "The Moon", 1.0, 0.56, "Lunar Reconnaissance Orbiter", "NASA's Scientific Visualization Studio, Ernie Wright; LRO, Arizona State University", "free to use with credit",
        "https://svs.gsfc.nasa.gov/4720", "Made smaller."),
    "mercury": Body(
        "Mercury", 1.0, 0.62, "MESSENGER, 2011", "NASA, Johns Hopkins University Applied Physics Laboratory, Carnegie Institution of Washington", "free to use with credit",
        "https://photojournal.jpl.nasa.gov/catalog/PIA15063", "Made smaller and brighter. A black and white map, given a faint warm tint."),
    "venus": Body(
        "Venus", 1.0, 0.92, "Akatsuki, clouds on 24 to 27 December 2016", "JAXA/ISAS, S. Murakami and others", "Government of Japan Standard Terms of Use 2.0, like CC BY 4.0",
        "https://doi.org/10.17597/isas.darts/vco-00016", "Four pictures in ultraviolet put together. The patterns are toned down and given the pale colour that the eye sees.", haze=0.1),
    "uranus": Body("Uranus", 0.97707, 0.78, colour=(183, 219, 222)),
    "sun": Body("The Sun", 1.0, 0.68, colour=(255, 196, 84)),  # darker towards the edge, as in white light
    "neptune": Body("Neptune", 0.98292, 0.8, colour=(166, 203, 219)),
}  # fmt: skip

VENUS_TURN, VENUS_DAY = -90.0, 2457746.5  # its clouds go around in about four days; the map holds them as they stood on this day
RING_INNER, RING_STEP = 74500, 25  # km: where the picture of the rings begins, and its steps
SPOT_EAST = 38.1  # where the middle of the Red Spot lies in Jupiter's map, degrees east of its left edge
SPOT_NORTH = -20.2


def credit(body: str) -> str:
    info = BODIES[body]
    return f"Map: {info.picture}. {info.credit}, {info.licence}." if info.picture else "One plain colour, because its details are too faint to see."


def rings() -> tuple[np.ndarray, np.ndarray]:
    """From the inside outwards: colour on a screen when nothing is behind, and optical depth."""
    from PIL import Image

    with Image.open(FOLDER / "saturn_rings.png") as im:
        a = np.asarray(im.convert("RGBA"), "f4")[0]
    return a[:, :3], a[:, 3] / 80


def load(body: str) -> np.ndarray:
    """Rows from north to south, columns from longitude 0 to the east, red, green and blue as on a screen."""
    info = BODIES[body]
    if info.colour is not None:
        return np.broadcast_to(np.array(info.colour, "u1"), (64, 128, 3)).copy()
    from PIL import Image

    with Image.open(FOLDER / f"{body}.jpg") as im:
        return np.asarray(im.convert("RGB"))
