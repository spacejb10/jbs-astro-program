"""Sky coordinates for an exposure without another program: its stars against the stars that come with the application.

It needs to know roughly where the telescope pointed, which most capture programs write into the file. Small fields hold too few of
the built-in stars; for those the fainter ones around that place are fetched, if online lookups are allowed.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ..core import threads
from ..core.errors import FitsReadError
from ..core.models import Exposure
from ..imaging import platematch as pm
from . import starmap
from .client import CatalogueError, Client, OfflineMiss, Service
from .deepsky import VIZIER
from .services import parse_vizier_tsv

log = logging.getLogger("jbvbs.platesolve")

SOURCE = "the built-in star matching"
STARS = Service("solve.gaia", "Gaia DR3 (VizieR I/355)", VIZIER)
NEAR, WIDE = 3.0, 10.0  # degrees around the recorded place: a mount is seldom further off
ANY_SCALE = (0.3, 30.0)  # arcsec per pixel, when the file does not say
FEW = 30  # built-in stars in the field below which fainter ones are worth fetching
OFF = 0.6  # degrees around the recorded place in which fainter stars are fetched
MOST_ROWS = 12000
TILE = 12.0  # degrees between the places from which the whole sky is searched
APART = 0.02  # share of the picture's diagonal by which a position may miss the stars before it counts as wrong
MOST_WIDE = 2  # failures of a set-up after which only the near sky is searched
NO_PLACE = "The file does not say roughly where the telescope pointed, which the built-in star matching needs."
NO_MATCH = "The stars could not be matched with the sky. Clouds, trailed stars, or a wrong position or focal length in the file can cause this."
SMALL = " The picture shows so small a part of the sky that the built-in stars are too few. With online lookups allowed in Settings, fainter ones are fetched."


def stars_of(e: Exposure) -> np.ndarray:
    """[n, 2] 0-based raw pixels, brightest first. Hot pixels and trails are left out."""
    from ..imaging import sources
    from ..ingest.reader import read_plane

    p, _ = sources.measure_frame(read_plane(e))
    s = p.sources
    s = s[sources.star_like(s) & (s["b"] > 0.3 * s["a"])]
    return np.column_stack([s["x"], s["y"]]).astype(float) * p.scale + (p.scale - 1) / 2


def scale_of(e: Exposure) -> float | None:
    if not (e.focal_length_mm and e.pixel_size_um and e.focal_length_mm > 0 and e.pixel_size_um > 0):
        return None
    return 206.265 * e.pixel_size_um / e.focal_length_mm


def scales(e: Exposure) -> list[tuple[float, float]]:
    """What to try, the likeliest first. Programs disagree on whether the size of a pixel includes the binning."""
    one = scale_of(e)
    if one is None:
        return [ANY_SCALE]
    sizes = [one, *((one * e.xbinning, one / e.xbinning) if e.xbinning and e.xbinning > 1 else ())]
    return [(s * (1 - pm.SCALE_OFF), s * (1 + pm.SCALE_OFF)) for s in sizes]


def fainter(client: Client, ra: float, dec: float, field: float, area: float) -> pm.Known:
    """Gaia's brightest stars around a place, deep enough for a small field. The place is sent rounded to 0.1 degrees."""
    radius = min(3.0, field / 2 + OFF + 0.08)
    rows = min(MOST_ROWS, max(500, math.ceil(2 * pm.BRIGHTEST[0] / area * math.pi * radius**2)))
    params = {
        "-source": "I/355/gaiadr3", "-c": f"{round(ra, 1) % 360:.1f} {dec:+.1f}", "-c.rd": f"{radius:.2f}",
        "-out": "RA_ICRS,DE_ICRS,Gmag", "Gmag": "<19", "-sort": "Gmag", "-out.max": str(rows),
    }  # fmt: skip
    found = client.fetch(STARS, params, _read, keep_empty=False).payload
    if not found:
        return pm.Known(np.empty((0, 3)), np.empty(0))
    a, d, g = np.array(sorted(found, key=lambda r: r[2]), float).T
    return pm.Known(pm.vector(a, d), g)


def _read(text: str) -> list[list[float]]:
    rows = [[r.get("RA_ICRS"), r.get("DE_ICRS"), r.get("Gmag")] for r in parse_vizier_tsv(text)]
    return [[round(float(v), 6) for v in r] for r in rows if all(r)]  # type: ignore[arg-type]


class Memory:
    """What the pictures of one run have shown about each set-up, so that the next ones are quick."""

    def __init__(self) -> None:
        self.scale: dict[tuple, float] = {}
        self.failed: dict[tuple, int] = {}

    @staticmethod
    def setup(e: Exposure) -> tuple:
        return e.camera, e.width, e.height, e.xbinning, e.focal_length_mm, e.pixel_size_um


def solve(
    e: Exposure,
    position: tuple[float, float] | None,
    client: Client | None = None,
    check: Callable[[], None] = lambda: None,
    memory: Memory | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """(solution as it is stored on an exposure, or None; the reason if None). ``check`` may raise to stop."""
    if position is None:
        return None, NO_PLACE
    try:
        xy = stars_of(e)
    except FitsReadError as exc:
        return None, str(exc)
    except OSError:
        return None, "The file could not be found or opened."
    check()
    if len(xy) < pm.LEAST:
        return None, f"Only {len(xy)} stars were found in the image. At least {pm.LEAST} are needed."
    w, h = e.width, e.height
    long, note = math.hypot(w, h) / 3600, ""
    bands = [b for wide in scales(e) for b in pm.steps(*wide)]
    memory = memory or Memory()
    setup = memory.setup(e)
    if setup in memory.scale:
        bands = [(memory.scale[setup] * 0.97, memory.scale[setup] * 1.03)]
    for reach in (NEAR, WIDE) if memory.failed.get(setup, 0) < MOST_WIDE else (NEAR,):
        for low, high in bands:
            known = starmap.near(*position, reach + 0.6 * long * high)
            found = pm.solve(xy, w, h, known, (low, high), check)
            if found is None and reach == NEAR:
                middle = math.sqrt(low * high)
                area = w * h * (middle / 3600) ** 2
                around = known.near(pm.vector(*position), 1.5)
                if len(around.mag) * area / (math.pi * 1.5**2) < FEW and client is not None:
                    try:
                        found = pm.solve(xy, w, h, fainter(client, *position, long * high, area), (low, high), check)
                    except OfflineMiss:
                        note = SMALL
                    except CatalogueError as exc:
                        note = f" Fainter stars could not be fetched. {exc}"
            if found is not None:
                memory.scale[setup] = found.scale
                return _stored(found, w, h), ""
    memory.failed[setup] = memory.failed.get(setup, 0) + 1
    return None, NO_MATCH + note


def _bright_enough(ra: float, dec: float, area: float) -> bool:
    """Whether a picture of so many square degrees holds enough of the built-in stars here."""
    return len(starmap.near(ra, dec, 1.5).mag) * area / (math.pi * 1.5**2) >= FEW


def agrees(xy: np.ndarray, w: int, h: int, at: tuple[float, float], matrix: np.ndarray, client: Client | None = None) -> bool | None:
    """Whether the stars stand where a position says. ``matrix``: degrees (east, north) per pixel. None if there are too few to tell."""
    scale = 3600 * math.sqrt(abs(float(np.linalg.det(matrix))))
    if len(xy) < FEW or not ANY_SCALE[0] / 2 < scale < ANY_SCALE[1] * 4:
        return None
    long, area = math.hypot(w, h) * scale / 3600, w * h * (scale / 3600) ** 2
    known = starmap.near(*at, 0.6 * long)
    if not _bright_enough(*at, area):
        if client is None:
            return None
        try:
            known = fainter(client, *at, long, area)
        except (OfflineMiss, CatalogueError):
            return None
        if len(known.mag) < FEW:
            return None
    centre = pm.vector(*at)
    for n in pm.BRIGHTEST:
        s = pm.refine(xy[:n], w, h, known, centre, matrix)
        if s is not None:
            return bool(math.degrees(math.acos(min(1.0, float(pm.vector(s.ra, s.dec) @ centre)))) < APART * long)
    return False


def anywhere(xy: np.ndarray, w: int, h: int, scale: tuple[float, float], start: tuple[float, float], check: Callable[[], None]) -> pm.Solution | None:
    """Search the whole sky, the surroundings of ``start`` first. The size of the pixels has to be known roughly."""
    middle = math.sqrt(scale[0] * scale[1])
    reach = TILE * 0.75 + 0.6 * math.hypot(w, h) * middle / 3600
    dec = np.arange(-90 + TILE / 2, 90, TILE)
    places = [(float(a), float(d)) for d in dec for a in np.arange(0, 360, 360 / math.ceil(360 * math.cos(math.radians(max(0.0, abs(d) - TILE / 2))) / TILE))]
    near = pm.vector(*np.array(places).T) @ pm.vector(*start)
    order = [places[i] for i in np.argsort(-near)]
    several = 2 * threads.count()

    for n in pm.BRIGHTEST:  # few stars are quick and mostly enough, so the whole sky is searched with them first

        def one(place: tuple[float, float], n: int = n) -> pm.Solution | None:
            check()
            return pm.solve(xy, w, h, starmap.near(*place, reach), scale, check, (n,))

        for k in range(0, len(order), several):
            found = [s for s in threads.each(one, order[k : k + several]) if s is not None]
            if found:
                return max(found, key=lambda s: s.matched)
    return None


def correct(
    e: Exposure, at: tuple[float, float], matrix: np.ndarray, client: Client | None, check: Callable[[], None], say: Callable[[], None]
) -> tuple[bool | None, dict[str, Any] | None]:
    """Check a position from elsewhere against the stars: (does it fit, or None if nobody can tell; the right one if it was found instead).

    ``say`` is called before a longer search starts."""
    try:
        xy = stars_of(e)
    except (FitsReadError, OSError):
        return None, None
    check()
    w, h = e.width, e.height
    fits = agrees(xy, w, h, at, matrix, client)
    if fits is not False:
        return fits, None
    say()
    scale = 3600 * math.sqrt(abs(float(np.linalg.det(matrix))))
    sizes = [scale, *(s for s in (scale_of(e),) if s and abs(math.log(s / scale)) > pm.SCALE_OFF)]
    bands = [(s * (1 - pm.SCALE_OFF), s * (1 + pm.SCALE_OFF)) for s in sizes]
    for band in bands:
        if _bright_enough(*at, w * h * band[0] * band[1] / 3600**2) and (s := anywhere(xy, w, h, band, at, check)) is not None:
            return False, _stored(s, w, h)
    if scale_of(e) is not None:  # a small picture: only around the places the file names, with fainter stars
        for ra, dec in (at, (e.ra_deg, e.dec_deg)):
            found = None if ra is None or dec is None else solve(e, (ra, dec), client, check)[0]
            if found is not None:
                return False, found
    return False, None


def solve_anywhere(e: Exposure, position: tuple[float, float] | None, client: Client | None, check: Callable[[], None]) -> tuple[dict[str, Any] | None, str]:
    """Like ``solve``, but goes on to the whole sky if the place in the file is wrong or missing and the size of the pixels is known."""
    found, reason = solve(e, position, client, check)
    if found is not None or scale_of(e) is None:
        return found, reason
    try:
        xy = stars_of(e)
    except (FitsReadError, OSError):
        return None, reason
    if len(xy) < pm.LEAST:
        return None, reason
    for low, high in scales(e):
        s = anywhere(xy, e.width, e.height, (low, high), position or (0.0, 0.0), check)
        if s is not None:
            return _stored(s, e.width, e.height), ""
    return None, NO_MATCH + " The whole sky was searched."


def _stored(s: pm.Solution, width: int, height: int) -> dict[str, Any]:
    return {
        "cards": s.cards(width, height),
        "source": SOURCE,
        # The stars show how well the plane fits. Between them and in the corners it can be worse, so half as much again.
        "error_arcsec": round(max(1.5 * s.worst, 3 * s.scale), 2),
        "stars": s.matched,
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
    }
