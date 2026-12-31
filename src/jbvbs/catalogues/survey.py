"""Pictures of the sky from public surveys: a colour one for framing, and the photographic plates of the 1950s for "Then and now".

Only the place in the sky and the size of the field are sent. The pictures are kept on this computer and used without the internet afterwards.
"""

from __future__ import annotations

import io
import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from ..core import paths
from . import deepsky as ds
from .client import CatalogueError, Client, Service
from .services import parse_vizier_tsv

SKY = Service("survey", "Pictures of the sky (DSS, CDS Strasbourg)", ("https://alasky.cds.unistra.fr/hips-image-services/hips2fits",), absent=())
PLATES = Service("plates", "Digitized Sky Survey (STScI)", ("https://archive.stsci.edu/cgi-bin/dss_search",), absent=())
OLDEST_FIRST = ("poss1_red", "poss1_blue", "poss2ukstu_red", "poss2ukstu_blue")
SIDE = 900  # pixels of the colour picture
WIDEST = 60.0  # arcmin that one plate request may cover
CREDIT = "Sky picture: Digitized Sky Survey (STScI, Palomar, AAO), colour version by CDS and AAO"
SAME_TIME = 1100  # days that a red and a blue plate may be apart: later, stars that moved would show as coloured pairs
NO_PLATE = "There is no old picture of this part of the sky in the Digitized Sky Survey, or its archive has a problem."


def folder() -> Path:
    out = paths.home() / "catalogues" / "sky pictures"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _kept(name: str, fetch: Callable[[], bytes]) -> bytes:
    file = folder() / name
    if file.is_file():
        return file.read_bytes()
    data = fetch()
    tmp = file.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(file)
    return data


def colour(client: Client, ra: float, dec: float, degrees: float) -> bytes:
    """A JPEG picture, north up and east to the left, ``degrees`` wide and high."""
    params = {
        "hips": "CDS/P/DSS2/color", "width": str(SIDE), "height": str(SIDE), "fov": f"{degrees:.3f}", "projection": "TAN", "coordsys": "icrs",
        "rotation_angle": "0", "ra": f"{ra:.4f}", "dec": f"{dec:.4f}", "format": "jpg",
    }  # fmt: skip

    def check(body: bytes) -> bytes:
        if not body.startswith(b"\xff\xd8"):
            raise ValueError("not a picture")
        return body

    return _kept(f"colour {ra:.4f} {dec:+.4f} {degrees:.3f}.jpg", lambda: client.download(SKY, params, check))


@dataclass(slots=True)
class Plate:
    data: np.ndarray
    wcs: Any
    taken: date
    survey: str
    version: str = ""  # one of OLDEST_FIRST


def oldest(client: Client, ra: float, dec: float, arcmin: float) -> Plate:
    """The oldest picture of a place. Raises CatalogueError if there is none, OfflineMiss without internet."""
    for version in OLDEST_FIRST:
        if plate := _plate(client, version, ra, dec, arcmin):
            return plate
    raise CatalogueError(NO_PLATE)


def blue_of(client: Client, red: Plate, ra: float, dec: float, arcmin: float) -> Plate | None:
    """The plate in blue light that belongs to ``red``, for a colour picture. None if there is none from about the same time."""
    if not red.version.endswith("_red"):
        return None
    blue = _plate(client, red.version.replace("_red", "_blue"), ra, dec, arcmin)
    return blue if blue and abs((blue.taken - red.taken).days) <= SAME_TIME else None


# ---- stars that move ---------------------------------------------------------------------------
GAIA_EPOCH = 2016.0
SLOWEST = 0.03  # arcsec a year; slower ones have not left their place on the plate since 1950
FAINTEST = 19.0  # Gaia G: the plates do not show fainter ones


@dataclass(frozen=True, slots=True)
class Mover:
    """A star of Gaia, its place in 2016 and its motion in milliarcseconds a year."""

    ident: str
    ra: float
    dec: float
    pm_ra: float
    pm_dec: float
    mag: float

    @property
    def speed(self) -> float:
        """Arcseconds a year."""
        return math.hypot(self.pm_ra, self.pm_dec) / 1000


def movers(client: Client, field: tuple[float, float, float], ra: float, dec: float, arcmin: float) -> list[Mover]:
    """The stars that move, from the list the Deep Sky page has asked for already (``field``: its centre and radius in degrees).

    That list ends at a number of stars. Where it is cut, the fast ones around the compared part are asked for as well.
    """
    ask = ds.star_question(*field)
    rows = client.fetch(ds.STARS.service, ask, parse_vizier_tsv).payload
    if len(rows) >= ds.STARS.limit:
        fast = ds.star_question(ra, dec, arcmin * math.sqrt(0.5) / 60) | {"PM": f">{1000 * SLOWEST:g}", "Gmag": f"<{FAINTEST:g}"}
        try:
            rows = rows + client.fetch(ds.STARS.service, fast, parse_vizier_tsv).payload
        except CatalogueError:
            pass  # the brighter ones are better than none
    out = {}
    for r in rows:
        try:
            m = Mover(str(r["Source"]), *(float(r[k]) for k in ("RA_ICRS", "DE_ICRS", "pmRA", "pmDE", "Gmag")))
        except (KeyError, TypeError, ValueError):
            continue  # without a known motion
        if m.speed >= SLOWEST and m.mag <= FAINTEST:
            out[m.ident] = m
    return list(out.values())


def _plate(client: Client, version: str, ra: float, dec: float, arcmin: float) -> Plate | None:
    size = min(WIDEST, max(3.0, arcmin))
    params = {"v": version, "r": f"{ra:.2f}", "d": f"{dec:.2f}", "e": "J2000", "h": f"{size:.1f}", "w": f"{size:.1f}", "f": "fits", "c": "none"}
    body = _kept(f"{version} {ra:.2f} {dec:+.2f} {size:.1f}.fits", lambda: client.download(PLATES, params, _fits_or_nothing))
    if not body:
        return None
    plate = read_plate(body)
    plate.version = version
    return plate


def _fits_or_nothing(body: bytes) -> bytes:
    """The archive answers with a page of text where it has no plate."""
    if body.startswith(b"SIMPLE"):
        read_plate(body)
        return body
    if b"the image file was not created" in body:
        return b""
    raise ValueError("not a picture")


def read_plate(body: bytes) -> Plate:
    from astropy.io import fits
    from astropy.wcs import WCS

    try:
        with warnings.catch_warnings(), fits.open(io.BytesIO(body)) as h:
            warnings.simplefilter("ignore")
            first: Any = h[0]
            data, header = np.asarray(first.data, np.float32), first.header
            wcs = WCS(header).celestial
    except (OSError, TypeError, IndexError) as exc:
        raise ValueError(str(exc)) from exc
    if data.ndim != 2 or not wcs.has_celestial:
        raise ValueError("no position in the picture")
    return Plate(data, wcs, day(str(header.get("DATE-OBS", ""))), str(header.get("SURVEY", "")))


def day(text: str) -> date:
    """From '1951-11-07T09:60:00' or the older '07/11/51'. The hours of these plates are often impossible, so they are left out."""
    if m := re.match(r"(\d{4})-(\d\d)-(\d\d)", text):
        y, month, d = (int(v) for v in m.groups())
    elif m := re.match(r"(\d\d)/(\d\d)/(\d\d)", text):
        d, month, y = (int(v) for v in m.groups())
        y += 1900
    else:
        raise ValueError("the picture has no date")
    return date(y, max(1, min(12, month)), 1) + timedelta(days=max(1, d) - 1)
