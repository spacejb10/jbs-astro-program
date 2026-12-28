"""Read raw photos from DSLR and mirrorless cameras, strictly read-only.

LibRaw (through rawpy) unpacks the sensor's own numbers. Nothing is developed: no white balance, no colour mixing, no
brightening. The camera's settings are turned into the same header entries that a FITS file has, so everything after this
module treats both kinds of file alike.
"""

from __future__ import annotations

import io
import logging
import os
import re
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from ..core.errors import FitsReadError
from ..core.models import Exposure
from .headers import BAYER_PATTERNS, number, parse_header

log = logging.getLogger("jbvbs.ingest")

RAW_NAMES = (".cr2", ".cr3", ".nef", ".nrw", ".arw", ".dng", ".pef", ".orf", ".rw2", ".raf")
COMPUTER_ZONE = "from this computer"  # marks a time whose zone had to be assumed
_CR3_SETTINGS = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")  # Canon's box with the camera settings
_HEAD_BYTES = 4 * 1024 * 1024
_FOLDER = re.compile(
    r"(?:master[ _-]?)?(light|dark[ _-]?flat|flat[ _-]?dark|dark|flat|bias|offset)(?:e?s)?(?:[ _-]?frames?)?", re.IGNORECASE
)
_EARLIEST_YEAR = 1990  # a clock that was never set


def is_raw_name(name: str) -> bool:
    return name.lower().endswith(RAW_NAMES)


# ---- the camera's settings -------------------------------------------------------------------------
def _boxes(data: bytes) -> Iterator[tuple[bytes, bytes]]:
    """(type, content) of the boxes a CR3 file is made of. Stops at the first one that makes no sense."""
    at = 0
    while at + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[at : at + 8])
        if size < 8:
            return
        yield kind, data[at + 8 : at + size]
        at += size


def _settings_blocks(fh: BinaryIO) -> list[BinaryIO]:
    """The parts of a raw file that hold EXIF entries, each in a form the EXIF reader understands."""
    fh.seek(0)
    head = fh.read(_HEAD_BYTES)
    if head[4:8] == b"ftyp":
        for kind, body in _boxes(head):
            if kind == b"moov":
                for inner, part in _boxes(body):
                    if inner == b"uuid" and part[:16] == _CR3_SETTINGS:
                        return [io.BytesIO(b) for k, b in _boxes(part[16:]) if k in (b"CMT1", b"CMT2")]
        return []
    if head[:8] == b"FUJIFILM":  # the settings are in the preview picture
        start, length = struct.unpack(">II", head[84:92])
        fh.seek(start)
        return [io.BytesIO(fh.read(min(length, _HEAD_BYTES)))]
    if head[:2] in (b"II", b"MM") and head[2:4] not in (b"*\0", b"\0*"):  # Olympus and Panasonic use their own number here
        return [io.BytesIO(head[:2] + (b"*\0" if head[:2] == b"II" else b"\0*") + head[4:])]
    fh.seek(0)
    return [fh]


def read_settings(fh: BinaryIO) -> dict[str, Any]:
    """EXIF entries by name: text, or a number where the entry holds one. Empty if they cannot be read."""
    import exifread

    logging.getLogger("exifread").setLevel(logging.CRITICAL)
    out: dict[str, Any] = {}
    try:
        for block in _settings_blocks(fh):
            tags = exifread.process_file(block, details=False, extract_thumbnail=False)
            for group in ("Image", "EXIF"):  # the second is the more exact one and wins
                for key, tag in tags.items():
                    where, _, name = key.partition(" ")
                    if where != group or not hasattr(tag, "values"):
                        continue
                    value = tag.values
                    if isinstance(value, list) and len(value) == 1:
                        try:
                            value = float(value[0])
                        except (TypeError, ValueError, ZeroDivisionError):
                            continue
                    if isinstance(value, str):
                        value = value.replace("\0", " ").strip()
                    if isinstance(value, (str, float)) and value != "":
                        out[name] = value
    except Exception as exc:  # the pixels are still good, and LibRaw knows the most important settings too
        log.info("camera settings not readable: %s", exc)
    return out


def camera_time(settings: dict[str, Any], fallback: datetime | None = None) -> tuple[datetime | None, str, str]:
    """(start in UTC, how it was found, a note for the user or "").

    A camera writes the time on its own clock. Newer ones also write how far that clock is from UTC; for the others the
    time zone of this computer is the only sensible guess, and the user is told.
    """
    m = re.fullmatch(r"(\d{4})[:/-](\d\d)[:/-](\d\d)[ T](\d\d):(\d\d):(\d\d)", str(settings.get("DateTimeOriginal", "")))
    local = fallback
    if m:
        try:
            local = datetime(*(int(g) for g in m.groups()))  # type: ignore[arg-type]
        except ValueError:
            m = None
        else:
            part = settings.get("SubSecTimeOriginal", "")
            if isinstance(part, str) and part.isdigit():
                local += timedelta(seconds=float(f"0.{part}"))
    if local is None or local.year < _EARLIEST_YEAR:
        return None, "", "The camera recorded no usable date and time."
    zone = re.fullmatch(r"([+-])(\d\d):?(\d\d)", str(settings.get("OffsetTimeOriginal", "")).strip())
    if zone and m:
        shift = timedelta(hours=int(zone[2]), minutes=int(zone[3])) * (1 if zone[1] == "+" else -1)
        return local - shift, f"UTC{zone[1]}{zone[2]}:{zone[3]}, from the photo", ""
    try:
        there = local.astimezone()
        utc = there.astimezone(UTC).replace(tzinfo=None)
    except (OSError, OverflowError, ValueError):
        return None, "", "The camera recorded no usable date and time."
    name = f"UTC{there:%z}"
    name = f"{name[:-2]}:{name[-2:]}"
    return utc, f"{name}, {COMPUTER_ZONE}", (
        f"The photo does not say which time zone the camera's clock was set to. This computer's time zone was used ({name}). "
        "If the camera was set differently, every time is off by whole hours."
    )


def _camera_name(settings: dict[str, Any]) -> str | None:
    make, model = (str(settings.get(k, "")).strip() for k in ("Make", "Model"))
    if not model:
        return make or None
    first = make.split(" ")[0]
    return model if not first or model.lower().startswith(first.lower()) else f"{first.title()} {model}"


def _pixel_size(settings: dict[str, Any]) -> float | None:
    """Micrometres, from the pixels per centimetre (or inch, or millimetre) on the sensor. Many cameras do not say."""
    density = number(settings.get("FocalPlaneXResolution"))
    unit = {2: 25400.0, 3: 10000.0, 4: 1000.0}.get(int(number(settings.get("FocalPlaneResolutionUnit")) or 2))
    if not density or unit is None:
        return None
    size = unit / density
    return round(size, 3) if 1.0 <= size <= 12.0 else None


def _frame_type(path: str) -> str | None:
    """Cameras do not know what a frame is for, but people sort them into folders called Lights, Darks, Flats and Bias."""
    m = _FOLDER.fullmatch(Path(path).parent.name.strip())
    return m[1] if m else None


# ---- the pixels ------------------------------------------------------------------------------------
@contextmanager
def _open(path: str) -> Iterator[tuple[Any, BinaryIO]]:
    import rawpy

    name = Path(path).name
    try:
        with open(path, "rb") as fh, rawpy.imread(fh) as photo:  # opened here, so that any folder name works
            yield photo, fh
    except (FitsReadError, MemoryError):
        raise
    except FileNotFoundError as exc:
        raise FitsReadError(f"{name} is no longer at {path}.") from exc
    except PermissionError as exc:
        raise FitsReadError(f"{name} cannot be opened: permission denied or in use by another program.") from exc
    except rawpy.LibRawFileUnsupportedError as exc:
        raise FitsReadError(f"{name} is not a raw photo that can be read here. Very new cameras may not be supported yet.") from exc
    except rawpy.LibRawError as exc:
        raise FitsReadError(f"{name} is damaged or incomplete. The copy may have been interrupted.") from exc
    except OSError as exc:
        raise FitsReadError(f"{name} could not be read: {exc}") from exc
    except Exception as exc:
        raise FitsReadError(f"{name} is damaged or not a supported raw photo ({exc}).") from exc


def _mosaic(photo: Any, name: str) -> tuple[np.ndarray, str | None]:
    """(view of the light-sensitive pixels, colour pattern from its first pixel; None for a black-and-white sensor)."""
    import rawpy

    if photo.raw_type != rawpy.RawType.Flat:
        raise FitsReadError(
            f"{name} does not hold the sensor's own pixels: it was reduced (sRAW, mRAW) or already turned into colour. "
            "Set the camera to full RAW."
        )
    pixels = photo.raw_image_visible
    if min(pixels.shape) < 16:
        raise FitsReadError(f"{name} holds no usable image.")
    if photo.num_colors == 1:
        return pixels, None
    top, left = photo.sizes.top_margin, photo.sizes.left_margin
    letters = photo.color_desc.decode("ascii", "replace")
    cell = np.array([[letters[photo.raw_color(top + y, left + x)] for x in range(12)] for y in range(12)])
    pattern = "".join(cell[:2, :2].ravel())
    if pattern not in BAYER_PATTERNS or not (cell == np.tile(cell[:2, :2], (6, 6))).all():
        raise FitsReadError(
            f"{name} comes from a sensor with another colour layout than the usual one (for example Fujifilm X-Trans). "
            "That is not supported."
        )
    return pixels, pattern


def read_header(path: str) -> tuple[dict[str, Any], list[str], str | None]:
    """(FITS-like header, notes, source of the time)."""
    with _open(path) as (photo, fh):
        pixels, pattern = _mosaic(photo, Path(path).name)
        height, width = pixels.shape
        other = photo.other
        black, white = [int(b) for b in photo.black_level_per_channel], int(photo.white_level)
        settings = read_settings(fh)
    h: dict[str, Any] = {"SIMPLE": True, "BITPIX": 16, "NAXIS": 2, "NAXIS1": width, "NAXIS2": height}
    notes: list[str] = []
    start, zone, note = camera_time(settings, other.timestamp if other.timestamp.year > _EARLIEST_YEAR else None)
    if note:
        notes.append(note)
    if start is not None:
        h["DATE-OBS"], h["CAMZONE"] = start.isoformat(timespec="milliseconds"), zone
        h["CAMTIME"] = str(settings.get("DateTimeOriginal") or other.timestamp)
    seconds = number(settings.get("ExposureTime")) or number(other.shutter_speed)
    if seconds and seconds > 0:
        h["EXPTIME"] = round(seconds, 6)
    entries = {
        "INSTRUME": _camera_name(settings),
        "GAIN": number(other.iso_speed) or number(settings.get("ISOSpeedRatings")),
        "OFFSET": black[0] or None,
        "SATURATE": white if white > max(black) else None,
        "BAYERPAT": pattern,
        "FOCALLEN": number(settings.get("FocalLength")) or number(other.focal_length) or None,
        "FNUMBER": number(settings.get("FNumber")) or None,
        "LENS": settings.get("LensModel"),
        "XPIXSZ": _pixel_size(settings),
        "SWCREATE": settings.get("Software"),
    }
    h.update({k: v for k, v in entries.items() if v is not None})
    kind = _frame_type(path)
    if kind is not None:
        h["IMAGETYP"] = kind
        notes.append(f"The frame type was taken from the folder name “{Path(path).parent.name}”.")
    return h, notes, f"Camera clock ({zone}) + half the exposure" if start is not None and "EXPTIME" in h else None


def read_raw_exposure(path: str, content_id: str) -> Exposure:
    stat = os.stat(path)
    header, notes, source = read_header(path)
    e = parse_header(header, path)
    if e.jd_utc_mid is not None and source:
        e.time_source = source
    e.issues = notes + e.issues
    e.file_size, e.mtime_ns, e.content_id = stat.st_size, stat.st_mtime_ns, content_id
    return e


def read_raw_pixels(e: Exposure) -> np.ndarray:
    """The sensor's numbers as the camera stored them, uint16, shape (h, w). A private copy."""
    with _open(e.path) as (photo, _):
        if e.file_size and os.path.getsize(e.path) != e.file_size:
            raise FitsReadError(f"{e.name} has changed since it was imported. Import it again.")
        pixels, _ = _mosaic(photo, e.name)
        if pixels.shape != (e.height, e.width):
            raise FitsReadError(f"{e.name} has changed since it was imported. Import it again.")
        return np.array(pixels, dtype=np.uint16, order="C", copy=True)
