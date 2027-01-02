"""Read exposures, strictly read-only, one 26-megapixel image at a time. FITS here; raw photos in `raw.py`, PixInsight's XISF in `xisf.py`.

Pixels are copied once, straight from the file's memory map into a native-endian array, and the BZERO offset is
applied in place. (astropy cannot memory-map scaled data itself: it would read, convert and hold extra copies.)
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.utils.exceptions import AstropyWarning

from ..core.errors import FitsReadError
from ..core.models import CUT_BORDER, Exposure
from ..imaging.types import Frame
from .headers import light_area, number, parse_header
from .raw import is_raw_name, read_raw_exposure, read_raw_pixels
from .xisf import is_xisf_name, read_xisf_exposure, read_xisf_pixels

log = logging.getLogger("jbvbs.ingest")

EXTENSIONS = (".fit", ".fits", ".fts")
_HEAD_BYTES = 256 * 1024
_BLOCK_BYTES = 64 * 1024
_N_BLOCKS = 16
_MIN_SIDE = 16  # smaller arrays are thumbnails or tables, not exposures


def is_fits_name(name: str) -> bool:
    lower = name.lower()
    for packed in (".gz", ".fz"):
        lower = lower.removesuffix(packed)
    return lower.endswith(EXTENSIONS)


def is_image_name(name: str) -> bool:
    """Whether a file can hold an exposure: FITS, XISF, or a camera's raw photo."""
    return is_fits_name(name) or is_xisf_name(name) or is_raw_name(name)


def content_id(path: str | Path) -> str:
    """Hash of the size, the start (which holds the header) and blocks sampled along the file.

    Reading about 1.3 MB instead of 50 MB keeps large imports quick. Read noise makes the sampled pixels of two
    different exposures differ, and the header is included, so a collision needs a genuinely identical file.
    """
    size = os.path.getsize(path)
    digest = hashlib.blake2b(str(size).encode(), digest_size=16)
    with open(path, "rb") as fh:
        digest.update(fh.read(_HEAD_BYTES))
        span = size - _HEAD_BYTES - _BLOCK_BYTES
        if span > 0:
            for i in range(_N_BLOCKS + 1):
                fh.seek(_HEAD_BYTES + span * i // _N_BLOCKS)
                digest.update(fh.read(_BLOCK_BYTES))
    return digest.hexdigest()


@contextmanager
def _open(path: str) -> Iterator[fits.HDUList]:
    """Open read-only with all low-level failures turned into one readable error."""
    name = Path(path).name
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AstropyWarning)
            with fits.open(path, mode="readonly", memmap=True, do_not_scale_image_data=True) as hdul:
                yield hdul
    except (FitsReadError, MemoryError):
        raise
    except FileNotFoundError as exc:
        raise FitsReadError(f"{name} is no longer at {path}.") from exc
    except PermissionError as exc:
        raise FitsReadError(
            f"{name} cannot be opened: permission denied or in use by another program."
        ) from exc
    except OSError as exc:
        if "SIMPLE" in str(exc) or "Empty or corrupt" in str(exc):
            raise FitsReadError(f"{name} is not a FITS file, or its beginning is damaged.") from exc
        raise FitsReadError(f"{name} could not be read: {exc}") from exc
    except Exception as exc:  # damaged files surface as many different types inside astropy
        raise FitsReadError(f"{name} is damaged or not a supported FITS image ({exc}).") from exc


def _image_shape(header: fits.Header) -> tuple[int, ...] | None:
    """numpy shape if this HDU holds a mono image or a three-channel cube, else None."""
    naxis = header.get("NAXIS", 0)
    if naxis not in (2, 3):
        return None
    shape = tuple(int(header.get(f"NAXIS{i}", 0)) for i in range(naxis, 0, -1))
    if min(shape[-2:]) < _MIN_SIDE or (naxis == 3 and shape[0] not in (1, 3)):
        return None
    return shape


def _find_image(hdul: fits.HDUList, name: str) -> int:
    index = 0
    while True:  # HDUs load lazily, so stop at the first image
        try:
            hdu = hdul[index]
        except IndexError:
            break
        if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)) and _image_shape(hdu.header):
            return index
        index += 1
    raise FitsReadError(f"{name} contains no usable image (expected a 2-D image or a 3-channel colour cube).")


def _check_complete(hdu: Any, path: str) -> None:
    """An interrupted copy leaves a valid header with missing pixels: say so plainly."""
    if isinstance(hdu, fits.CompImageHDU) or str(path).lower().endswith(".gz"):
        return
    info = hdu.fileinfo()
    shape = _image_shape(hdu.header)
    if not info or shape is None:
        return
    needed = info["datLoc"] + math.prod(shape) * abs(int(hdu.header["BITPIX"])) // 8
    actual = os.path.getsize(path)
    if actual < needed:
        raise FitsReadError(
            f"{Path(path).name} is incomplete: {actual:,} of {needed:,} bytes are present. "
            "The copy was probably interrupted."
        )


def read_exposure(path: str | Path) -> Exposure:
    """Header and content id only; the pixels are not loaded."""
    path = str(path)
    if is_raw_name(path) or is_xisf_name(path):
        try:
            return (read_raw_exposure if is_raw_name(path) else read_xisf_exposure)(path, content_id(path))
        except FileNotFoundError as exc:
            raise FitsReadError(f"{Path(path).name} is no longer at {path}.") from exc
    with _open(path) as hdul:
        stat = os.stat(path)
        index = _find_image(hdul, Path(path).name)
        hdu = hdul[index]
        _check_complete(hdu, path)
        header = hdu.header.copy()
        if index > 0:  # instrument keywords often stay in the primary header
            for card in hdul[0].header.cards:
                key = card.keyword
                structural = key in (
                    "SIMPLE",
                    "BITPIX",
                    "EXTEND",
                    "BZERO",
                    "BSCALE",
                    "BLANK",
                    "CHECKSUM",
                    "DATASUM",
                )
                if key and not structural and not key.startswith("NAXIS") and key not in header:
                    header.append(card, end=True)
        area = light_area(header)
        if area is not None:  # from here on the border does not exist: places, sizes and the sky position count from the cut image
            header[CUT_BORDER] = "{}:{},{}:{}".format(*area)
            header["NAXIS1"], header["NAXIS2"] = area[2] - area[0], area[3] - area[1]
            for key, cut in (("CRPIX1", area[0]), ("CRPIX2", area[1])):
                if isinstance(header.get(key), (int, float)):
                    header[key] = header[key] - cut
        exposure = parse_header(header, path)
        if area is not None:
            exposure.issues.append("The border of the sensor that saw no light was left out, as the header says (TRIMSEC).")
        exposure.hdu_index = index
        exposure.file_size, exposure.mtime_ns = stat.st_size, stat.st_mtime_ns
        exposure.content_id = content_id(path)
    return exposure


def _scaled(stored: np.ndarray, bzero: float, bscale: float, blank: int | None) -> np.ndarray:
    """Apply BZERO/BSCALE to a private native-endian array, in place whenever the type allows."""
    integer = stored.dtype.kind in "iu"
    missing = stored == blank if integer and blank is not None else None
    if missing is not None and not missing.any():
        missing = None
    if integer and missing is None and bscale == 1:
        if bzero == 0:
            return stored
        bits = stored.dtype.itemsize * 8
        if stored.dtype.kind == "i" and bzero == 2 ** (bits - 1):
            # Signed storage of unsigned values: flipping the top bit is exactly "+ 2^(bits-1)".
            out = stored.view(np.dtype(f"u{stored.dtype.itemsize}"))
            out ^= out.dtype.type(1 << (bits - 1))
            return out
    # float32 holds every 16-bit integer exactly; wider integers need float64 to stay exact.
    out = stored.astype(np.float32 if stored.dtype.itemsize <= 2 else np.float64) if integer else stored
    if bscale != 1:
        out *= bscale
    if bzero != 0:
        out += bzero
    if missing is not None:
        out[missing] = np.nan
    return out


def read_raw(exposure: Exposure) -> np.ndarray:
    """Stored ADU with BZERO/BSCALE applied, native-endian, shape (h, w) or (3, h, w). A private copy."""
    path, name = exposure.path, exposure.name
    if is_raw_name(path):
        return read_raw_pixels(exposure)
    if is_xisf_name(path):
        return read_xisf_pixels(exposure)
    with _open(path) as hdul:
        if exposure.file_size and os.path.getsize(path) != exposure.file_size:
            raise FitsReadError(f"{name} has changed since it was imported. Import it again.")
        try:
            hdu = hdul[exposure.hdu_index]
        except IndexError:
            raise FitsReadError(
                f"{name} no longer has the image that was imported. Import it again."
            ) from None
        shape = _image_shape(hdu.header)
        if shape is None:
            raise FitsReadError(f"{name} holds no usable image.")
        _check_complete(hdu, path)
        # Read the scaling before touching .data: astropy edits the header when data are loaded.
        bzero, bscale = float(hdu.header.get("BZERO", 0)), float(hdu.header.get("BSCALE", 1))
        blank = number(hdu.header.get("BLANK"))
        data = hdu.data
        if data is None or data.size == 0:
            raise FitsReadError(f"{name} has a header but no pixels.")
        stored = np.array(data, dtype=data.dtype.newbyteorder("="), order="C", copy=True)
        del data, hdu.data  # drops the memory map, so the user's file is not kept open
        if shape != stored.shape:
            raise FitsReadError(f"{name} has pixels that do not match its header.")
        area = light_area(hdu.header)
        # Files imported before the border was left out keep their size, or nothing measured on them would fit any more.
        if area is not None and (exposure.width, exposure.height) == (area[2] - area[0], area[3] - area[1]):
            stored = stored[area[1] : area[3], area[0] : area[2]].copy()
    raw = _scaled(stored, bzero, bscale, None if blank is None else int(blank))
    return raw[0] if raw.ndim == 3 and raw.shape[0] == 1 else raw


# ---- analysis planes -------------------------------------------------------------------------------
def default_plane(exposure: Exposure) -> str:
    return "G" if exposure.bayer_pattern or exposure.channels == 3 else "mono"


def plane_scale(exposure: Exposure) -> int:
    return 2 if exposure.bayer_pattern and exposure.channels == 1 else 1


def _cells(raw: np.ndarray, pattern: str, plane: str) -> list[np.ndarray]:
    """Views of the pixels of one colour, one array per position in the 2x2 cell. Odd edges are cropped."""
    h, w = raw.shape[0] // 2 * 2, raw.shape[1] // 2 * 2
    return [raw[i // 2 : h : 2, i % 2 : w : 2] for i, colour in enumerate(pattern) if colour == plane]


def bayer_plane(raw: np.ndarray, pattern: str, plane: str) -> np.ndarray:
    """float32 mean of the real pixels of one colour in each 2x2 cell. Nothing is interpolated."""
    cells = _cells(raw, pattern, plane)
    out = np.array(cells[0], dtype=np.float32, order="C")
    for extra in cells[1:]:
        out += extra
    if len(cells) > 1:
        out /= len(cells)
    return out


def bayer_any(mask: np.ndarray, pattern: str, plane: str) -> np.ndarray:
    """True where any pixel contributing to the superpixel is True."""
    cells = _cells(mask, pattern, plane)
    out = np.array(cells[0], dtype=bool, order="C")
    for extra in cells[1:]:
        out |= extra
    return out


def saturation_level(raw: np.ndarray, header: dict[str, Any]) -> float:
    """ADU at or above which a pixel is treated as saturated; infinity if no limit can be defended.

    The lowest of these applies, then 1 % is taken off because response is not linear right up to the limit:
    * SATURATE/SATLEVEL in the header (DATAMAX is ignored: many programs store the image maximum there);
    * the largest value the camera could store. 12- and 14-bit cameras scaled to 16 bits leave the low bits
      zero, so their top value is 65520 or 65532 rather than 65535;
    * the image maximum when many pixels share it exactly, which is what clipping at a lower level (full well,
      or unscaled 12/14-bit data) looks like. In unclipped data the maximum belongs to one or two pixels;
    * the place where pixels pile up below the maximum (see ``_pile_up``): many DSLRs clip at a few neighbouring values,
      and a handful of pixels lie one or two above them.
    """
    limits: list[float] = []
    stated = next((v for k in ("SATURATE", "SATLEVEL") if (v := number(header.get(k))) and v > 0), None)
    if stated is not None:
        limits.append(stated)
    top = float(np.nanmax(raw)) if raw.size and not np.all(np.isnan(raw[..., ::64])) else math.nan
    if raw.dtype.kind in "iu":
        limit = int(np.iinfo(raw.dtype).max)
        if raw.dtype.itemsize == 2 and raw.dtype.kind == "u":
            used = int(np.bitwise_or.reduce(raw, axis=None))
            step = min(used & -used, 16) if used else 1  # lowest bit ever set: 4 for 14-bit, 16 for 12-bit
            limit -= step - 1
        limits.append(float(limit))
    elif math.isfinite(top):
        if top <= 1.0:
            limits.append(1.0)  # normalised by processing software
        elif 256 < top <= 65535:
            limits.append(65535.0)
    if math.isfinite(top) and top > 0:
        shared = int(np.count_nonzero(raw == top))
        adc_top = raw.dtype.kind in "iu" and int(top) in (1023, 4095, 16383)
        full_scale = min(limits) if limits else top
        # 20 % of full scale keeps a flat, dark frame from being called clipped.
        if shared >= (3 if adc_top else 10) and (adc_top or top >= 0.2 * full_scale):
            limits.append(top)
        elif raw.dtype.kind == "u" and raw.dtype.itemsize == 2 and (piled := _pile_up(raw)) is not None:
            limits.append(piled)
    return 0.99 * min(limits) if limits else math.inf


def _pile_up(raw: np.ndarray) -> float | None:
    """The value at which 16-bit pixels are cut off, or None.

    The peak of a star that is not cut off has about as many pixels in its highest hundredth as in the hundredth below,
    and usually fewer. Many more can only come from clipping. The 10th highest pixel stands for the maximum, so that a few
    odd ones do not matter. It must be far above the typical pixel: an even, dark exposure is narrow but not clipped.
    """
    counts = np.bincount(raw.ravel(), minlength=65536)
    above = np.cumsum(counts[::-1])[::-1]  # pixels at this value or higher
    if above[0] < 10:
        return None
    top = int(np.flatnonzero(above >= 10)[-1])
    typical = int(np.searchsorted(np.cumsum(counts), raw.size / 2))
    edge, lower = math.ceil(0.99 * top), math.ceil(0.98 * top)
    highest, below = int(above[edge]), int(above[lower] - above[edge])
    return float(top) if top >= 2 * typical and top > 200 and highest >= 50 and highest > 5 * below else None


def _warn_if_green_is_wrong(raw: np.ndarray, pattern: str, name: str) -> None:
    """Both green pixels see the same light, so their sky levels should agree. If the other diagonal agrees far
    better, the recorded pattern or row order is probably wrong. Logged only: the header stays in charge."""
    h, w = raw.shape[0] // 2 * 2, raw.shape[1] // 2 * 2
    sky = [float(np.median(raw[i // 2 : h : 16, i % 2 : w : 16])) for i in range(4)]
    greens = [i for i, c in enumerate(pattern) if c == "G"]
    others = [i for i in range(4) if i not in greens]
    green_gap, other_gap = abs(sky[greens[0]] - sky[greens[1]]), abs(sky[others[0]] - sky[others[1]])
    if green_gap > 0.05 * max(*sky, 1.0) and green_gap > 5 * other_gap:
        log.warning(
            "%s: the Bayer pattern %s looks wrong for these pixels (sky levels %s)", name, pattern, sky
        )


def read_plane(exposure: Exposure, plane: str | None = None) -> Frame:
    """The analysis plane described in ``imaging/types.py``, cleaned with calibration frames if the exposure has any."""
    plane = plane or default_plane(exposure)
    return read_planes(exposure, (plane,))[plane]


def read_planes(exposure: Exposure, planes: Sequence[str]) -> dict[str, Frame]:
    """Several colours of one exposure, for which the file is read and calibrated only once."""
    colour = exposure.bayer_pattern is not None or exposure.channels == 3
    for plane in planes:
        if plane not in (("R", "G", "B") if colour else ("mono",)):
            raise FitsReadError(f"{exposure.name} has no “{plane}” plane.")
    stored = read_raw(exposure)
    if (stored.ndim == 3) != (exposure.channels == 3):
        raise FitsReadError(f"{exposure.name} has changed since it was imported. Import it again.")
    if stored.ndim == 3:
        return {p: _plane(exposure, stored["RGB".index(p)], [p])[p] for p in planes}
    return _plane(exposure, stored, planes)


def _plane(exposure: Exposure, raw: np.ndarray, planes: Sequence[str]) -> dict[str, Frame]:
    level = saturation_level(raw, exposure.header)
    hot = raw >= level if math.isfinite(level) else None
    if hot is not None and not hot.any():
        hot = None
    mosaic = exposure.bayer_pattern and exposure.channels == 1
    if mosaic:
        _warn_if_green_is_wrong(raw, exposure.bayer_pattern or "", exposure.name)
    step = None
    if exposure.calibration:  # after the clipped pixels were found, because that needs the stored values
        from . import calibration

        step = calibration.value_step(raw)
        raw = calibration.apply(raw, exposure)
    out = {}
    for plane in planes:
        if mosaic:
            clipped = None if hot is None else bayer_any(hot, exposure.bayer_pattern, plane)
            if clipped is not None and not clipped.any():
                clipped = None
            out[plane] = Frame(exposure, bayer_plane(raw, exposure.bayer_pattern, plane), plane, 2, clipped, level, step)
        else:
            out[plane] = Frame(exposure, np.array(raw, dtype=np.float32, order="C"), plane, 1, hot, level, step)
    return out
