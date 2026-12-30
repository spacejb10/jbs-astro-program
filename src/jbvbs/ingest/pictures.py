"""Open one picture for the Deep Sky page: a stack, a processed picture (also PNG or JPEG) or a single exposure.

These pictures are read straight from the file and never enter a dataset, so no analysis can use them. The file is only
ever read. Position (0, 0) is the first pixel of ``raw``, which is turned over when needed so that the sky is not mirrored.
"""

from __future__ import annotations

import json
import logging
import math
import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core import paths
from ..core.errors import FitsReadError, JbvbsError
from ..core.models import Exposure
from ..core.settings import Settings
from . import platesolve
from .headers import parse_header, shift_pattern
from .reader import content_id, is_image_name, read_exposure, read_raw
from .xisf import UNSURE

if TYPE_CHECKING:
    from astropy.wcs import WCS

log = logging.getLogger("jbvbs.pictures")

TIFF_NAMES = (".tif", ".tiff")
PHOTO_NAMES = (".png", ".jpg", ".jpeg")
MIN_SIDE = 16
OFF_SCREEN = 0.05  # a position this far outside, as a share of the picture, is not worth the exact calculation
NO_POSITION = "This file does not say where in the sky it was taken."
TIFF_POSITION = (
    "This TIFF carries a position, but not which way up the picture was when it was found, so it could be mirrored. It is not used. "
    "The FITS version of the same picture works."
)
PHOTO_POSITION = "PNG and JPEG files cannot say where in the sky they were taken."
BY_HAND = (
    "What you can do: open the picture in ASTAP or Siril, run “plate solve” there, save a copy as FITS and open that copy here. "
    "If it was cropped, rotated or enlarged a lot, try the stack as it came out of the stacking program. An ordinary exposure "
    "of the same target from your telescope usually has a position already."
)


@dataclass(slots=True)
class Picture:
    path: Path
    raw: np.ndarray  # (h, w) or (3, h, w), as stored but possibly turned over
    bayer: str | None
    exposure: Exposure  # what the header says; never stored in the database
    wcs: WCS | None = None  # for the rows as they are stored in the file
    flipped: bool = False  # raw is upside down compared with the file
    solved_by: str = ""  # "header" or the program
    note: str = ""  # why there is no position, where the reason is known
    moved: float = 0.0  # degrees by which the position in the file was wrong, if the stars have shown that
    doubtful: bool = False  # the stars do not stand where the position says, and no better one was found
    white: float | None = None  # set if the picture was already brightened by its maker: the value that is shown as white

    @property
    def shape(self) -> tuple[int, int]:
        return self.raw.shape[-2], self.raw.shape[-1]

    @property
    def is_stack(self) -> bool:
        return self.exposure.is_stack or self.raw.ndim == 3  # no camera writes three finished colours for one exposure

    @property
    def scale(self) -> float:
        """Arcseconds per pixel."""
        assert self.wcs is not None
        return float(math.sqrt(abs(np.linalg.det(self.wcs.pixel_scale_matrix)))) * 3600

    def _turn(self, y: Any) -> Any:
        return self.shape[0] - 1 - y if self.flipped else y

    def sky_at(self, x: Any, y: Any) -> tuple[Any, Any]:
        """RA and Dec of many pixels at once."""
        assert self.wcs is not None
        ra, dec = self.wcs.all_pix2world(x, self._turn(y), 0)
        return ra, dec

    def to_sky(self, x: float, y: float) -> tuple[float, float]:
        ra, dec = self.sky_at(x, y)
        return float(ra), float(dec)

    def to_pixels(self, ra: Any, dec: Any) -> tuple[np.ndarray, np.ndarray]:
        """Pixel positions, NaN for anything outside the picture."""
        assert self.wcs is not None
        ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
        x, y = np.full(len(ra), np.nan), np.full(len(ra), np.nan)
        if not len(ra):
            return x, y
        h, w = self.shape
        centre = self.wcs.all_pix2world((w - 1) / 2, (h - 1) / 2, 0)
        a0, d0 = np.radians(float(centre[0])), np.radians(float(centre[1]))
        a, d = np.radians(ra), np.radians(dec)
        front = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0) > 0  # the far side would project onto it too
        lx, ly = self.wcs.wcs_world2pix(ra, dec, 0)
        near = front & (lx > -OFF_SCREEN * w) & (lx < (1 + OFF_SCREEN) * w) & (ly > -OFF_SCREEN * h) & (ly < (1 + OFF_SCREEN) * h)
        if near.any():
            px, py = self.wcs.all_world2pix(ra[near], dec[near], 0, quiet=True)
            inside = (px >= -0.5) & (px < w - 0.5) & (py >= -0.5) & (py < h - 0.5)
            x[near], y[near] = np.where(inside, px, np.nan), np.where(inside, self._turn(py), np.nan)
        return x, y

    def field(self) -> tuple[float, float, float]:
        """(RA, Dec, radius in degrees) of the circle around the picture."""
        h, w = self.shape
        ra, dec = self.to_sky((w - 1) / 2, (h - 1) / 2)
        far = 0.0
        for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            a, d = self.to_sky(x, y)
            r = math.radians
            s = math.sin(r(d - dec) / 2) ** 2 + math.cos(r(d)) * math.cos(r(dec)) * math.sin(r(a - ra) / 2) ** 2
            far = max(far, math.degrees(2 * math.asin(min(1.0, math.sqrt(s)))))
        return ra, dec, far

    def north(self) -> float:
        """Degrees from up to north, turning clockwise on the screen."""
        h, w = self.shape
        ra, dec = self.to_sky(w / 2, h / 2)
        step = self.scale * min(h, w) / 3600 / 20 * (1 if dec < 80 else -1)
        x, y = self.wcs.all_world2pix(ra, dec + step, 0, quiet=True)  # type: ignore[union-attr]
        dx, dy = float(x) - w / 2, float(self._turn(y)) - h / 2
        return math.degrees(math.atan2(dx, -dy)) + (180 if step < 0 else 0)


def is_picture_name(name: str) -> bool:
    return is_image_name(name) or name.lower().endswith(TIFF_NAMES + PHOTO_NAMES)


def open_picture(path: str | Path) -> Picture:
    path = Path(path)
    if not is_picture_name(path.name):
        raise FitsReadError(f"{path.name} cannot be opened here. FITS, XISF, TIFF, PNG and JPEG pictures and raw photos can.")
    try:
        kind = path.suffix.lower()
        p = _open_tiff(path) if kind in TIFF_NAMES else _open_photo(path) if kind in PHOTO_NAMES else _open_fits(path)
    except FileNotFoundError as exc:
        raise FitsReadError(f"{path.name} is no longer at {path}.") from exc
    if p.raw.dtype == np.float64:
        p.raw = p.raw.astype(np.float32)
    if p.white is None and p.is_stack:
        p.white = finished_white(p.raw)
    stored = _stored().get(p.exposure.content_id)
    if stored and stored.get("instead"):  # the stars have shown that the position in the file is wrong
        p.exposure.has_wcs = False
        p.moved = stored["instead"]
    found = platesolve.plate_solution(p.exposure)
    if found is None and stored:
        p.exposure.solution = stored
        found = platesolve.plate_solution(p.exposure)
    return with_solution(p, *found) if found else p


def finished_white(raw: np.ndarray) -> float | None:
    """The value of white if the picture was already brightened in an editor, None if it still needs that to be seen.

    Straight out of stacking the sky is dark and very even. Brightening lifts both the sky and its noise.
    """
    if raw.dtype == np.uint8:
        return 255.0
    part = raw[..., ::7, ::7]
    part = part[np.isfinite(part) & (part != 0)]
    if raw.dtype == np.uint16:
        white = 65535.0
    elif raw.dtype.kind == "f" and part.size and part.max() <= 1.001:
        white = 1.0
    else:
        return None
    if not part.size:
        return None
    sky = float(np.median(part))
    noise = 1.4826 * float(np.median(np.abs(part - np.float32(sky))))
    return white if sky > 0.03 * white and noise > 0.004 * white else None


def with_solution(p: Picture, wcs: WCS, origin: str) -> Picture:
    """Turn the picture over if it would show the sky mirrored: east is to the left when north is up."""
    if p.flipped or np.linalg.det(wcs.pixel_scale_matrix) > 0:
        return replace(p, wcs=wcs, solved_by=origin)
    bayer = p.bayer and shift_pattern(p.bayer, 0, (p.shape[0] - 1) % 2)
    return replace(p, raw=p.raw[..., ::-1, :], bayer=bayer, wcs=wcs, flipped=True, solved_by=origin)


def _open_fits(path: Path) -> Picture:
    e = read_exposure(path)
    return Picture(path, read_raw(e), e.bayer_pattern if e.channels == 1 else None, e, note=UNSURE if UNSURE in e.issues else "")


# ---- TIFF --------------------------------------------------------------------------------------
_CARD = re.compile(r"^\s*([A-Z][A-Z0-9_-]{0,7})\s*=\s*('(?:[^']|'')*'|[^/]*)", re.MULTILINE)


def cards_in(text: str) -> dict[str, Any]:
    """A FITS header that a program such as Siril copied into the description of a TIFF file."""
    out: dict[str, Any] = {}
    for key, value in _CARD.findall(text):
        value = value.strip()
        if value.startswith("'"):
            out[key] = value.strip("'").replace("''", "'").rstrip()
        elif value in ("T", "F"):
            out[key] = value == "T"
        else:
            try:
                out[key] = int(value) if re.fullmatch(r"[+-]?\d+", value) else float(value)
            except ValueError:
                continue
    return out


def planes(a: np.ndarray, name: str) -> np.ndarray:
    """(h, w) or (3, h, w) from the ways TIFF files arrange their channels. A fourth channel (transparency) is dropped."""
    a = np.squeeze(a)
    if a.ndim == 3 and a.shape[-1] in (2, 3, 4) and a.shape[0] > 4:
        a = np.moveaxis(a, -1, 0)
    if a.ndim == 3 and a.shape[0] == 2:
        a = a[0]
    elif a.ndim == 3 and a.shape[0] in (3, 4):
        a = a[:3]
    if a.ndim not in (2, 3) or min(a.shape[-2:]) < MIN_SIDE or a.dtype.kind not in "uif":
        raise FitsReadError(f"{name} does not hold an ordinary picture.")
    return np.ascontiguousarray(a.astype(a.dtype.newbyteorder("=")))


def _open_tiff(path: Path) -> Picture:
    import tifffile

    text = ""
    try:
        with tifffile.TiffFile(path) as f:
            page = f.pages[0]
            text = str(page.tags["ImageDescription"].value) if "ImageDescription" in page.tags else ""
            try:
                a = page.asarray()
            except (ValueError, ImportError):  # a kind of compression it cannot unpack by itself, such as LZW
                a = _by_qt(path)
    except (tifffile.TiffFileError, IndexError, KeyError) as exc:
        raise FitsReadError(f"{path.name} is damaged or not a TIFF picture.") from exc
    except PermissionError as exc:
        raise FitsReadError(f"{path.name} cannot be opened: permission denied or in use by another program.") from exc
    p = _finished(path, planes(a, path.name), cards_in(text))
    p.note = TIFF_POSITION if "CRVAL1" in cards_in(text) else ""
    return p


def _open_photo(path: Path) -> Picture:
    if not path.exists():
        raise FileNotFoundError(path)
    p = _finished(path, planes(_by_qt(path), path.name), {})
    p.white, p.note = 65535.0, PHOTO_POSITION  # these kinds of file are made for looking at
    return p


def _finished(path: Path, raw: np.ndarray, cards: dict[str, Any]) -> Picture:
    """A picture in a format without a FITS header. It always counts as a stack, so nothing can take it for an exposure."""
    # Some of these programs count rows from the bottom and write TIFF from the top, others do not. A position that may
    # be upside down is worse than none, so only the pointing is taken from the text, as a start for solving.
    header = {k: v for k, v in cards.items() if not platesolve.WCS_KEY.match(k)}
    header |= {"NAXIS": raw.ndim, "NAXIS1": raw.shape[-1], "NAXIS2": raw.shape[-2]}
    if raw.ndim == 3:
        header["NAXIS3"] = 3
    e = parse_header(header, str(path))
    e.bayer_pattern, e.has_wcs, e.is_stack = None, False, True
    e.file_size, e.content_id = path.stat().st_size, content_id(path)
    return Picture(path, raw, None, e)


def _by_qt(path: Path) -> np.ndarray:
    from PySide6.QtGui import QImage, QImageReader

    QImageReader.setAllocationLimit(2048)
    reader = QImageReader(str(path))
    image = reader.read()
    if image.isNull():
        raise FitsReadError(f"{path.name} is damaged, or packed in a way that cannot be read here. Save it again as PNG, or as TIFF without compression.")
    gray = image.format() in (QImage.Format.Format_Grayscale16, QImage.Format.Format_Grayscale8)
    image = image.convertToFormat(QImage.Format.Format_Grayscale16 if gray else QImage.Format.Format_RGBX64)
    n = 1 if gray else 4
    rows = np.frombuffer(image.constBits(), np.uint16).reshape(image.height(), image.bytesPerLine() // 2)
    out = rows[:, : image.width() * n].reshape(image.height(), image.width(), n)
    return out[..., 0].copy() if gray else out[..., :3].copy()


# ---- solving -----------------------------------------------------------------------------------
def _solutions_file() -> Path:
    folder = paths.home() / "deep sky"
    folder.mkdir(exist_ok=True)
    return folder / "positions.json"


def _stored() -> dict[str, Any]:
    try:
        found = json.loads(_solutions_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


@contextmanager
def _small_copy(p: Picture) -> Iterator[tuple[Path, Exposure, int]]:
    """(folder, a small FITS copy with what the file says about it, how many times smaller) for finding the stars."""
    from astropy.io import fits

    plane = green(p)
    k = 2 if p.bayer else 1
    with tempfile.TemporaryDirectory(prefix="deepsky-", dir=paths.cache_dir(), ignore_cleanup_errors=True) as folder:
        copy = Path(folder) / "picture.fit"
        top = float(np.nanmax(plane)) or 1.0
        fits.PrimaryHDU(np.nan_to_num(plane * np.float32(60000 / top)).clip(0, 65535).astype(np.uint16)).writeto(copy)
        yield Path(folder), replace(p.exposure, path=str(copy), width=plane.shape[1], height=plane.shape[0], bayer_pattern=None, header={}, has_wcs=False), k


def _for_matching(e: Exposure, k: int) -> Exposure:
    return replace(e, pixel_size_um=e.pixel_size_um and e.pixel_size_um * k, is_stack=False, channels=1, hdu_index=0, calibration=None,
                   file_size=Path(e.path).stat().st_size)  # fmt: skip


Correct = Callable[[Exposure, tuple[float, float], np.ndarray], tuple[bool | None, dict[str, Any] | None]]


def check_position(p: Picture, correct: Correct) -> Picture:
    """Compare a position from the file with the stars. ``correct`` says whether it fits, and the right one if it found that instead."""
    if p.wcs is None or not (p.solved_by == "header" or p.solved_by.startswith("ASTAP")):
        return p
    plain = p
    if p.flipped:  # back to the rows as they are in the file, which every position is meant for
        bayer = p.bayer and shift_pattern(p.bayer, 0, (p.shape[0] - 1) % 2)
        plain = replace(p, raw=p.raw[..., ::-1, :], bayer=bayer, flipped=False)
    h, w = p.shape
    x, y = (w - 1) / 2, (h - 1) / 2
    ra, dec = (np.asarray(v, float) for v in p.wcs.all_pix2world([x, x + 1, x], [y, y, y + 1], 0))  # type: ignore[union-attr]
    if not np.isfinite([ra, dec]).all():
        return p
    east = ((ra[1:] - ra[0] + 180) % 360 - 180) * math.cos(math.radians(dec[0]))
    matrix = np.array([east, dec[1:] - dec[0]])
    at = (float(ra[0]), float(dec[0]))
    with _small_copy(plain) as (_folder, e, k):
        fits, solution = correct(_for_matching(e, k), at, matrix * k)
    if fits is not False:
        return p
    wcs = None
    if solution is not None:
        solution = {**solution, "cards": _enlarge(solution["cards"], k)}
        wcs = platesolve.build_wcs(solution["cards"], w, h)
    if wcs is None or solution is None:
        return replace(p, doubtful=True)
    a, d = (float(v) for v in wcs.all_pix2world(x, y, 0))
    r = math.radians
    s = math.sin(r(d - at[1]) / 2) ** 2 + math.cos(r(d)) * math.cos(r(at[1])) * math.sin(r(a - at[0]) / 2) ** 2
    moved = max(math.degrees(2 * math.asin(min(1.0, math.sqrt(s)))), 1e-6)  # never 0: that means nothing was wrong
    solution["instead"] = moved
    plain.exposure.has_wcs = False
    _keep(plain, solution)
    return replace(with_solution(replace(plain, wcs=None), wcs, str(solution["source"])), moved=moved)


def _keep(p: Picture, solution: dict[str, Any]) -> None:
    solution.setdefault("when", datetime.now(UTC).isoformat(timespec="seconds"))
    kept = _stored() | {p.exposure.content_id: solution}
    target = _solutions_file()
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(kept), encoding="utf-8")
    tmp.replace(target)
    p.exposure.solution = solution


def solve(p: Picture, settings: Settings, cancelled: Callable[[], bool] = lambda: False, own: platesolve.Own | None = None) -> Picture:
    """Find the position, with the application's own matching (``own``) or ASTAP. Both get a small copy, never the user's file.
    Raises JbvbsError in plain words."""
    if p.wcs is not None:
        raise JbvbsError("This picture already has a position.")
    exe = platesolve.find_astap(settings)
    if exe is None and own is None:
        raise JbvbsError(platesolve.NO_PROGRAM)
    with _small_copy(p) as (_folder, e, k):
        at = None if e.ra_deg is None or e.dec_deg is None else (e.ra_deg, e.dec_deg)
        # The copy carries no focal length, so ASTAP has to find the scale itself.
        tries = [replace(a, any_scale=True) for a in platesolve.attempts(at)]
        ways: list[Callable[[], tuple[dict[str, Any] | None, str]]] = []
        if own is not None:
            mine = _for_matching(e, k)
            ways.append(lambda: own(mine, at))
        if exe is not None:
            ways.insert(0 if settings.solver == "astap" else len(ways),
                        lambda: platesolve.solve_exposure(e, exe, platesolve.find_database(exe), tries, cancelled))  # fmt: skip
        solution, reasons = None, []
        for way in ways:
            solution, reason = way()
            if solution is not None:
                break
            reasons.append(reason)
    if solution is None:
        raise JbvbsError(" ".join([*reasons, *([platesolve.ASTAP_KNOWS_MORE] if exe is None else [])]))
    solution = {**solution, "cards": _enlarge(solution["cards"], k), "when": datetime.now(UTC).isoformat(timespec="seconds")}
    wcs = platesolve.build_wcs(solution["cards"], p.shape[1], p.shape[0])
    if wcs is None:
        raise JbvbsError("The answer does not fit this picture, so it was not used.")
    _keep(p, solution)
    return with_solution(p, wcs, str(solution["source"]))


def _enlarge(cards: dict[str, Any], k: int) -> dict[str, Any]:
    """A solution for a picture reduced k times, expressed for the full one."""
    if k == 1:
        return cards
    out = dict(cards)
    for key in ("CRPIX1", "CRPIX2"):
        out[key] = (cards[key] - 0.5) * k + 0.5
    for key in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        out[key] = cards[key] / k
    return out


def green(p: Picture) -> np.ndarray:
    """One float32 plane for finding things: the mean of the colours, or the green pixels of a mosaic at half size."""
    if p.raw.ndim == 3:
        out = p.raw[0].astype(np.float32)
        out += p.raw[1]
        out += p.raw[2]
        return out / np.float32(3)
    if p.bayer:
        from .reader import bayer_plane

        return bayer_plane(p.raw, p.bayer, "G")
    return p.raw.astype(np.float32)
