"""Sky coordinates for exposures whose header holds none, found by the application itself (``catalogues/solver.py``, handed in as ``own``)
or by ASTAP: a separate, free program the user can install. Each stands in for the other.

The original files are only ever read. ASTAP writes its answer to a temporary folder of this application, and the
few numbers that make up a solution are stored beside the exposure's record, marked with where they came from.
"""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import tempfile
import time
import warnings
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core import paths
from ..core.errors import Cancelled, FitsReadError, JbvbsError
from ..core.models import Exposure
from ..core.settings import Settings
from .raw import is_raw_name

if TYPE_CHECKING:
    from astropy.wcs import WCS

    from ..core.store import Store

log = logging.getLogger("jbvbs.platesolve")

Position = tuple[float, float]
Own = Callable[[Exposure, Position | None], tuple[dict[str, Any] | None, str]]  # (solution or None, the reason if None)
ASTAP_KNOWS_MORE = "ASTAP, a free program, may still manage these: it knows many more stars. Settings, Analysis says how to use it."

HOME_PAGE = "https://www.hnsky.org/astap.htm"
INSTALL = (
    f"Get ASTAP (free) from {HOME_PAGE}: install the program and also a star database: D05 for a field of "
    "view above 0.6 degrees, D20 or D50 for a smaller one."
)
NO_PROGRAM = (
    "ASTAP was not found on this computer. It is needed to work out sky coordinates for exposures that have none. "
    f"{INSTALL} If it is already installed, enter its location in Settings."
)
NO_DATABASE = (
    f"ASTAP is installed, but its star database is missing or damaged. Get the D05 or D20 database from {HOME_PAGE} and "
    "install it in the same folder as ASTAP."
)

PROGRAMS = (
    ("astap_cli.exe", "astap.exe") if os.name == "nt" else ("astap_cli", "astap")
)  # the first opens no window
_DATABASE_FILE = re.compile(r"^[a-z]\d{2}_\d{4}\.(1476|290|001)$", re.IGNORECASE)

NEAR_DEG = 10.0  # search radius around a recorded position: covers a badly aligned mount, takes seconds
WIDE_DEG = 30.0
ALL_SKY_DEG = 180.0
TIMEOUT_S = 120.0
MAX_LONG_FAILURES = 2  # wide searches take minutes of full load, so a hopeless set-up gets no more
LARGE_PX = 2000  # images taller than this, and colour mosaics, are solved at half size
# Only the linear part of a solution is kept, so bending by the optics is not described. In a small trial with one
# telescope such solutions stayed under 5 pixels from ASIAIR's own; for other telescopes this has not been checked.
ERROR_PX = 5.0

_LINEAR = ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2")
WCS_KEY = re.compile(
    r"^(C(TYPE|RVAL|RPIX|UNIT|DELT|ROTA)[12]|CD[12]_[12]|PC[12]_[12]|PV[12]_\d+|(A|B|AP|BP)_(ORDER|DMAX|\d_\d)"
    r"|LONPOLE|LATPOLE|RADESYS|RADECSYS|EQUINOX)$"
)


# ---- reading a solution --------------------------------------------------------------------------------------
def build_wcs(cards: Mapping[str, Any], width: int, height: int) -> WCS | None:
    """Build and check a celestial WCS from header cards. Anything doubtful gives None, never a guess."""
    if width <= 0 or height <= 0:
        return None
    from astropy.io import fits
    from astropy.wcs import WCS

    # Some solvers record the size of the image they solved. If it differs, the solution is for other pixels.
    for key, size in (("IMAGEW", width), ("IMAGEH", height)):
        solved = cards.get(key)
        if isinstance(solved, (int, float)) and round(solved) != size:
            return None
    header = fits.Header()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # These come first: the standard wants the number of axes before any other WCS keyword.
            header["NAXIS"], header["NAXIS1"], header["NAXIS2"] = 2, width, height
            header["WCSAXES"] = 2  # a colour cube's third axis is not a coordinate
            for key, value in cards.items():
                if value is not None and WCS_KEY.match(key):
                    header[key] = value
            wcs = WCS(header, naxis=2)
            if not wcs.has_celestial or wcs.naxis != 2:
                return None
            corners = np.array(
                [[0, 0], [width - 1, height - 1], [width / 2, height / 2], [width / 2 + 1, height / 2]]
            )
            # Callers read the result as (RA, Dec). Galactic, ecliptic or swapped axes would be silently wrong.
            if not str(wcs.celestial.wcs.ctype[0]).upper().startswith("RA"):
                return None
            sky = wcs.celestial.all_pix2world(corners, 0)
            scale = np.sqrt(np.abs(np.linalg.det(wcs.celestial.pixel_scale_matrix))) * 3600
    except Exception as exc:  # wcslib and astropy raise many types for a bad solution
        log.info("sky coordinates not usable: %s", exc)
        return None
    # 0.01 to 300 arcsec per pixel spans everything from long focal lengths to a wide camera lens.
    if not np.isfinite(sky).all() or not 0.01 <= scale <= 300:
        return None
    return wcs.celestial


def plate_solution(e: Exposure) -> tuple[WCS, str] | None:
    """The WCS of the raw frame (0-based raw pixels) and its origin: "header", or the program that solved it."""
    wcs = build_wcs(e.header, e.width, e.height) if e.has_wcs else None
    if wcs is not None:
        return wcs, "header"
    cards = (e.solution or {}).get("cards")
    if not isinstance(cards, dict):
        return None
    wcs = build_wcs(cards, e.width, e.height)
    return None if wcs is None else (wcs, str((e.solution or {}).get("source") or "ASTAP"))


def parse_ini(text: str) -> dict[str, str]:
    """ASTAP's result file: one KEYWORD=value per line."""
    pairs = (line.split("=", 1) for line in text.splitlines() if "=" in line)
    return {k.strip().upper(): v.strip() for k, v in pairs}


def solution_from(ini: Mapping[str, str], wcs_text: str, width: int, height: int) -> dict[str, Any] | None:
    """What is stored on the exposure (without the time), or None if ASTAP's answer does not fit this image.

    The numbers come from the .ini file. The .wcs file repeats the whole header of the exposure, including the
    observing site and any distortion terms of an older solution, so only the version and image size are read there.
    """
    try:
        cards: dict[str, Any] = {k: float(ini[k]) for k in _LINEAR}
    except (KeyError, ValueError):
        return None
    # ASTAP puts its reference point at the middle of the image. Elsewhere means it solved another image of the file.
    if abs(cards["CRPIX1"] - (width + 1) / 2) > 1 or abs(cards["CRPIX2"] - (height + 1) / 2) > 1:
        return None
    for key, size in (("IMAGEW", width), ("IMAGEH", height)):
        found = re.search(rf"\b{key}\s*=\s*(\d+)", wcs_text)
        if found and int(found[1]) != size:
            return None
    # Always a plain tangent projection in ICRS: ASTAP's databases are made from Gaia positions.
    cards |= {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg", "RADESYS": "ICRS"}
    if build_wcs(cards, width, height) is None:
        return None
    version = re.search(r"ASTAP\w*\s+v?(\d[\d.]*\d)", wcs_text)
    scale = 3600 * math.sqrt(abs(cards["CD1_1"] * cards["CD2_2"] - cards["CD1_2"] * cards["CD2_1"]))
    return {
        "cards": cards,
        "source": f"ASTAP {version[1]}" if version else "ASTAP (version unknown)",
        "error_arcsec": round(ERROR_PX * scale, 2),
    }


# ---- finding the program -------------------------------------------------------------------------------------
def _install_folders() -> list[Path]:
    names = ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)")
    roots = [Path(v) for v in (os.environ.get(n) for n in names) if v]
    if local := os.environ.get("LOCALAPPDATA"):
        roots.append(Path(local) / "Programs")
    out = [r / "astap" for r in roots]
    return [*out, Path("C:/astap")] if os.name == "nt" else [*out, Path("/opt/astap")]


def find_astap(settings: Settings) -> Path | None:
    """The ASTAP program: the location in Settings first, then the usual folders, then PATH."""
    chosen = settings.astap_path.strip().strip('"')
    if chosen:
        p = Path(chosen).expanduser()
        # Only a program of this name is started, whatever the setting says.
        if p.is_file() and p.name.lower() in PROGRAMS:
            return p.resolve()
        if p.is_dir() and (found := _program_in(p)):
            return found
    # Relative entries of PATH are skipped: they would mean "whatever lies in the current folder".
    searched = [Path(d.strip('"')) for d in os.environ.get("PATH", "").split(os.pathsep) if d.strip('"')]
    for folder in [*_install_folders(), *(d for d in searched if d.is_absolute())]:
        if found := _program_in(folder):
            return found
    return None


def _program_in(folder: Path) -> Path | None:
    for name in PROGRAMS:
        try:
            if (folder / name).is_file():
                return (folder / name).resolve()
        except OSError:  # a disconnected drive in PATH
            return None
    return None


def find_database(exe: Path) -> Path | None:
    """The folder with ASTAP's star database, or None to let ASTAP look for itself."""
    here = exe.parent
    for folder in (here, here / "db", here / "data", here.parent / "db", *_install_folders()):
        try:
            if any(_DATABASE_FILE.match(p.name) for p in folder.iterdir()):
                return folder
        except OSError:
            continue
    return None


# ---- running it ----------------------------------------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class Attempt:
    radius: float  # degrees searched around the start position
    position: tuple[float, float] | None  # RA, Dec in degrees
    any_scale: bool = False  # do not trust the focal length and pixel size in the header


def attempts(position: tuple[float, float] | None, any_scale: bool = False) -> list[Attempt]:
    """What is tried in turn for one exposure, quickest first. ``any_scale``: the file does not say how large its field is."""
    if position is None:
        return [Attempt(ALL_SKY_DEG, None, any_scale)]
    return [Attempt(NEAR_DEG, position), Attempt(WIDE_DEG, position, any_scale=True)]


def command(
    exe: Path, e: Exposure, out: Path, database: Path | None, a: Attempt, source: Path | None = None
) -> list[str]:
    """ASTAP's arguments. Never -update, which would write into the user's file."""
    half = bool(e.bayer_pattern) or e.height > LARGE_PX
    args = [str(exe), "-f", str(source or Path(e.path)), "-o", str(out), "-wcs", "-sip", "n", "-r", f"{a.radius:g}"]
    args += ["-z", "2" if half and not a.any_scale else "0", "-threads", "1"]
    if a.position is not None:
        ra, dec = a.position
        args += ["-ra", f"{ra / 15:.6f}", "-spd", f"{dec + 90:.6f}"]
    if a.any_scale:
        args += ["-fov", "0"]
    if database is not None:
        args += ["-d", str(database)]
    return args


def run_quietly(
    args: Sequence[str], folder: Path, cancelled: Callable[[], bool], timeout: float
) -> int | None:
    """Exit code, or None after the time limit. No shell, no window, low priority; stopped when the user cancels."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    nothing = subprocess.DEVNULL
    process = subprocess.Popen(
        args, stdin=nothing, stdout=nothing, stderr=nothing, cwd=folder, creationflags=flags
    )
    end = time.monotonic() + timeout
    try:
        while True:
            try:
                return process.wait(0.2)
            except subprocess.TimeoutExpired:
                pass
            if cancelled():
                raise Cancelled("Cancelled by the user.")
            if time.monotonic() > end:
                return None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(10)


def explain(code: int | None, error: str) -> str:
    """Why there is no solution, for the user. ASTAP's own text is used when it gives one.

    The command-line version of ASTAP answers 1 even for a missing database, so its text counts more than the code.
    """
    text = error.strip().rstrip(".!")
    if code is None:
        return f"ASTAP found no solution within {TIMEOUT_S:.0f} seconds."
    if code in (32, 33) or "star database" in text.lower():
        raise JbvbsError(NO_DATABASE)
    if code == 2:
        return "ASTAP found too few stars in the image."
    if code == 16 or "reading image" in text.lower():
        return "ASTAP could not read the file."
    if text:
        return f"ASTAP reported: {text}."
    return "The star pattern could not be matched with the sky. Clouds, trailed stars or a wrong focal length can cause this."


def needs_copy(path: str) -> bool:
    """Whether ASTAP gets a FITS copy, because it needs a second program for this kind of file or cannot open it."""
    return is_raw_name(path) or path.lower().endswith(".xisf")


def fits_copy(e: Exposure, folder: Path) -> Path:
    """A raw photo or XISF file as a FITS file in ``folder``. Same pixels, same places."""
    from astropy.io import fits

    from .reader import read_raw

    hdu = fits.PrimaryHDU(read_raw(e))
    for key in ("FOCALLEN", "XPIXSZ", "EXPTIME", "DATE-OBS", "BAYERPAT"):
        if e.header.get(key) is not None:
            hdu.header[key] = e.header[key]
    if "XPIXSZ" in hdu.header:
        hdu.header["YPIXSZ"] = hdu.header["XPIXSZ"]
    path = folder / "photo.fits"
    hdu.writeto(path)
    return path


def _state(path: Path) -> tuple[int, int]:
    s = path.stat()
    return s.st_size, s.st_mtime_ns


def solve_exposure(
    e: Exposure, exe: Path, database: Path | None, tries: Sequence[Attempt], cancelled: Callable[[], bool]
) -> tuple[dict[str, Any] | None, str]:
    """(solution or None, reason if None). Raises JbvbsError when no exposure can be solved with this ASTAP."""
    source = Path(e.path)
    try:
        before = _state(source)
    except OSError:
        return None, "The file could not be found or opened."
    reason = ""
    for a in tries:
        with tempfile.TemporaryDirectory(
            prefix="platesolve-", dir=paths.cache_dir(), ignore_cleanup_errors=True
        ) as folder:
            out = Path(folder) / "result"
            try:
                copy = fits_copy(e, Path(folder)) if needs_copy(e.path) else None
                code = run_quietly(command(exe, e, out, database, a, copy), Path(folder), cancelled, TIMEOUT_S)
            except FitsReadError as exc:
                return None, str(exc)
            except OSError as exc:
                raise JbvbsError(f"ASTAP could not be started ({exc.strerror or exc}). {INSTALL}") from exc
            finally:
                try:
                    changed = _state(source) != before
                except OSError:
                    changed = False  # the drive was disconnected, which is reported by the next exposure
                if changed:
                    raise JbvbsError(
                        f"{e.name} changed on disk while ASTAP was reading it, so plate solving was stopped."
                    )
            ini, wcs_text = parse_ini(_text(out.with_suffix(".ini"))), _text(out.with_suffix(".wcs"))
        if ini.get("PLTSOLVD", "").upper().startswith("T"):
            solution = solution_from(ini, wcs_text, e.width, e.height)
            if solution is not None:
                now = datetime.now(UTC).isoformat(timespec="seconds")
                return {**solution, "when": now}, ""
            reason = "ASTAP's solution does not fit this image, so it was not used."
        else:
            reason = explain(code, ini.get("ERROR", ""))
        if code in (2, 16):  # another search area cannot help
            break
    return None, reason


def _with_astap(
    e: Exposure, exe: Path, database: Path | None, position: Position | None, only_near: bool, cancelled: Callable[[], bool]
) -> tuple[dict[str, Any] | None, str]:
    tries = attempts(position, is_raw_name(e.path) and not (e.focal_length_mm and e.pixel_size_um))
    if only_near:
        tries = [a for a in tries if a.radius <= NEAR_DEG]
    if not tries:
        return None, "Not tried with ASTAP: the file records no position, and similar exposures could not be solved either."
    return solve_exposure(e, exe, database, tries, cancelled)


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _setup(e: Exposure) -> tuple:
    return e.camera, e.width, e.height, e.focal_length_mm, e.object_name


def solve_dataset(
    store: Store,
    dataset_id: int,
    settings: Settings,
    progress: Callable[[float, str], None],
    cancelled: Callable[[], bool],
    own: Own | None = None,
    only: Collection[int] | None = None,
) -> dict[str, Any]:
    """Solve every light exposure without usable sky coordinates (or those of ``only``), one after another. Each result is saved at once."""
    lights = store.exposures(dataset_id, include_excluded=False, lights_only=True)
    todo = [e for e in lights if (only is None or e.id in only) and plate_solution(e) is None]
    out: dict[str, Any] = {"solved": 0, "already": len(lights) - len(todo), "failed": [], "messages": []}
    if not todo:
        return out
    exe = find_astap(settings)
    if exe is None and own is None:
        raise JbvbsError(NO_PROGRAM)
    database = find_database(exe) if exe is not None else None
    used: set[str] = set()
    known: dict[tuple, tuple[float, float]] = {}  # set-up -> where it pointed last
    for e in lights:
        if e.solution and plate_solution(e) is not None:
            known[_setup(e)] = (e.solution["cards"]["CRVAL1"], e.solution["cards"]["CRVAL2"])
    failures: dict[tuple, int] = {}
    for i, e in enumerate(todo):
        if cancelled():
            raise Cancelled("Cancelled by the user.")
        progress(i / len(todo), f"Finding sky coordinates of {e.name}")
        setup = _setup(e)
        position = known.get(setup)
        if e.ra_deg is not None and e.dec_deg is not None:
            position = (e.ra_deg, e.dec_deg)
        solution, reason = None, ""
        if own is not None and (settings.solver != "astap" or exe is None):
            solution, reason = own(e, position)
        if solution is None and exe is not None:
            solution, theirs = _with_astap(e, exe, database, position, setup in known or failures.get(setup, 0) >= MAX_LONG_FAILURES, cancelled)
            reason = f"{reason} {theirs}".strip()
            if solution is None and own is not None and settings.solver == "astap":
                solution, mine = own(e, position)
                reason = f"{reason} {mine}".strip()
        if solution is None:
            out["failed"].append([e.name, reason])
            failures[setup] = failures.get(setup, 0) + 1
            continue
        assert e.id is not None
        store.set_plate_solution(e.id, solution)
        out["solved"] += 1
        known[setup] = (solution["cards"]["CRVAL1"], solution["cards"]["CRVAL2"])
        if solution["source"] not in used:
            used.add(solution["source"])
            out["messages"].append(
                f"Solved with {solution['source']}. Positions are estimated to be good to {solution['error_arcsec']:.0f} "
                "arcsec, worst in the corners. The original files were not changed."
            )
    if out["failed"] and exe is None:
        out["messages"].append(ASTAP_KNOWS_MORE)
    progress(1.0, "Sky coordinates finished")
    return out
