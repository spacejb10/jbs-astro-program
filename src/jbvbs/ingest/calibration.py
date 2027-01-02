"""Darks, flats and bias frames: optional, and never needed.

Calibration frames of a kind are combined once into a "prepared" frame in this application's own folder. Each light
exposure remembers which prepared frames fit it (``Exposure.calibration``), and ``reader.read_plane`` applies them to
the copy in memory whenever that exposure is measured. The user's files are only ever read.

    cleaned = (stored - dark) / flat + level of the dark

The level is added back so that values keep the scale of the file: nothing turns negative, and limits such as saturation,
which are taken from the untouched pixels, still mean the same.

A wrong calibration frame does more harm than none. So a kind is left out, and the reason told, whenever it does not fit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import statistics
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core import paths, threads
from ..core.errors import Cancelled, FitsReadError
from ..core.models import Exposure
from .headers import separation_days

if TYPE_CHECKING:
    from ..core.store import Store

log = logging.getLogger("jbvbs.ingest")

VERSION = 1  # raise when the prepared frames or the way they are applied change
KINDS = ("dark", "flat", "bias")

MIN_FRAMES = 3  # with fewer, a particle hit in one of them cannot be told from the sensor
MAX_FRAMES = 30  # more add little, and the pixels of all of them are on the disk while they are combined
TRIM = 0.1  # share of the lowest and of the highest values of each pixel that is left out, at least one of each
SAME_TIME = 0.02  # exposure times that differ by less are the same setting
SAME_TEMPERATURE = 5.0  # degrees; the dark signal of common sensors doubles every 6 or so
TEMPERATURE_GAP = 2.0  # a wider gap between two darks separates two sets
FLAT_GAP_DAYS = 0.5  # flats of different days may show different dust
SAME_OPTICS = 0.05  # focal lengths that differ by more belong to different telescopes or reducers
FLAT_RANGE = (0.2, 5.0)  # outside, a flat says nothing useful about a pixel, which is then left as it is
_ROWS = 64

Progress = Callable[[float, str], None]


@dataclass(slots=True)
class Outcome:
    used: int = 0  # light exposures that will be cleaned
    lights: int = 0
    kinds: list[str] = field(default_factory=list)  # which of KINDS are used for at least one of them
    messages: list[str] = field(default_factory=list)  # what was left out, and why


@dataclass(slots=True)
class _Set:
    """Calibration frames that belong together, and the frame prepared from them."""

    kind: str
    members: list[Exposure]
    name: str = ""
    level: float = 0.0  # typical value of a prepared dark or bias frame
    n: int = 0
    failed: str = ""


# ---- what belongs together ---------------------------------------------------------------------------
def _agree(a: Any, b: Any) -> bool:
    """Equal, or not recorded in one of the two."""
    return a is None or b is None or a == b


def same_sensor(a: Exposure, b: Exposure) -> bool:
    return (
        (a.width, a.height, a.channels) == (b.width, b.height, b.channels)
        and _agree(a.camera and a.camera.casefold(), b.camera and b.camera.casefold())
        and (a.xbinning or 1, a.ybinning or 1) == (b.xbinning or 1, b.ybinning or 1)
        and _agree(a.bayer_pattern, b.bayer_pattern)
    )


def same_readout(a: Exposure, b: Exposure) -> bool:
    return same_sensor(a, b) and _agree(a.gain, b.gain) and _agree(a.offset, b.offset)


def same_length(a: Exposure, b: Exposure) -> bool:
    if a.exposure_s is None or b.exposure_s is None:
        return False
    return abs(a.exposure_s - b.exposure_s) <= SAME_TIME * max(a.exposure_s, b.exposure_s)


def same_light_path(a: Exposure, b: Exposure) -> bool:
    if not same_sensor(a, b) or (a.filter or "").casefold() != (b.filter or "").casefold():
        return False
    f, g = a.focal_length_mm, b.focal_length_mm
    return not f or not g or abs(f - g) <= SAME_OPTICS * max(f, g)


def _median(values: Sequence[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return statistics.median(known) if known else None


def _temperature_gap(a: float | None, b: float | None) -> float:
    return 0.0 if a is None or b is None else abs(a - b)


def _split(frames: list[Exposure], value: Callable[[Exposure], float | None], gap: float) -> list[list[Exposure]]:
    """Runs of frames whose values follow each other within ``gap``. Those without a value stay together."""
    known = sorted((e for e in frames if value(e) is not None), key=lambda e: value(e) or 0.0)
    out: list[list[Exposure]] = []
    for e in known:
        if out and (value(e) or 0.0) - (value(out[-1][-1]) or 0.0) <= gap:
            out[-1].append(e)
        else:
            out.append([e])
    rest = [e for e in frames if value(e) is None]
    return [*out, rest] if rest else out


def sort_out(frames: Sequence[Exposure]) -> list[_Set]:
    """Calibration frames in sets of equal settings."""
    rules: dict[str, Callable[[Exposure, Exposure], bool]] = {
        "bias": same_readout,
        "dark": lambda a, b: same_readout(a, b) and same_length(a, b),
        "flat": lambda a, b: same_light_path(a, b) and same_readout(a, b),
    }
    out: list[_Set] = []
    for kind, fits in rules.items():
        alike: list[list[Exposure]] = []
        for e in sorted((e for e in frames if e.image_type == kind), key=lambda e: e.content_id):
            home = next((g for g in alike if fits(g[0], e)), None)
            if home is None:
                alike.append([e])
            else:
                home.append(e)
        for group in alike:
            parts = [group]
            if kind == "dark":
                parts = _split(group, lambda e: e.ccd_temp, TEMPERATURE_GAP)
            elif kind == "flat":
                parts = _split(group, lambda e: e.jd_utc_mid, FLAT_GAP_DAYS)
            out += [_Set(kind, p) for p in parts]
    return out


def can_be_cleaned(e: Exposure) -> bool:
    """Single exposures as the camera stored them. Stacks and files another program calibrated are left alone."""
    done = str(e.header.get("CALSTAT") or "").upper()
    return e.is_light and not e.is_stack and e.channels == 1 and not ("D" in done or "F" in done)


def choose_dark(light: Exposure, sets: Sequence[_Set]) -> _Set | None:
    fitting = [
        (_temperature_gap(light.ccd_temp, _median([e.ccd_temp for e in s.members])), i)
        for i, s in enumerate(sets)
        if s.kind == "dark" and not s.failed and same_readout(light, s.members[0]) and same_length(light, s.members[0])
    ]
    gap, i = min(fitting, default=(math.inf, -1))
    return sets[i] if gap <= SAME_TEMPERATURE else None


def choose_bias(e: Exposure, sets: Sequence[_Set]) -> _Set | None:
    return next((s for s in sets if s.kind == "bias" and not s.failed and same_readout(e, s.members[0])), None)


def choose_flat(light: Exposure, sets: Sequence[_Set]) -> _Set | None:
    """The one taken nearest in time, because dust moves and cameras are turned."""
    fitting = [
        (separation_days(light.jd_utc_mid, _median([e.jd_utc_mid for e in s.members])), i)
        for i, s in enumerate(sets)
        if s.kind == "flat" and not s.failed and same_light_path(light, s.members[0])
    ]
    return sets[min(fitting)[1]] if fitting else None


# ---- preparing ---------------------------------------------------------------------------------------
def folder() -> Path:
    """Not inside the cache: clearing that must not take the calibration away from exposures that rely on it."""
    return paths.calibration_dir()


def _typical(image: np.ndarray) -> float:
    return float(np.nanmedian(image[::3, ::3]))  # an odd step visits all colours of the sensor


def trimmed_mean(block: np.ndarray) -> np.ndarray:
    """Mean over the first axis without the extremes, so one particle hit or star does not count. Sorts in place."""
    n = len(block)
    cut = min(max(1, round(TRIM * n)), (n - 1) // 2)
    block.sort(axis=0)
    return block[cut : n - cut].mean(axis=0, dtype=np.float32)


def _combine(stack: np.ndarray, n: int, cancelled: Callable[[], bool]) -> np.ndarray:
    out = np.empty(stack.shape[1:], np.float32)

    def combine(rows: slice) -> None:
        if cancelled():
            raise Cancelled("Cancelled by the user.")
        out[rows] = trimmed_mean(np.array(stack[:n, rows]))

    threads.each(combine, threads.pieces(out.shape[0], _ROWS))
    return out


def _prepare(
    s: _Set, under: np.ndarray | float, under_name: str, mosaic: bool, progress: Callable[[str], None], cancelled: Callable[[], bool]
) -> None:
    """Combine the members and store the result. ``under`` is the dark level to take off a flat first."""
    from .reader import read_raw, saturation_level

    use = s.members
    if len(use) > MAX_FRAMES:  # evenly spread over the set
        use = [use[round(i * (len(use) - 1) / (MAX_FRAMES - 1))] for i in range(MAX_FRAMES)]
    ids = [VERSION, s.kind, under_name, mosaic, TRIM, FLAT_RANGE, sorted(e.content_id for e in use), use[0].width, use[0].height]
    s.name = f"{s.kind}-{hashlib.blake2b(json.dumps(ids).encode(), digest_size=10).hexdigest()}"
    target, facts = folder() / f"{s.name}.npy", folder() / f"{s.name}.json"
    try:
        known = json.loads(facts.read_text(encoding="utf-8"))
        if target.is_file():
            s.level, s.n = float(known["level"]), int(known["n"])
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass

    first = use[0]
    shape = (first.height, first.width)
    # The places of the colour cell are handled apart, so that a flat does not change the colours.
    step = 2 if s.kind == "flat" and mosaic else 1
    phases = [(y, x) for y in range(step) for x in range(step)]
    need = shape[0] * shape[1] * (4 * len(use) + 4)
    if shutil.disk_usage(folder()).free < need + 500e6:
        s.failed = f"about {need / 1e9:.1f} GB of free disk space is needed to combine them"
        return
    why: list[str] = []
    levels: list[list[float]] = []
    with tempfile.TemporaryDirectory(dir=folder(), prefix="working-", ignore_cleanup_errors=True) as work:
        # On disk, not in memory: thirty exposures of 26 megapixels would not fit into a small laptop.
        stack: np.memmap | None = np.memmap(os.path.join(work, "stack"), np.float32, "w+", shape=(len(use), *shape))
        try:
            for e in use:
                if cancelled():
                    raise Cancelled("Cancelled by the user.")
                progress(f"Reading {e.name}")
                try:
                    raw = read_raw(e)
                except (FitsReadError, OSError) as exc:
                    why.append(str(exc))
                    continue
                if raw.shape != shape:
                    why.append(f"{e.name} has another size")
                    continue
                if s.kind == "flat":
                    limit = saturation_level(raw, e.header)
                    if math.isfinite(limit) and np.count_nonzero(raw[::3, ::3] >= limit) > 0.01 * raw[::3, ::3].size:
                        why.append("they are overexposed")
                        continue
                    floor = under if isinstance(under, float) else _typical(under)
                    if _typical(raw) - floor < 0.5 * max(floor, 1.0):
                        why.append("they are too dark")
                        continue
                    data = raw.astype(np.float32)
                    data -= under
                    each = [float(np.nanmedian(data[y::step, x::step][::3, ::3])) for y, x in phases]
                    if min(each) <= 0:
                        why.append("they are too dark")
                        continue
                    for (y, x), level in zip(phases, each, strict=True):
                        data[y::step, x::step] /= level
                else:
                    data = raw
                stack[len(levels)] = data
                levels.append([])
                del raw, data
            n = len(levels)
            if n < MIN_FRAMES:
                s.failed = why[0].rstrip(".") if why else f"at least {MIN_FRAMES} are needed"
                return
            progress(f"Combining {n} {s.kind} frames")
            out = _combine(stack, n, cancelled)
        finally:
            stack = None  # Windows cannot delete a file that is still mapped
    if s.kind == "flat":
        for y, x in phases:  # typical value exactly 1 for each colour
            out[y::step, x::step] /= float(np.nanmedian(out[y::step, x::step]))
        out[~((out >= FLAT_RANGE[0]) & (out <= FLAT_RANGE[1]))] = 1.0
        s.level = 1.0
    else:
        s.level = _typical(out)
        out[~np.isfinite(out)] = s.level
    s.n = n
    partial = target.with_suffix(".partial")
    with open(partial, "wb") as fh:
        np.save(fh, out)
    facts.write_text(json.dumps({"level": s.level, "n": n}), encoding="utf-8")
    partial.replace(target)


def prepare(store: Store, dataset_id: int, progress: Progress, cancelled: Callable[[], bool]) -> Outcome:
    """Find and combine the calibration frames of a dataset, and tell each light exposure which ones fit it.

    Nothing changes for exposures that nothing fits. Written in one step at the end, so stopping leaves all as it was.
    """
    everything = [e for e in store.exposures(dataset_id) if not e.excluded]
    frames = [e for e in everything if e.image_type in KINDS and e.channels == 1]
    lights = [e for e in everything if can_be_cleaned(e)]
    out = Outcome(lights=len(lights))
    if not frames or not lights:
        return out
    singles = [e for e in frames if not e.is_stack]
    if len(singles) < len(frames):
        out.messages.append(f"{len(frames) - len(singles)} finished master frames were left out: only the single frames can be used.")
    sets = sort_out(singles)
    done = 0

    def tell(text: str) -> None:
        nonlocal done
        done += 1
        progress(min(0.99, done / (len(singles) + len(sets))), text)

    # Darks and bias first: flats need them. Only what some exposure can use is prepared.
    for s in sets:
        if s.kind != "flat":
            _prepare(s, 0.0, "", False, tell, cancelled)
    ready = [s for s in sets if s.kind != "flat"]
    for s in sets:
        if s.kind != "flat":
            continue
        fits = [e for e in lights if same_light_path(e, s.members[0])]
        if not fits:
            continue
        f = s.members[0]
        exact = choose_dark(f, ready) or choose_bias(f, ready)
        near = exact or next((d for d in ready if not d.failed and same_readout(f, d.members[0])), None)
        if near is None:
            s.failed = "flats also need bias frames, or darks with the same gain"
            continue
        # A long dark holds glowing pixels that a short flat does not, so only its level is used.
        under = _open(near.name) if exact else near.level
        _prepare(s, under, near.name, any(e.bayer_pattern for e in [f, *fits]), tell, cancelled)
        del under

    recipes: dict[int, dict[str, Any] | None] = {}
    checked: dict[str, bool] = {}
    missing: dict[str, int] = {}
    for e in lights:
        if cancelled():
            raise Cancelled("Cancelled by the user.")
        assert e.id is not None
        dark = choose_dark(e, sets) or choose_bias(e, sets)
        if dark is not None:
            if dark.name not in checked:
                checked[dark.name] = _darker_than(dark, e)
            if not checked[dark.name]:
                missing["bright"] = missing.get("bright", 0) + 1
                dark = None
        flat = choose_flat(e, sets) if dark is not None else None
        if dark is None or (dark.kind == "bias" and any(s.kind == "dark" for s in sets)):
            missing["dark"] = missing.get("dark", 0) + 1
        if flat is None and any(s.kind == "flat" for s in sets):
            missing["flat"] = missing.get("flat", 0) + 1
        recipes[e.id] = None if dark is None else _recipe(dark, flat)
        if dark is not None:
            out.used += 1
            for s in (dark, flat):
                if s is not None and s.kind not in out.kinds:
                    out.kinds.append(s.kind)
    out.messages += _explain(sets, missing, len(lights))
    store.set_calibration(dataset_id, recipes)
    _tidy(store)
    progress(1.0, "Calibration frames ready")
    return out


def _recipe(dark: _Set, flat: _Set | None) -> dict[str, Any]:
    names = [VERSION, dark.name, flat.name if flat else None]
    return {
        "id": hashlib.blake2b(json.dumps(names).encode(), digest_size=6).hexdigest(),
        "dark": dark.name,
        "level": dark.level,
        "flat": flat.name if flat else None,
        "text": ", ".join(f"{s.n} {'bias frames' if s.kind == 'bias' else s.kind + 's'}" for s in (dark, flat) if s),
    }


def _darker_than(dark: _Set, light: Exposure) -> bool:
    """An exposure of the sky holds the dark signal and more. If it does not, the cap was off or the settings differ."""
    from .reader import read_raw

    try:
        return _typical(read_raw(light)) >= 0.98 * dark.level
    except (FitsReadError, OSError):
        return True  # reported when that exposure is measured


def _explain(sets: Sequence[_Set], missing: dict[str, int], lights: int) -> list[str]:
    words = {"dark": "darks", "flat": "flats", "bias": "bias frames"}
    out = []
    for kind in KINDS:
        reasons = {s.failed for s in sets if s.kind == kind and s.failed}
        out += [f"Some {words[kind]} were not used: {r}." for r in sorted(reasons)]
    if missing.get("bright"):
        out.append("Some darks are brighter than the exposures they belong to, so they were not used. Was the cap on?")
    unused = {kind for kind in KINDS if (own := [s for s in sets if s.kind == kind]) and all(s.failed for s in own)}  # already explained
    if (n := missing.get("dark")) and "dark" not in unused and any(s.kind != "flat" for s in sets):
        out.append(
            f"{n} of {lights} exposures have no darks that fit. Camera, exposure time, gain, offset and binning must be the same, "
            f"and the sensor temperature within {SAME_TEMPERATURE:.0f} °C."
        )
    if (n := missing.get("flat")) and "flat" not in unused:
        out.append(f"{n} of {lights} exposures have no flats that can be used. Camera, filter, binning and focal length must be the same.")
    return out


def _tidy(store: Store) -> None:
    """Remove prepared frames that no exposure of any dataset uses. They can be made again from the user's files."""
    used = store.calibration_names()
    for p in folder().iterdir():
        if p.is_dir() and p.name.startswith("working-"):  # left behind by a crash; only one job runs at a time
            shutil.rmtree(p, ignore_errors=True)
        if p.suffix in (".npy", ".json", ".partial") and p.stem not in used:
            try:
                p.unlink()
            except OSError:
                log.info("a prepared calibration frame is in use and stays for now")


# ---- using -------------------------------------------------------------------------------------------
def _open(name: str) -> np.ndarray:
    """Mapped, not loaded: several processes then share one copy."""
    try:
        return np.load(folder() / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise FitsReadError(
            "The prepared calibration frames are missing. On the Datasets page, choose “Add calibration frames” to make them again, "
            "or “Stop using calibration frames”."
        ) from exc


def value_step(raw: np.ndarray) -> int | None:
    """Spacing of the stored whole numbers. Calibrated values no longer show it, but the noise model needs it."""
    if raw.dtype.kind not in "iu":
        return None
    sample = np.ravel(raw)[:: max(1, raw.size // 20000)].astype(np.int64)
    return int(np.gcd.reduce(np.abs(sample))) or None


def apply(raw: np.ndarray, exposure: Exposure) -> np.ndarray:
    """The cleaned pixels as float32. ``raw`` is not changed."""
    recipe = exposure.calibration
    if not recipe:
        return raw
    dark = _open(recipe["dark"])
    flat = _open(recipe["flat"]) if recipe.get("flat") else None
    if raw.shape != dark.shape or (flat is not None and raw.shape != flat.shape):
        raise FitsReadError(f"{exposure.name} and its calibration frames have different sizes.")
    level = np.float32(recipe["level"])
    out = np.empty(raw.shape, np.float32)

    def clean(rows: slice) -> None:
        piece = raw[rows].astype(np.float32)
        piece -= dark[rows]
        if flat is not None:
            piece /= flat[rows]
        piece += level
        out[rows] = piece

    threads.each(clean, threads.pieces(raw.shape[0], _ROWS))
    return out
