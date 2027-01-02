"""One place that turns exposures into measurements, within the memory and heat limits of a laptop.

Images are read one at a time and dropped; the small results are cached on disk under the exposure's content id and calibration,
so a second analysis of the same files does not read them again.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import multiprocessing as mp
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import cKDTree

from ..core import hardware, threads
from ..core.errors import Cancelled, FitsReadError, InsufficientData, JbvbsError
from ..core.models import Exposure
from ..core.parent import on_parent_exit
from ..core.settings import Settings
from ..ingest.platesolve import plate_solution
from ..ingest.reader import default_plane, plane_scale, read_plane, read_planes
from . import background, sources
from .cache import DiskCache
from .grouping import group_exposures
from .master import RunningStats, add_frame, bands
from .registration import RegistrationError, apply_transform, invert, match_stars
from .types import SOURCE_DTYPE, Frame, FrameGroup, FrameProducts, Master, PhotometrySet
from .warp import warp_to_reference

if TYPE_CHECKING:
    from astropy.wcs import WCS

    from ..core.store import Store
    from .detector import PixelLibrary

log = logging.getLogger("jbvbs.imaging")

Progress = Callable[[float, str], None]

# Raise these when the corresponding algorithm changes: old cache files are then ignored and evicted in time.
PRODUCTS_VERSION = 3
REGISTRATION_VERSION = 1
MASTER_VERSION = 2

_MIN_PARALLEL = 4  # starting worker processes costs a few seconds, so short jobs run inline
_MEMORY_WAIT_S = 30.0
_MAX_MASTER_SOURCES = 20_000


def _tag(*parts: Any) -> str:
    return hashlib.blake2b(json.dumps(parts, default=str).encode(), digest_size=6).hexdigest()


_PRODUCTS_TAG = _tag(PRODUCTS_VERSION, sources.THRESHOLD_SIGMA, sources.MIN_AREA, sources.MAX_SOURCES)


# ---- worker processes ------------------------------------------------------------------------------
def _init_worker(low_priority: bool) -> None:
    on_parent_exit(lambda: os._exit(1))  # an idle worker would otherwise wait for ever
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    threads.limit(1)  # the processes already share the cores
    if low_priority:
        import psutil

        try:
            psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
        except psutil.Error:
            pass


def _measure_file(exposure: Exposure) -> tuple[FrameProducts | None, list[str], str | None]:
    """Runs in a worker. Errors come back as text, because one bad frame must not stop the pool."""
    try:
        products, notes = sources.measure_frame(read_plane(exposure))
        return products, notes, None
    except JbvbsError as exc:
        return None, [], str(exc)
    except MemoryError:
        return None, [], "there was not enough memory for this frame"
    except Exception as exc:
        return None, [], f"unexpected problem: {type(exc).__name__}: {exc}"


# ---- (de)serialising FrameProducts -------------------------------------------------------------------
_SCALARS = ("bkg_median", "bkg_rms", "fwhm_px", "ellipticity", "theta", "saturation_adu")


def _pack(p: FrameProducts, notes: Sequence[str]) -> dict[str, Any]:
    return {
        "scalars": np.array([getattr(p, n) for n in _SCALARS], np.float64),
        "ints": np.array([p.scale, p.shape[0], p.shape[1], p.n_saturated_px, p.adu_step], np.int64),
        "plane": np.array(p.plane),
        "bkg_mesh": p.bkg_mesh,
        "rms_mesh": p.rms_mesh,
        "sources": p.sources,
        "notes": np.array(json.dumps(list(notes))),
    }


def _unpack(z: dict[str, np.ndarray], exposure_id: int) -> tuple[FrameProducts, list[str]]:
    if z["sources"].dtype != SOURCE_DTYPE:
        raise ValueError("source table has another layout")
    scale, h, w, n_sat, step = (int(v) for v in z["ints"])
    values = dict(zip(_SCALARS, (float(v) for v in z["scalars"]), strict=True))
    products = FrameProducts(
        exposure_id=exposure_id,
        plane=str(z["plane"]),
        scale=scale,
        shape=(h, w),
        bkg_mesh=z["bkg_mesh"],
        rms_mesh=z["rms_mesh"],
        sources=z["sources"],
        n_saturated_px=n_sat,
        adu_step=step,
        **values,
    )
    return products, [str(n) for n in json.loads(str(z["notes"]))]


# transform to the reference or None, its error in pixels, matched stars, why it failed
Registration = tuple[np.ndarray | None, float, int, str | None]


def _registration_name(reference: Exposure, plane: str) -> str:
    return f"{reference.pixels_id}-{_tag(REGISTRATION_VERSION, _PRODUCTS_TAG, plane)}.npz"


def _read_registrations(path: Path) -> dict[str, Registration]:
    """What was saved about each frame, by content id."""
    with np.load(path, allow_pickle=False) as z:
        ids, transforms, rms, matches, errors = (z[k] for k in ("ids", "transforms", "rms", "matches", "errors"))
    return {
        str(c): (t if np.isfinite(t).all() else None, float(r), int(n), str(e) or None)
        for c, t, r, n, e in zip(ids, transforms, rms, matches, errors, strict=True)
    }


def raw_transform(T: np.ndarray, scale: int) -> np.ndarray:
    """The same alignment for raw pixels. ``T`` is for a plane in which one pixel stands for scale x scale raw ones."""
    half = (scale - 1) / 2  # raw = plane * scale + half, on both axes
    out = np.array(T, np.float64)
    out[:2, 2] = scale * out[:2, 2] + half - out[:2, :2].sum(axis=1) * half
    return out


def saved_alignment(cache_dir: Path, limit_gb: float, exposures: Sequence[Exposure], wanted: set[int]) -> dict[int, np.ndarray]:
    """{exposure id: raw pixel -> raw pixel of a common reference}, from an earlier analysis. Nothing is aligned here.

    Any exposure can have been the reference, so all of ``exposures`` are tried. Of several saved alignments the one that
    covers most of the ``wanted`` ids is used, because positions of two references cannot be mixed. Empty when none covers two.
    """
    cache = DiskCache(cache_dir, limit_gb)
    best: dict[int, np.ndarray] = {}
    for ref in exposures:
        if not ref.pixels_id:
            continue
        known = cache.load(cache.path("registration", _registration_name(ref, default_plane(ref))), _read_registrations)
        if not known:
            continue
        found: dict[int, np.ndarray] = {}
        for e in exposures:
            T = np.eye(3) if e.id == ref.id else known.get(e.pixels_id, (None,))[0]
            if e.id is not None and e.id in wanted and T is not None:
                found[e.id] = raw_transform(T, plane_scale(e))
        if len(found) > max(1, len(best)):
            best = found
    return best


def _id(e: Exposure) -> int:
    if e.id is None:
        raise JbvbsError(f"{e.name} is not in the database, so results could not be traced back to it.")
    return e.id


def choose_reference(items: Sequence[FrameProducts]) -> FrameProducts:
    """The frame others are aligned to: many stars, sharp, round, dark sky.

    Frames are ranked on each property and the ranks added, so units and outliers do not matter. Star count and
    sharpness count double because they decide how well other frames can be matched. Ties go to the earlier frame.
    """
    if not items:
        raise InsufficientData("No frame could be measured.")

    def rank(values: list[float], high_is_good: bool) -> np.ndarray:
        v = np.array(values, np.float64)
        v = np.where(np.isfinite(v), v if high_is_good else -v, -np.inf)
        return np.searchsorted(np.sort(v), v, side="left") / max(1, len(v) - 1)

    score = (
        2 * rank([len(sources.registration_list(p.sources)) for p in items], True)
        + 2 * rank([p.fwhm_px for p in items], False)
        + rank([p.ellipticity for p in items], False)
        + rank([p.bkg_median for p in items], False)
    )
    return items[int(np.argmax(score))]


class ProductStore:
    """See docs/CONTRACTS.md. Not thread-safe: use one per job."""

    def __init__(
        self,
        settings: Settings,
        cache_dir: Path,
        store: Store | None,
        cancelled: Callable[[], bool] = lambda: False,
    ):
        self.settings = settings
        self.store = store
        self.failures: dict[int, str] = {}  # exposure id -> why it could not be measured
        self.notes: dict[int, list[str]] = {}  # exposure id -> remarks such as a raised threshold
        self.incomplete: set[str] = set()  # group keys whose photometry lacks something a later run may supply
        self._cancelled = cancelled
        self._cache_dir = Path(cache_dir)
        self._cache = DiskCache(self._cache_dir, settings.cache_limit_gb)
        self._frame: tuple[tuple[str, str], Frame] | None = None
        self._registered: tuple[tuple, int, dict[int, FrameProducts]] | None = None
        self._workers: int | None = None
        self._waited_in_vain = False

    def check_cancelled(self) -> None:
        self._tick(None, 0.0, "")

    def pixel_library(self) -> PixelLibrary:
        """Raw-pixel results in the same cache folder."""
        from .detector import PixelLibrary  # detector imports this module

        return PixelLibrary(self._cache_dir, self.settings.cache_limit_gb)

    # ---- helpers -----------------------------------------------------------------------------
    def _tick(self, progress: Progress | None, fraction: float, message: str) -> None:
        if self._cancelled():
            raise Cancelled("Cancelled by the user.")
        if progress is not None:
            progress(min(1.0, fraction), message)

    def _wait_for_memory(self) -> None:
        """Hold back a new frame while the computer is short of memory, but not for ever."""
        floor = self.settings.min_free_ram_gb
        if hardware.available_ram_gb() >= floor:
            self._waited_in_vain = False
            return
        self._frame = None
        gc.collect()
        if self._waited_in_vain:  # memory is held by other programs: waiting again for every frame helps nobody
            return
        deadline = time.monotonic() + _MEMORY_WAIT_S
        while hardware.available_ram_gb() < floor:
            if time.monotonic() > deadline:
                log.warning("free memory stayed below %.1f GB; continuing with one frame at a time", floor)
                self._waited_in_vain = True
                return
            self._tick(None, 0, "")
            time.sleep(0.5)

    # ---- single frames -------------------------------------------------------------------------
    def frame(self, exposure: Exposure, plane: str | None = None) -> Frame:
        """The analysis plane of one exposure. The last one is kept, so do not modify it in place."""
        key = (exposure.pixels_id or exposure.path, plane or default_plane(exposure))
        if self._frame is not None and self._frame[0] == key:
            return replace(self._frame[1], exposure=exposure)
        self._frame = None  # release the old image before reading the next
        self._wait_for_memory()
        frame = read_plane(exposure, plane)
        self._frame = (key, frame)
        return frame

    def planes(self, exposure: Exposure, planes: Sequence[str]) -> dict[str, Frame]:
        """Other colours of one exposure of a colour camera. Nothing is kept."""
        self._frame = None
        self._wait_for_memory()
        self.check_cancelled()
        return read_planes(exposure, planes)

    def _products_path(self, e: Exposure) -> Path:
        # The Bayer pattern and HDU come from header parsing, which may improve while the file stays the same.
        extra = _tag(e.bayer_pattern, e.hdu_index, e.channels, e.egain)
        return self._cache.path("products", f"{e.pixels_id}-{_PRODUCTS_TAG}-{extra}.npz")

    def _cached(self, e: Exposure) -> FrameProducts | None:
        if not e.pixels_id:
            return None

        def read(path: Path) -> tuple[FrameProducts, list[str]]:
            with np.load(path, allow_pickle=False) as z:
                return _unpack({k: z[k] for k in z.files}, _id(e))

        hit = self._cache.load(self._products_path(e), read)
        if hit is None:
            return None
        self._remember(e, hit[1])
        return hit[0]

    def _remember(self, e: Exposure, notes: list[str]) -> None:
        self.failures.pop(_id(e), None)
        if notes:
            self.notes[_id(e)] = notes

    def _keep(self, e: Exposure, products: FrameProducts, notes: list[str]) -> FrameProducts:
        products.exposure_id = _id(e)
        if e.pixels_id:
            self._cache.save_arrays(self._products_path(e), _pack(products, notes))
        self._remember(e, notes)
        return products

    def products(self, exposure: Exposure) -> FrameProducts:
        """Background, sources and quality of one exposure. Raises FitsReadError if it cannot be measured."""
        hit = self._cached(exposure)
        if hit is not None:
            return hit
        try:
            products, notes = sources.measure_frame(self.frame(exposure))
        except Cancelled:
            raise
        except JbvbsError as exc:
            self.failures[_id(exposure)] = str(exc)
            raise
        return self._keep(exposure, products, notes)

    # ---- many frames ---------------------------------------------------------------------------
    def ensure(
        self, exposures: Sequence[Exposure], progress: Progress | None = None
    ) -> dict[int, FrameProducts]:
        """Products of every readable exposure, keyed by exposure id. The rest are explained in ``failures``."""
        found: dict[int, FrameProducts] = {}
        todo: list[Exposure] = []
        for i, e in enumerate(exposures):
            if i % 20 == 0:
                self._tick(progress, 0.0, "Checking measurements made earlier")
            hit = self._cached(e)
            if hit is None:
                todo.append(e)
            else:
                found[_id(e)] = hit
        workers = self._parallelism(todo)
        if workers > 1:
            todo = self._measure_parallel(todo, workers, found, len(exposures), progress)
        for e in todo:
            self._tick(progress, len(found) / len(exposures), f"Measuring {e.name}")
            try:
                found[_id(e)] = self.products(e)
            except JbvbsError as exc:
                if isinstance(exc, Cancelled):
                    raise
                self.failures[_id(e)] = str(exc)
            except MemoryError:
                self._frame = None
                gc.collect()
                self.failures[_id(e)] = "there was not enough memory for this frame"
            except Exception as exc:  # one odd frame must not end the analysis
                log.exception("measuring %s failed", e.path)
                self.failures[_id(e)] = f"unexpected problem: {type(exc).__name__}: {exc}"
        self._tick(progress, 1.0, "Frames measured")
        return {_id(e): found[_id(e)] for e in exposures if _id(e) in found}

    def _parallelism(self, todo: Sequence[Exposure]) -> int:
        if len(todo) < _MIN_PARALLEL or mp.current_process().daemon:  # daemons may not have children
            return 1
        if self._workers is None:
            self._workers = self.settings.effective_workers()
        if self._workers <= 1:
            return 1
        # Per process: ~150 MB of libraries, the raw image, and about five float32 planes at the peak.
        e = max(todo, key=lambda x: x.width * x.height)
        plane_px = e.width * e.height / plane_scale(e) ** 2
        extra = e.width * e.height * 8 if any(x.calibration for x in todo) else 0  # the cleaned copy, and the frames used
        each_gb = (150e6 + e.width * e.height * e.channels * abs(e.bitpix) / 8 + plane_px * 21 + extra) / 1024**3
        room = int((hardware.available_ram_gb() - self.settings.min_free_ram_gb) / each_gb)
        return max(1, min(self._workers, room, len(todo)))

    def _measure_parallel(
        self,
        todo: list[Exposure],
        workers: int,
        found: dict[int, FrameProducts],
        total: int,
        progress: Progress | None,
    ) -> list[Exposure]:
        """Measure in separate processes. Returns the exposures still to do if the pool breaks down."""
        waiting = list(reversed(todo))
        running: dict[Future, Exposure] = {}
        self._frame = None
        try:
            pool = ProcessPoolExecutor(
                workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(self.settings.low_priority,),
            )
        except (OSError, ValueError) as exc:
            log.warning("worker processes could not be started (%s); measuring one frame at a time", exc)
            return todo
        allowed = workers
        try:
            while waiting or running:
                if hardware.available_ram_gb() < self.settings.min_free_ram_gb:
                    allowed = max(1, min(allowed, len(running)) - 1)  # stays lower: memory rarely comes back
                while waiting and len(running) < allowed:
                    running[pool.submit(_measure_file, waiting[-1])] = waiting[-1]
                    waiting.pop()  # only once submitted, so a broken pool loses nothing
                done, _ = wait(running, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in done:
                    e = running.pop(future)
                    try:
                        products, notes, error = future.result()
                    except BrokenProcessPool:
                        running[future] = e  # counted among the unfinished ones below
                        raise
                    except Exception as exc:  # for example a result that could not be sent back
                        products, notes, error = None, [], f"unexpected problem: {type(exc).__name__}: {exc}"
                    if products is None:
                        self.failures[_id(e)] = error or "unknown problem"
                    else:
                        found[_id(e)] = self._keep(e, products, notes)
                finished = total - len(waiting) - len(running)
                self._tick(progress, finished / total, f"Measured {finished} of {total} frames")
            return []
        except BrokenProcessPool:
            log.warning(
                "a worker process was lost, probably to low memory; continuing with one frame at a time"
            )
            return [*running.values(), *reversed(waiting)]
        finally:
            # Frames in progress take a few seconds; waiting avoids orphaned processes.
            pool.shutdown(wait=True, cancel_futures=True)

    def groups(self, exposures: Sequence[Exposure]) -> list[FrameGroup]:
        """Sets of directly comparable exposures, largest first."""
        return group_exposures(exposures)

    # ---- registration --------------------------------------------------------------------------
    def register(self, group: FrameGroup, progress: Progress | None = None) -> dict[int, FrameProducts]:
        """Align every frame to the best one. A frame that fails has ``transform`` None and a ``reg_error``."""
        memo = (group.key, tuple(_id(e) for e in group.exposures))
        if self._registered is not None and self._registered[0] == memo:
            group.reference_id = self._registered[1]
            return dict(self._registered[2])
        measured = self.ensure(
            group.exposures, None if progress is None else lambda f, m: progress(0.9 * f, m)
        )
        if not measured:
            why = next(
                (self.failures[_id(e)] for e in group.exposures if _id(e) in self.failures), "no frames"
            )
            raise InsufficientData(f"None of the frames in “{group.label}” could be measured ({why}).")
        by_id = {_id(e): e for e in group.exposures}
        reference = choose_reference(list(measured.values()))
        ref_id = reference.exposure_id
        ref_xy = self._positions(reference)
        cache_file = self._cache.path("registration", _registration_name(by_id[ref_id], reference.plane))
        known = self._load_registrations(cache_file)
        fresh = False
        out: dict[int, FrameProducts] = {}
        for i, (eid, p) in enumerate(measured.items()):
            self._tick(progress, 0.9 + 0.1 * i / len(measured), f"Aligning {by_id[eid].name}")
            if eid == ref_id:
                out[eid] = replace(
                    p, transform=np.eye(3), reg_rms_px=0.0, reg_matches=len(ref_xy), reg_error=None
                )
                continue
            content = by_id[eid].pixels_id
            result = known.get(content)
            if result is None:
                result = self._align(p, ref_xy, reference.shape)
                known[content] = result
                fresh = True
            transform, rms, matches, error = result
            out[eid] = replace(p, transform=transform, reg_rms_px=rms, reg_matches=matches, reg_error=error)
        if fresh:
            self._save_registrations(cache_file, known)
        group.reference_id = ref_id
        self._registered = (memo, ref_id, out)
        self._tick(progress, 1.0, "Frames aligned")
        return dict(out)

    @staticmethod
    def _positions(p: FrameProducts) -> np.ndarray:
        s = p.sources[sources.registration_list(p.sources)]
        return np.column_stack([s["x"], s["y"]])

    def _align(
        self, p: FrameProducts, ref_xy: np.ndarray, ref_shape: tuple[int, int]
    ) -> tuple[np.ndarray | None, float, int, str | None]:
        try:
            m = match_stars(self._positions(p), ref_xy, (ref_shape[1], ref_shape[0]))
        except RegistrationError as exc:
            return None, float("nan"), 0, f"Could not be aligned: {exc}."
        return m.transform, m.rms_px, len(m.source_index), None

    def _load_registrations(self, path: Path) -> dict[str, Registration]:
        return self._cache.load(path, _read_registrations) or {}

    def _save_registrations(self, path: Path, known: dict) -> None:
        rows = list(known.values())
        arrays = {
            "ids": np.array(list(known)),
            "transforms": np.array(
                [np.full((3, 3), np.nan) if r[0] is None else r[0] for r in rows], np.float64
            ),
            "rms": np.array([r[1] for r in rows], np.float64),
            "matches": np.array([r[2] for r in rows], np.int64),
            "errors": np.array([r[3] or "" for r in rows]),
        }
        self._cache.save_arrays(path, arrays)

    # ---- master image ----------------------------------------------------------------------------
    def master(self, group: FrameGroup, progress: Progress | None = None) -> Master:
        """Clipped mean of the aligned frames, scaled to the reference's transparency. See ``imaging/master.py``."""

        def part(low: float, high: float) -> Progress:
            return lambda f, m: self._tick(progress, low + (high - low) * f, m)

        frames = self.register(group, part(0.0, 0.4))
        ref_id = group.reference_id
        assert ref_id is not None
        reference = frames[ref_id]
        by_id = {_id(e): e for e in group.exposures}
        chosen = self._select_for_master(frames, by_id, ref_id)
        members = [by_id[i].pixels_id for i, _ in chosen]
        path = self._cache.path(
            "masters",
            f"{group.key}-{_tag(MASTER_VERSION, _PRODUCTS_TAG, by_id[ref_id].pixels_id, sorted(members))}.npz",
        )

        def read(p: Path) -> Master:
            with np.load(p, allow_pickle=False) as z:
                if z["sources"].dtype != SOURCE_DTYPE or z["mean"].shape != reference.shape:
                    raise ValueError("master has another layout")
                return Master(
                    group.key,
                    z["mean"],
                    z["std"],
                    z["count"],
                    int(z["n_frames"]),
                    z["sources"],
                    ref_id,
                    reference.scale,
                )

        hit = self._cache.load(path, read)
        if hit is not None:
            self._tick(progress, 1.0, "Master image ready")
            return hit

        self._check_room_for_master(by_id[ref_id], reference)
        lost: set[int] = set()  # measured earlier, but the file cannot be read now (deleted, or drive unplugged)

        def aligned(eid: int, factor: float) -> np.ndarray | None:
            if eid in lost:
                return None
            try:
                return self._aligned(by_id[eid], frames[eid], factor, reference.shape)
            except FitsReadError as exc:
                self.failures[eid] = str(exc)
                lost.add(eid)
                return None

        first = RunningStats(reference.shape)
        for k, (eid, factor) in enumerate(chosen):
            self._tick(progress, 0.4 + 0.3 * k / len(chosen), f"Averaging frames ({k + 1} of {len(chosen)})")
            image = aligned(eid, factor)
            if image is None:
                continue
            _add_all(first, image)
            del image
        second = RunningStats(reference.shape)
        for k, (eid, factor) in enumerate(chosen):
            self._tick(
                progress, 0.7 + 0.28 * k / len(chosen), f"Rejecting outliers ({k + 1} of {len(chosen)})"
            )
            image = aligned(eid, factor)
            if image is None:
                continue
            _add_all(second, image, first, factor * frames[eid].bkg_rms)
            del image
        del first
        n_used = len(chosen) - len(lost)
        if n_used == 0:
            raise InsufficientData(f"None of the frames in “{group.label}” can be read any more.")
        std, mean = second.std(), second.finished_mean()
        self._tick(progress, 0.98, "Finding stars in the master image")
        found = self._master_sources(mean, reference, by_id[ref_id], n_used)
        result = Master(group.key, mean, std, second.count, n_used, found, ref_id, reference.scale)
        arrays = {
            "mean": mean,
            "std": std,
            "count": result.count,
            "sources": found,
            "n_frames": np.array(n_used),
        }
        if not lost:  # an incomplete average must not be found again under the name of the complete one
            self._cache.save_arrays(path, arrays, compress=False)  # noise does not compress; saving stays quick
        self._tick(progress, 1.0, "Master image ready")
        return result

    def _select_for_master(
        self, frames: dict[int, FrameProducts], by_id: dict[int, Exposure], ref_id: int
    ) -> list[tuple[int, float]]:
        """(exposure id, factor bringing its star fluxes to the reference's level) for frames worth averaging."""
        reference = frames[ref_id]
        aligned = [
            (i, 1.0 if i == ref_id else _flux_factor(p, reference, by_id[i], by_id[ref_id]))
            for i, p in frames.items()
            if p.transform is not None
        ]
        # After scaling, a frame taken through cloud is mostly amplified noise and would only do harm.
        noise = {i: f * frames[i].bkg_rms for i, f in aligned}
        typical = float(np.median(list(noise.values())))
        return [(i, f) for i, f in aligned if i == ref_id or noise[i] <= 3 * typical]

    def aligned(self, e: Exposure, p: FrameProducts, factor: float, shape: tuple[int, int]) -> np.ndarray:
        """An exposure without its sky, multiplied by ``factor``, on the pixels of the group's reference. NaN beyond its edge."""
        return self._aligned(e, p, factor, shape)

    def _aligned(self, e: Exposure, p: FrameProducts, factor: float, shape: tuple[int, int]) -> np.ndarray:
        self._frame = None  # this needs the room, and must not alter the shared copy
        self._wait_for_memory()
        data = read_plane(e, p.plane).data
        sky = background.full_map(p.bkg_mesh, p.shape)

        def level(rows: slice) -> None:
            data[rows] -= sky[rows]
            if factor != 1.0:
                data[rows] *= np.float32(factor)

        threads.each(level, bands(p.shape[0]))
        assert p.transform is not None
        return warp_to_reference(data, p.transform, shape)

    def _check_room_for_master(self, e: Exposure, reference: FrameProducts) -> None:
        # Two sets of (mean, m2, count), one image, its background and the resampled copy, plus the raw file.
        need = (reference.shape[0] * reference.shape[1] * 36 + e.width * e.height * 4) / 1024**3
        free = hardware.available_ram_gb()
        if free < need:
            raise JbvbsError(
                f"Averaging these frames needs about {need:.1f} GB of free memory and only {free:.1f} GB is free. "
                "Close other programs and try again."
            )

    def _master_sources(self, mean: np.ndarray, reference: FrameProducts, e: Exposure, n: int) -> np.ndarray:
        invalid = ~np.isfinite(mean)
        some = bool(invalid.any())
        work = np.where(invalid, np.float32(0), mean)
        sky = background.fit(work, invalid if some else None)
        if not np.isfinite(sky.globalrms) or sky.globalrms <= 0:
            return np.empty(0, SOURCE_DTYPE)
        sky.subfrom(work)
        rms = np.maximum(sky.rms(dtype=np.float32), np.float32(0.1 * sky.globalrms))
        gain = sources.plane_gain(e, reference.plane)
        notes: list[str] = []
        found = sources.detect(
            work,
            rms,
            invalid if some else None,
            None,
            None if gain is None else gain / reference.adu_step * n,
            notes,
            _MAX_MASTER_SOURCES,
        )
        for note in notes:
            log.info("master image: %s", note)
        # Averaging hides clipping, so saturation is carried over from the reference frame.
        clipped = reference.sources[reference.sources["saturated"]]
        if len(clipped) and len(found):
            tree = cKDTree(np.column_stack([clipped["x"], clipped["y"]]))
            distance, _ = tree.query(np.column_stack([found["x"], found["y"]]))
            found["saturated"] = distance <= 3.0
        return found

    # ---- photometry ------------------------------------------------------------------------------
    def photometry(self, group: FrameGroup, progress: Progress | None = None) -> PhotometrySet:
        """Light curves of every measurable star in the group, from ``photometry.measure`` or the cache."""
        from ..photometry import measure

        s = self.settings
        report = progress or (lambda f, m: None)
        frames = self.register(group, lambda f, m: report(0.25 * f, m))
        # Exposure ids are stored in the result, and the site enters the air mass and time corrections. The frames
        # that could be measured, and the reference chosen from them, belong to the key too: a frame that failed
        # once (low memory, file in use) must not stay missing from the light curves for good.
        params = _tag(
            getattr(measure, "VERSION", 1), _PRODUCTS_TAG, REGISTRATION_VERSION, MASTER_VERSION,
            group.reference_id, sorted(frames),
            [(_id(e), e.pixels_id, e.jd_utc_mid) for e in group.exposures],
            s.site_lat_deg, s.site_lon_deg, s.site_elev_m, s.telescope_aperture_mm, *self._borrowed_sky(group, frames),
        )  # fmt: skip
        path = self._cache.path("photometry", f"{group.key}-{params}.npz")
        phot = self._cache.load(path, PhotometrySet.load)
        if phot is None:
            phot = measure.build_photometry(group, self, s, report)
            unread = any(i in self.failures for i in frames)  # measured earlier, unreadable now: do not keep the gap
            if unread or group.key in self.incomplete or not self._cache.write(path, phot.save):
                return phot
        group.reference_id = phot.reference_id
        dataset_id = group.exposures[0].dataset_id
        if self.store is not None and dataset_id is not None:
            self.store.register_photometry(dataset_id, group.key, params, path)
        self._tick(progress, 1.0, "Photometry ready")
        return phot

    # ---- sky coordinates ---------------------------------------------------------------------------
    @staticmethod
    def _borrowed_sky(group: FrameGroup, frames: dict[int, FrameProducts]) -> list[Any]:
        """Star positions are stored with the photometry, so a solution made or changed later must be noticed.

        Empty in the usual case, where the reference exposure's own header holds the solution.
        """
        found = sky_reference(group, frames)
        if found is None or (found[0].id == group.reference_id and found[2] == "header"):
            return []
        return [_id(found[0]), found[2], found[0].solution if found[2] != "header" else None]

    def sky(self, exposure: Exposure) -> WCS | None:
        """Celestial WCS of the raw frame (0-based raw pixels), or None if there is no valid solution."""
        return celestial_wcs(exposure)

    def close(self) -> None:
        self._frame = None
        self._registered = None
        gc.collect()


def _add_all(total: RunningStats, image: np.ndarray, others: RunningStats | None = None, noise: float = 0.0) -> None:
    """Add a frame to the running sums, without the outliers when ``others`` holds the sums of the first pass."""
    threads.each(lambda rows: add_frame(total, rows, image[rows], others, noise), bands(image.shape[0]))


def _flux_factor(p: FrameProducts, reference: FrameProducts, e: Exposure, ref_e: Exposure) -> float:
    """reference flux / this frame's flux, the median over stars seen in both."""
    ratio = (ref_e.exposure_s / e.exposure_s) if ref_e.exposure_s and e.exposure_s else 1.0
    a, b = p.sources, reference.sources
    a = a[sources.star_like(a, 20.0) & ~a["saturated"]]
    b = b[sources.star_like(b, 20.0) & ~b["saturated"]]
    if len(a) == 0 or len(b) == 0 or p.transform is None:
        return ratio
    x, y = apply_transform(p.transform, a["x"], a["y"])
    distance, partner = cKDTree(np.column_stack([b["x"], b["y"]])).query(np.column_stack([x, y]))
    near = distance <= 2.0
    if near.sum() < 5:
        return ratio
    factor = float(np.median(b["flux"][partner[near]] / a["flux"][near]))
    return factor if np.isfinite(factor) and factor > 0 else ratio


def celestial_wcs(e: Exposure) -> WCS | None:
    """The header's own solution when it is valid, else the one this application made. None if there is neither.

    `ingest.platesolve.plate_solution` also tells which of the two it is.
    """
    found = plate_solution(e)
    return None if found is None else found[0]


def sky_reference(
    group: FrameGroup, frames: dict[int, FrameProducts]
) -> tuple[Exposure, WCS, str, np.ndarray] | None:
    """The exposure whose sky coordinates serve the whole group, its WCS, where that came from, and the matrix from
    reference to its own analysis pixels.

    The reference exposure itself is best. Any other aligned exposure does nearly as well: a similarity transform fitted
    to many stars adds a fraction of a pixel. Header solutions go before those made here, and well aligned ones first.
    """
    reference = next((e for e in group.exposures if e.id == group.reference_id), None)
    if reference is not None and (found := plate_solution(reference)) is not None:
        return reference, *found, np.eye(3)
    best: tuple[tuple[bool, float], Exposure, WCS, str, np.ndarray] | None = None
    for e in group.exposures:
        p = frames.get(e.id) if e.id is not None else None
        if p is None or p.transform is None or e is reference or (found := plate_solution(e)) is None:
            continue
        rank = (found[1] != "header", p.reg_rms_px if np.isfinite(p.reg_rms_px) else np.inf)
        if best is None or rank < best[0]:
            best = rank, e, *found, invert(p.transform)
    return None if best is None else best[1:]
