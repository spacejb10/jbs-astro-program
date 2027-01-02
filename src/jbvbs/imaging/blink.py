"""Reduced pictures for flicking through many exposures, kept on disk from one visit to the next. Display only.

What is kept is the block-averaged stored values, not the finished picture: another reference or another kind of stretch
then only needs a look-up table, and no file is read again. The exposures themselves are only read.
"""

from __future__ import annotations

import hashlib
import json
import os
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.errors import FitsReadError
from ..core.models import Exposure
from .cache import DiskCache
from .display import Levels, downsample, levels_of, shade

MAX_SIDE = 2100  # as sharp as a laptop window can show; a 26-megapixel exposure becomes 1.6 megapixels
VERSION = 2  # raise it when the reduction or its layout changes: older files are then ignored and evicted in time
SHARE = 0.4  # of the cache limit, so that these pictures never push out what the analyses measured
PER_NOISE = 64  # steps per unit of noise: finer than an 8-bit screen can show
KNEE = 40_000  # codes up to here are evenly fine; the cores of bright stars above are coarser
TOP = 65_534


@dataclass(slots=True)
class Reduced:
    """A block-averaged exposure as 16-bit codes. Code 0 is a pixel without a value."""

    codes: np.ndarray  # uint16, (h, w) or (h, w, 3)
    low: tuple[float, ...]  # per colour channel: ADU of code 1
    step: tuple[float, ...]  # ADU per code up to KNEE
    coarse: tuple[float, ...]  # ADU per code above it
    scale: int  # raw pixels per pixel of this picture
    raw_shape: tuple[int, int]
    levels: Levels  # what the automatic stretch makes of this exposure by itself

    @property
    def sky(self) -> float:
        """Typical stored value, the mean of the colours."""
        return float(np.mean(self.levels.sky))

    @property
    def offset(self) -> float:
        return (self.scale - 1) / 2

    def values(self, c: int) -> np.ndarray:
        """The ADU each of the 65536 codes stands for in channel ``c``."""
        n = np.arange(-1, TOP + 1, dtype=np.float64)
        out = self.low[c] + self.step[c] * np.minimum(n, KNEE) + self.coarse[c] * np.maximum(n - KNEE, 0)
        out[0] = np.nan
        return out.astype(np.float32)

    def picture(self, levels: Levels | None = None) -> np.ndarray:
        """uint8, with the levels of a reference exposure, or its own."""
        levels = levels or self.levels
        planes = self.codes[..., None] if self.codes.ndim == 2 else self.codes
        if planes.shape[-1] != len(levels.black):
            raise ValueError("the reference has other colour channels")
        out = np.empty(planes.shape, np.uint8)
        for c in range(planes.shape[-1]):
            out[..., c] = shade(self.values(c), levels, c)[planes[..., c]]
        return out[..., 0].copy() if self.codes.ndim == 2 else out


def _encode(plane: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """(codes, low, step, coarse) of one channel."""
    ok = np.isfinite(plane)
    codes = np.zeros(plane.shape, np.uint16)
    if not ok.any():
        return codes, 0.0, 1.0, 1.0
    values = plane[ok][:: max(1, plane.size // 200_000)]
    low, high = float(plane[ok].min()), float(plane[ok].max())
    noise = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    even = (high - low) / TOP or 1.0
    step = noise / PER_NOISE or even
    coarse = step
    if step <= even:  # everything fits only when the bright end is coarser
        coarse = max(step, (high - low - KNEE * step) / (TOP - KNEE))
    n = (plane.astype(np.float64) - low) / step
    n = np.where(n > KNEE, KNEE + (n - KNEE) * (step / coarse), n)
    codes[ok] = np.clip(np.rint(n[ok]), 0, TOP).astype(np.uint16) + np.uint16(1)
    return codes, low, step, coarse


def reduce(raw: np.ndarray, bayer: str | None, max_side: int = MAX_SIDE) -> Reduced:
    """Raw pixels ((h, w) or (3, h, w)) as a small picture that any stretch can be applied to."""
    linear, k = downsample(raw, bayer if raw.ndim == 2 else None, max_side)
    planes = linear[..., None] if linear.ndim == 2 else linear
    parts = [_encode(planes[..., c]) for c in range(planes.shape[-1])]
    codes = parts[0][0] if linear.ndim == 2 else np.stack([p[0] for p in parts], axis=-1)
    low, step, coarse = (tuple(p[i] for p in parts) for i in (1, 2, 3))
    return Reduced(codes, low, step, coarse, k, (raw.shape[-2], raw.shape[-1]), levels_of(linear))  # type: ignore[arg-type]


def pack(r: Reduced) -> dict[str, np.ndarray]:
    """Arrays for the disk cache. High and low bytes apart shrink much better, and the quickest level is enough."""
    split = r.codes.view(np.uint8).reshape(-1, 2).T.copy()
    numbers = [r.low, r.step, r.coarse, r.levels.black, r.levels.white, r.levels.sky]
    return {
        "shape": np.array(r.codes.shape, np.int64),
        "numbers": np.array(numbers, np.float64),
        "scale": np.array([r.scale, *r.raw_shape], np.int64),
        "codes": np.frombuffer(zlib.compress(split, 1), np.uint8),
    }


def unpack(z: dict[str, np.ndarray]) -> Reduced:
    shape = tuple(int(n) for n in z["shape"])
    split = np.frombuffer(zlib.decompress(z["codes"].tobytes()), np.uint8).reshape(2, -1)
    codes = np.empty((split.shape[1], 2), np.uint8)
    codes[:, 0], codes[:, 1] = split
    low, step, coarse, black, white, sky = (tuple(float(v) for v in line) for line in z["numbers"])
    scale, h, w = (int(n) for n in z["scale"])
    return Reduced(codes.view(np.uint16).reshape(shape), low, step, coarse, scale, (h, w), Levels(black, white, sky))


def picture_name(e: Exposure, size: int, mtime_ns: int, max_side: int = MAX_SIDE) -> str:
    """Which file it is, as it is now, and everything the reduction depends on. The stretch is not part of it."""
    which = [e.content_id or e.path, size, mtime_ns, e.hdu_index, e.bayer_pattern, e.channels, max_side, VERSION, PER_NOISE, KNEE]
    return hashlib.blake2b(json.dumps(which).encode(), digest_size=16).hexdigest() + ".npz"


class PictureLibrary:
    """Reduced pictures of exposures: from the disk cache, or made from the file. Use it from one thread at a time."""

    def __init__(self, cache_dir: Path, limit_gb: float):
        self._cache = DiskCache(cache_dir, limit_gb)
        self._own = DiskCache(cache_dir / "blink", limit_gb * SHARE)

    def _target(self, e: Exposure) -> Path:
        try:
            now = os.stat(e.path)
        except FileNotFoundError as exc:
            raise FitsReadError(f"{e.name} is no longer at its place. If it was moved, import it again from its new folder.") from exc
        except OSError as exc:
            raise FitsReadError(f"{e.name} cannot be opened: {exc.strerror or exc}.") from exc
        return self._cache.path("blink", picture_name(e, now.st_size, now.st_mtime_ns))

    def has(self, e: Exposure) -> bool:
        """Whether it is prepared. Raises FitsReadError when the exposure itself is gone."""
        return self._target(e).is_file()

    def get(self, e: Exposure, wanted: Callable[[], bool] = lambda: True) -> Reduced | None:
        """The reduced picture; None when it was no longer ``wanted``. Raises FitsReadError when the file cannot be read."""
        from ..ingest.reader import read_raw

        target = self._target(e)
        arrays = self._cache.load_arrays(target)
        if arrays is not None:
            try:
                return unpack(arrays)
            except (ValueError, KeyError, zlib.error):
                target.unlink(missing_ok=True)  # damaged: made again below
        if not wanted():
            return None
        raw = read_raw(e)
        if not wanted():
            return None
        reduced = reduce(raw, e.bayer_pattern)
        del raw
        if self._cache.save_arrays(target, pack(reduced), compress=False) and target.is_file():
            self._own.added(target.stat().st_size, target)
        return reduced


__all__ = ["MAX_SIDE", "PictureLibrary", "Reduced", "pack", "picture_name", "reduce", "unpack"]
