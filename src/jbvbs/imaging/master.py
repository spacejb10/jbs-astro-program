"""Streamed, sigma-clipped mean of registered frames.

Two passes over the files, holding only running sums. Pass 1 gives each pixel's mean and variance over all
frames; pass 2 repeats the sums without the outliers.

Each sample is compared with the statistics of the OTHER frames (its own contribution is removed algebraically).
A plain clip cannot work on few frames: a single outlier among n samples is never more than (n-1)/sqrt(n) standard
deviations from a mean that includes it, so below 11 frames nothing could ever exceed 3 sigma.

Weakness with few frames: with 1 or 2 nothing can be rejected, and with about 3 to 6 two outliers on the same
pixel (two trails, or a hot pixel seen in several undithered frames) inflate the scatter and hide each other.
"""

from __future__ import annotations

import numpy as np

from .. import native

# 4 sigma, because the scatter of a few samples is itself uncertain; for Gaussian noise and many frames it
# removes 1 good sample in 16 000.
CLIP_SIGMA = 4.0
# Star cores change from frame to frame with seeing by far more than noise; this share of the signal is allowed.
SEEING_ALLOWANCE = 0.10
MIN_TO_CLIP = 3
BAND = 32  # rows handled at a time: the temporary arrays then stay in the processor's fast memory


class RunningStats:
    """Per-pixel count, mean and sum of squared deviations (Welford), in place on float32 planes."""

    def __init__(self, shape: tuple[int, int]):
        self.count = np.zeros(shape, np.uint16)
        self.mean = np.zeros(shape, np.float32)
        self.m2 = np.zeros(shape, np.float32)

    def add(self, rows: slice, x: np.ndarray, use: np.ndarray) -> None:
        count, mean, m2 = self.count[rows], self.mean[rows], self.m2[rows]  # views
        count += use
        delta = np.where(use, x - mean, np.float32(0))
        mean += delta / np.maximum(count, 1)
        m2 += delta * np.where(use, x - mean, np.float32(0))

    def std(self) -> np.ndarray:
        out = np.full(self.mean.shape, np.nan, np.float32)
        many = self.count >= 2
        out[many] = np.sqrt(np.maximum(self.m2[many], 0) / (self.count[many] - 1))
        return out

    def finished_mean(self) -> np.ndarray:
        self.mean[self.count == 0] = np.nan
        return self.mean


def bands(height: int) -> list[slice]:
    return [slice(top, min(top + BAND, height)) for top in range(0, height, BAND)]


def add_frame(total: RunningStats, rows: slice, x: np.ndarray, first: RunningStats | None = None, noise: float = 0.0) -> None:
    """Add these rows of a frame, without the outliers when ``first`` holds the sums of the first pass."""
    if native.lib is None or not native.plain(x, np.float32):
        total.add(rows, x, np.isfinite(x) if first is None else keep_mask(first, rows, x, noise))
        return
    p = native.ptr
    others = (None, None, None) if first is None else (p(first.count[rows]), p(first.mean[rows]), p(first.m2[rows]))
    native.lib.jb_add(
        x.size, p(x), p(total.count[rows]), p(total.mean[rows]), p(total.m2[rows]), *others, noise**2, CLIP_SIGMA,
        SEEING_ALLOWANCE, MIN_TO_CLIP,
    )  # fmt: skip


def keep_mask(first: RunningStats, rows: slice, x: np.ndarray, noise: float) -> np.ndarray:
    """True for samples consistent with the other frames at the same pixel. ``noise`` is this frame's sky rms."""
    ok = np.isfinite(x)
    n = first.count[rows].astype(np.float32)
    mean, m2 = first.mean[rows], first.m2[rows]
    testable = ok & (n >= MIN_TO_CLIP)
    with np.errstate(divide="ignore", invalid="ignore"):
        others = (n * mean - x) / (n - 1)
        variance = np.maximum(m2 - (x - mean) ** 2 * n / (n - 1), 0) / (n - 2)
        floor = noise**2 + (SEEING_ALLOWANCE * others) ** 2
        limit = CLIP_SIGMA * np.sqrt(np.maximum(variance, floor) * (1 + 1 / (n - 1)))
        outlier = np.abs(x - others) > limit
    return ok & ~(testable & outlier)
