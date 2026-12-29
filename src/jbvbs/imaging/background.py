"""Sky background and noise from a sigma-clipped mesh (SEP, the SExtractor algorithm)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import sep
from scipy.interpolate import BSpline, RectBivariateSpline

from ..core import threads

# Boxes must be much larger than a star (so stars are clipped out) yet small enough to follow gradients.
# 1/32 of the short side is about 65 px for a binned 26 MP colour sensor and 130 px for the mono version.
_BOXES_ACROSS = 32
_MIN_BOX, _MAX_BOX = 32, 256


def box_size(shape: tuple[int, int]) -> int:
    short = min(shape)
    return max(4, min(short, _MAX_BOX, max(_MIN_BOX, round(short / _BOXES_ACROSS))))


def fit(data: np.ndarray, mask: np.ndarray | None) -> sep.Background:
    """The full-resolution model. ``mask`` is True for pixels to ignore (saturated, NaN)."""
    data = np.ascontiguousarray(data, dtype=np.float32)
    box = box_size((data.shape[0], data.shape[1]))
    return sep.Background(data, mask=mask, bw=box, bh=box, fw=3, fh=3)


def _nodes(n: int, box: int) -> np.ndarray:
    """Pixel positions sampled along one axis: both edges included, about two per box."""
    return np.linspace(0, n - 1, max(2, min(n, int(np.ceil(2 * n / box)) + 1)))


def sample(full: np.ndarray) -> np.ndarray:
    """A small map holding ``full`` at evenly spaced nodes from the first to the last pixel of each axis.

    SEP keeps its own mesh private, so the smooth map is sampled at half-box spacing instead. The node positions
    depend only on the two shapes, which is all ``full_map`` needs to rebuild it.
    """
    box = box_size((full.shape[0], full.shape[1]))
    rows = np.rint(_nodes(full.shape[0], box)).astype(int)
    cols = np.rint(_nodes(full.shape[1], box)).astype(int)
    return np.asarray(full[np.ix_(rows, cols)], dtype=np.float32)


def full_map(mesh: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Expand a sampled map to full resolution (float32) with a smooth spline through its nodes."""
    rows = np.rint(np.linspace(0, shape[0] - 1, mesh.shape[0]))
    cols = np.rint(np.linspace(0, shape[1] - 1, mesh.shape[1]))
    spline = RectBivariateSpline(
        rows, cols, mesh.astype(np.float64), kx=min(3, mesh.shape[0] - 1), ky=min(3, mesh.shape[1] - 1), s=0
    )
    # The value on a regular grid is a product of three matrices, which is much quicker than asking the spline.
    ky, kx = spline.degrees
    ty, tx = spline.get_knots()
    across = spline.get_coeffs().reshape(len(ty) - ky - 1, len(tx) - kx - 1) @ _basis(shape[1], tuple(tx), kx).T
    down = _basis(shape[0], tuple(ty), ky)
    out = np.empty(shape, dtype=np.float32)

    def fill(rows: slice) -> None:
        out[rows] = down[rows] @ across

    threads.each(fill, threads.pieces(shape[0], 64))  # in bands: the product is float64
    return out


@lru_cache(maxsize=4)
def _basis(n: int, knots: tuple[float, ...], degree: int) -> np.ndarray:
    """[n, coefficients] what each spline coefficient adds at the pixels 0..n-1. The same for all frames of one size."""
    return BSpline.design_matrix(np.arange(n, dtype=np.float64), np.array(knots), degree).toarray()


def estimate(data: np.ndarray, mask: np.ndarray | None) -> tuple[float, float, np.ndarray, np.ndarray]:
    """(median, rms, mesh, rms_mesh) of the sky in the units of ``data``."""
    bkg = fit(data, mask)
    mesh = sample(bkg.back(dtype=np.float32))
    rms_mesh = sample(bkg.rms(dtype=np.float32))
    return float(bkg.globalback), float(bkg.globalrms), mesh, rms_mesh
