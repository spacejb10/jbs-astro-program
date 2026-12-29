"""Resample an image on to the reference frame. For detection only: photometry uses the original pixels."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import affine_transform

from .. import native
from ..core import threads
from .registration import invert


def warp_to_reference(
    data: np.ndarray, T: np.ndarray, shape: tuple[int, int], fill: float = np.nan
) -> np.ndarray:
    """``data`` on the reference grid. ``T`` maps this frame's (x, y) to the reference's.

    Bilinear, because higher orders ring around hot pixels, cosmic rays and clipped star cores and would create
    false positive/negative pairs. The cost is slight blurring and correlated noise that varies with the
    sub-pixel shift, so noise must be measured on the result rather than assumed. NaN pixels spread to every
    output pixel that touches them.
    """
    back = invert(T)
    # scipy wants output (row, col) -> input (row, col), so the x/y order of the matrix is swapped.
    matrix = np.array([[back[1, 1], back[1, 0]], [back[0, 1], back[0, 0]]], np.float64)
    offset = np.array([back[1, 2], back[0, 2]], np.float64)
    out = np.empty(shape, np.float32)

    lib = native.lib if native.plain(data, np.float32) else None

    def fill_rows(rows: slice) -> None:
        if lib is not None:
            lib.jb_warp(
                native.ptr(data), *data.shape, native.ptr(matrix), native.ptr(offset), rows.start, rows.stop, shape[1],
                fill, native.ptr(out[rows]),
            )  # fmt: skip
            return
        affine_transform(
            data,
            matrix,
            offset=offset + matrix[:, 0] * rows.start,
            output_shape=(rows.stop - rows.start, shape[1]),
            output=out[rows],
            order=1,
            mode="constant",
            cval=fill,
        )

    threads.each(fill_rows, threads.pieces(shape[0], 256))
    return out
