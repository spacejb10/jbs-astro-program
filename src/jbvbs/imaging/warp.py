"""Resample an image on to the reference frame. For detection only: photometry uses the original pixels."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import affine_transform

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
    matrix = np.array([[back[1, 1], back[1, 0]], [back[0, 1], back[0, 0]]])
    offset = np.array([back[1, 2], back[0, 2]])
    return affine_transform(
        data,
        matrix,
        offset=offset,
        output_shape=shape,
        output=np.float32,
        order=1,
        mode="constant",
        cval=fill,
    )
