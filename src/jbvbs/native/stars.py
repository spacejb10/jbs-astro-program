"""The functions of SEP that the application uses, on several cores (``stars.c``). Without the library SEP itself does the work.

Same arguments and same results as in the package ``sep``, as far as they are used here.
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int64,
    c_short,
    c_void_p,
    create_string_buffer,
)

import numpy as np
import sep

from ..core import threads
from . import lib, plain, ptr

_AT_A_TIME = 64
_OUT_OF_MEMORY = 1  # MEMORY_ALLOC_ERROR in sepcore.h
_FIELDS = (("x", "f8"), ("y", "f8"), ("a", "f4"), ("b", "f4"), ("theta", "f4"), ("flux", "f4"), ("peak", "f4"),
           ("npix", "i8"), ("flag", "i2"))  # fmt: skip

if lib is not None:
    _f4, _f8, _u1, _i2 = POINTER(c_float), POINTER(c_double), POINTER(ctypes.c_uint8), POINTER(c_short)
    _image = [_f4, _u1, c_int64, c_int64]
    lib.jb_extract.argtypes = [_f4, _f4, _u1, c_int64, c_int64, c_float, c_int, c_int64, c_int, POINTER(c_void_p), c_char_p]
    lib.jb_count.argtypes = [c_void_p]
    lib.jb_catalog.argtypes = [c_void_p, _f8, _f8, _f4, _f4, _f4, _f4, _f4, POINTER(c_int64), _i2]
    lib.jb_catalog.restype = None
    lib.jb_free.argtypes = [c_void_p]
    lib.jb_free.restype = None
    lib.jb_flux_radius.argtypes = [*_image, c_int64, _f8, _f8, _f8, c_double, c_int, _f8, _i2]
    lib.jb_winpos.argtypes = [*_image, c_int64, _f8, _f8, _f8, _f8, _f8, _i2]
    lib.jb_sum_circle.argtypes = [
        _f4, _f4, _u1, c_int64, c_int64, c_double, c_int64, _f8, _f8, c_double, c_int, _f8, _f8, _i2,
    ]  # fmt: skip


def _fits(data: np.ndarray, noise: np.ndarray | None, mask: np.ndarray | None) -> bool:
    return (
        lib is not None
        and plain(data, np.float32)
        and (noise is None or (plain(noise, np.float32) and noise.shape == data.shape))
        and (mask is None or (plain(mask, np.bool_) and mask.shape == data.shape))
    )


def _or_null(a: np.ndarray | None):
    return None if a is None else ptr(a)


def _double(a) -> np.ndarray:
    return np.ascontiguousarray(a, np.float64)


def _shared(n: int, work) -> None:
    """work(slice) for all stars, in threads. It returns SEP's status."""
    if any(threads.each(work, threads.pieces(n, _AT_A_TIME))):
        raise MemoryError  # the only thing that can go wrong with arrays of the right type


def extract(data: np.ndarray, threshold: float, err: np.ndarray, mask: np.ndarray | None, minarea: int) -> np.ndarray:
    if not _fits(data, err, mask):
        return sep.extract(data, threshold, err=err, mask=mask, minarea=minarea)
    found, why = c_void_p(), create_string_buffer(512)
    status = lib.jb_extract(
        ptr(data), ptr(err), _or_null(mask), *data.shape, threshold, minarea, sep.get_extract_pixstack(),
        sep.get_sub_object_limit(), byref(found), why,
    )  # fmt: skip
    if status == _OUT_OF_MEMORY:
        raise MemoryError
    if status:
        raise Exception(why.value.decode("ascii", "replace"))  # as SEP does; the caller looks at the words
    try:
        columns = {name: np.empty(lib.jb_count(found), kind) for name, kind in _FIELDS}
        kinds = {"f8": c_double, "f4": c_float, "i8": c_int64, "i2": c_short}
        lib.jb_catalog(found, *(columns[name].ctypes.data_as(POINTER(kinds[kind])) for name, kind in _FIELDS))
    finally:
        lib.jb_free(found)
    # Doubles, as SEP gives them: what is computed from single precision would round differently.
    out = np.empty(len(columns["x"]), [(name, kind.replace("f4", "f8")) for name, kind in _FIELDS])
    for name, values in columns.items():
        out[name] = values
    return out


def flux_radius(data, x, y, r_max, share: float, mask, subpix: int) -> tuple[np.ndarray, np.ndarray]:
    if not _fits(data, None, mask):
        return sep.flux_radius(data, x, y, r_max, share, mask=mask, subpix=subpix)
    x, y, r_max = _double(x), _double(y), _double(r_max)
    radius, flag = np.empty(len(x)), np.empty(len(x), np.int16)

    def work(s: slice) -> int:
        return lib.jb_flux_radius(
            ptr(data), _or_null(mask), *data.shape, len(x[s]), ptr(x[s]), ptr(y[s]), ptr(r_max[s]), share, subpix,
            ptr(radius[s]), flag[s].ctypes.data_as(POINTER(c_short)),
        )  # fmt: skip

    _shared(len(x), work)
    return radius, flag


def winpos(data, x, y, sigma, mask) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not _fits(data, None, mask):
        return sep.winpos(data, x, y, sigma, mask=mask)
    x, y, sigma = _double(x), _double(y), _double(sigma)
    xw, yw, flag = np.empty(len(x)), np.empty(len(x)), np.empty(len(x), np.int16)

    def work(s: slice) -> int:
        return lib.jb_winpos(
            ptr(data), _or_null(mask), *data.shape, len(x[s]), ptr(x[s]), ptr(y[s]), ptr(sigma[s]), ptr(xw[s]), ptr(yw[s]),
            flag[s].ctypes.data_as(POINTER(c_short)),
        )  # fmt: skip

    _shared(len(x), work)
    return xw, yw, flag


def sum_circle(
    data, x, y, radius: float, err=None, mask=None, gain: float | None = None, subpix: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not _fits(data, err, mask):
        return sep.sum_circle(data, x, y, radius, err=err, mask=mask, gain=gain, subpix=subpix)
    x, y = _double(x), _double(y)
    flux, error, flag = np.empty(len(x)), np.empty(len(x)), np.empty(len(x), np.int16)

    def work(s: slice) -> int:
        return lib.jb_sum_circle(
            ptr(data), _or_null(err), _or_null(mask), *data.shape, gain or 0.0, len(x[s]), ptr(x[s]), ptr(y[s]), radius,
            subpix, ptr(flux[s]), ptr(error[s]), flag[s].ctypes.data_as(POINTER(c_short)),
        )  # fmt: skip

    _shared(len(x), work)
    return flux, error, flag
