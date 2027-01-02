"""The slowest loops in C (``pixels.c``), for 64-bit Windows. Without the library numpy does the same work, only slower.

ctypes lets go of Python's lock during a call, so ``core.threads`` can run these side by side.
Arrays must be C-contiguous and of the type stated; the callers see to that.
"""

from __future__ import annotations

import ctypes
import logging
import os
from ctypes import POINTER, c_double, c_float, c_int, c_int16, c_int32, c_int64, c_uint8, c_uint16
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("jbvbs.native")

VERSION = 2  # jb_version() in pixels.c must say the same
LIBRARY = Path(__file__).with_name("pixels.dll")


def _load() -> ctypes.CDLL | None:
    if os.environ.get("JBVBS_NO_NATIVE"):  # for tests, and to rule the library out when something looks wrong
        return None
    try:
        found = ctypes.CDLL(str(LIBRARY))
        if found.jb_version() != VERSION:
            raise OSError("it belongs to another version")
    except (OSError, AttributeError) as exc:
        log.info("fast loops are not available (%s); numpy is used", exc)
        return None
    i64, f64, f32, u16, u8 = c_int64, POINTER(c_double), POINTER(c_float), POINTER(c_uint16), POINTER(c_uint8)
    found.jb_warp.argtypes = [f32, i64, i64, f64, f64, i64, i64, i64, c_float, f32]
    found.jb_warp.restype = None
    found.jb_add.argtypes = [i64, f32, u16, f32, f32, u16, f32, f32, c_float, c_float, c_float, c_int]
    found.jb_add.restype = None
    found.jb_sky_and_centre.argtypes = [
        f32, i64, i64, i64, f64, f64, POINTER(i64), POINTER(i64), i64, c_double, c_double, c_double, c_double, f64,
        c_double, f64, f64, POINTER(i64), f64, f64, u8,
    ]  # fmt: skip
    found.jb_sky_and_centre.restype = c_int
    found.jb_any_near.argtypes = [u8, i64, i64, i64, f64, f64, c_double, u8]
    found.jb_any_near.restype = None
    i16, i32 = POINTER(c_int16), POINTER(c_int32)
    found.jb_shifted_sum.argtypes = [POINTER(i16), i64, i64, i64, POINTER(i64), POINTER(i64), c_int16, i16, i64, i32, i32, i16]
    found.jb_shifted_sum.restype = i64
    found.jb_along.argtypes = [POINTER(i16), i64, i64, i64, f64, f64, f64]
    found.jb_along.restype = None
    return found


lib: Any = _load()

_TYPES = {"f4": c_float, "f8": c_double, "i8": c_int64, "i4": c_int32, "i2": c_int16, "u2": c_uint16, "u1": c_uint8, "b1": c_uint8}


def ptr(a: np.ndarray):
    """Pointer to the first value of a C-contiguous array."""
    if not a.flags.c_contiguous:
        raise ValueError("the array is not contiguous")
    return a.ctypes.data_as(POINTER(_TYPES[a.dtype.str[1:]]))


def plain(a: np.ndarray, kind: type) -> bool:
    """True if ``a`` can be handed over as it is."""
    return a.ndim == 2 and a.dtype == kind and a.flags.c_contiguous
