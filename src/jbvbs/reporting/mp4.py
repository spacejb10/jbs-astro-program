"""Write a video as MP4 (H.264) with the encoder that is part of Windows (Media Foundation), so that none has to come with the program."""

from __future__ import annotations

import ctypes
import sys
import uuid
from collections.abc import Iterable
from ctypes import POINTER, byref, c_int64, c_long, c_uint32, c_uint64, c_void_p, c_wchar_p
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import JbvbsError

VERSION = 0x00020070
SECOND = 10_000_000  # Media Foundation counts in steps of 100 ns
# places in the tables of functions, in the order of the Windows headers
RELEASE, SET_UINT32, SET_UINT64, SET_GUID = 2, 21, 22, 24
LOCK, UNLOCK, SET_LENGTH = 3, 4, 6
SET_TIME, SET_DURATION, ADD_BUFFER = 36, 38, 42
ADD_STREAM, SET_INPUT, BEGIN, WRITE, FINALIZE = 3, 4, 5, 6, 11
NOT_POSSIBLE = "Windows could not make the video on this computer. Save it as a GIF instead."


def _guid(text: str) -> Any:
    return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


MAJOR_TYPE, SUBTYPE = _guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f"), _guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
VIDEO, H264, RGB32 = (_guid(f"{x}-0000-0010-8000-00aa00389b71") for x in ("73646976", "34363248", "00000016"))
BITRATE, INTERLACE = _guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e"), _guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd")
FRAME_SIZE, FRAME_RATE = _guid("1652c33d-d6b2-4012-b834-72030849a37d"), _guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0")
PIXEL_ASPECT, STRIDE = _guid("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6"), _guid("644b4e48-1e02-4516-b0eb-c01ca9d49ac6")


def _ok(result: int) -> None:
    if result < 0:
        raise JbvbsError(f"{NOT_POSSIBLE} (code {result & 0xFFFFFFFF:08X})")


def _call(thing: c_void_p, place: int, *args: tuple[Any, Any]) -> None:
    """Call the function at ``place`` of a Windows object; each argument is (type, value)."""
    table = ctypes.cast(thing, POINTER(POINTER(c_void_p))).contents
    kind = ctypes.WINFUNCTYPE(c_long, c_void_p, *(t for t, _ in args))
    _ok(kind(table[place])(thing, *(v for _, v in args)))


def _release(thing: c_void_p) -> None:
    if thing:
        table = ctypes.cast(thing, POINTER(POINTER(c_void_p))).contents
        ctypes.WINFUNCTYPE(c_uint32, c_void_p)(table[RELEASE])(thing)


def _kind(mf: Any, subtype: Any, width: int, height: int, fps: int, more: tuple[Any, int]) -> c_void_p:
    t = c_void_p()
    _ok(mf.MFCreateMediaType(byref(t)))
    for key, value in ((MAJOR_TYPE, VIDEO), (SUBTYPE, subtype)):
        _call(t, SET_GUID, (c_void_p, ctypes.addressof(key)), (c_void_p, ctypes.addressof(value)))
    for key, a, b in ((FRAME_SIZE, width, height), (FRAME_RATE, fps, 1), (PIXEL_ASPECT, 1, 1)):
        _call(t, SET_UINT64, (c_void_p, ctypes.addressof(key)), (c_uint64, a << 32 | b))
    _call(t, SET_UINT32, (c_void_p, ctypes.addressof(INTERLACE)), (c_uint32, 2))  # whole pictures
    key, value = more
    _call(t, SET_UINT32, (c_void_p, ctypes.addressof(key)), (c_uint32, value))
    return t


def write_mp4(frames: Iterable[np.ndarray], path: Path, width: int, height: int, fps: int = 30, bitrate: int = 12_000_000) -> int:
    """Each frame is (height, width, 4) uint8 in the order blue, green, red, unused. Returns how many were written.

    Width and height have to be even. Nothing is left behind at ``path`` when it fails.
    """
    if sys.platform != "win32" or width % 2 or height % 2:
        raise JbvbsError(NOT_POSSIBLE)
    tmp = path.with_name(path.stem + ".part.mp4")  # the ending tells Windows which kind of file to write
    n = 0
    ole = ctypes.windll.ole32
    started = ole.CoInitializeEx(None, 0) >= 0  # negative: the thread was set up before, in another way that also works
    writer, kinds, mf = c_void_p(), [], None
    try:
        try:
            mf, rw = ctypes.windll.mfplat, ctypes.windll.mfreadwrite
        except OSError as exc:  # the editions of Windows without media features
            raise JbvbsError(NOT_POSSIBLE) from exc
        _ok(mf.MFStartup(VERSION, 0))
        rw.MFCreateSinkWriterFromURL.argtypes = [c_wchar_p, c_void_p, c_void_p, c_void_p]
        _ok(rw.MFCreateSinkWriterFromURL(str(tmp), None, None, byref(writer)))
        kinds = [_kind(mf, H264, width, height, fps, (BITRATE, bitrate)), _kind(mf, RGB32, width, height, fps, (STRIDE, width * 4))]
        stream = c_uint32()
        _call(writer, ADD_STREAM, (c_void_p, kinds[0]), (c_void_p, ctypes.addressof(stream)))
        _call(writer, SET_INPUT, (c_uint32, stream.value), (c_void_p, kinds[1]), (c_void_p, None))
        _call(writer, BEGIN)
        for frame in frames:
            _write(mf, writer, stream.value, np.ascontiguousarray(frame), (height, width, 4), n, fps)
            n += 1
        _call(writer, FINALIZE)
        _release(writer)
        writer = c_void_p()
        tmp.replace(path)
        return n
    finally:
        _release(writer)
        for k in kinds:
            _release(k)
        if mf is not None:
            mf.MFShutdown()
        if started:
            ole.CoUninitialize()
        tmp.unlink(missing_ok=True)


def _write(mf: Any, writer: c_void_p, stream: int, data: np.ndarray, shape: tuple[int, int, int], n: int, fps: int) -> None:
    if data.shape != shape or data.dtype != np.uint8:
        raise ValueError(f"a frame is {data.shape} {data.dtype}, not {shape}")
    buffer, sample, start = c_void_p(), c_void_p(), c_void_p()
    try:
        _ok(mf.MFCreateMemoryBuffer(c_uint32(data.nbytes), byref(buffer)))
        _call(buffer, LOCK, (c_void_p, ctypes.addressof(start)), (c_void_p, None), (c_void_p, None))
        ctypes.memmove(start, data.ctypes.data, data.nbytes)
        _call(buffer, UNLOCK)
        _call(buffer, SET_LENGTH, (c_uint32, data.nbytes))
        _ok(mf.MFCreateSample(byref(sample)))
        _call(sample, ADD_BUFFER, (c_void_p, buffer))
        begin = n * SECOND // fps
        _call(sample, SET_TIME, (c_int64, begin))
        _call(sample, SET_DURATION, (c_int64, (n + 1) * SECOND // fps - begin))
        _call(writer, WRITE, (c_uint32, stream), (c_void_p, sample))
    finally:
        _release(sample)
        _release(buffer)
