"""Read XISF, the format of PixInsight. Strictly read-only, following the XISF 1.0 specification.

A file is a header in XML and blocks of pixels, which may be compressed. The header is turned into the same entries as a FITS header, so
everything after this treats both alike. The first image of a file is used: later ones are maps and masks.

The first row stored is the top one. The properties of a sky solution count from there, with the middle of the first pixel at 0.5. Entries that
look like FITS (CRPIX2 and so on) do not say from which side they count: PixInsight takes them from the bottom in most cases, while many programs
write them from the top. A position that may be upside down is worse than none, so they only serve as a start for finding the position.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO
from xml.etree import ElementTree as ET

import numpy as np

from ..core.errors import FitsReadError
from ..core.models import Exposure
from .headers import number, parse_header
from .platesolve import WCS_KEY

SUFFIX = ".xisf"
FORMATS = {"UInt8": "u1", "UInt16": "u2", "UInt32": "u4", "Float32": "f4", "Float64": "f8"}
PROJECTIONS = {
    "Gnomonic": "TAN", "Stereographic": "STG", "ZenithalEqualArea": "ZEA", "Orthographic": "SIN", "PlateCarree": "CAR", "Mercator": "MER",
    "HammerAitoff": "AIT",
}  # fmt: skip
SOLUTIONS = ("AstrometricSolution:", "PCL:AstrometricSolution:")  # of the specification, and as PixInsight named them before
HASHES = {"sha1": "sha1", "sha256": "sha256", "sha512": "sha512", "sha3256": "sha3_256", "sha3512": "sha3_512"}
FALLBACKS = {  # FITS entry -> property that says the same, and what it must be multiplied with
    "DATE-OBS": ("Observation:Time:Start", None), "OBJECT": ("Observation:Object:Name", None), "EXPTIME": ("Instrument:ExposureTime", 1.0),
    "RA": ("Observation:Center:RA", 1.0), "DEC": ("Observation:Center:Dec", 1.0),
    "FILTER": ("Instrument:Filter:Name", None), "INSTRUME": ("Instrument:Camera:Name", None), "TELESCOP": ("Instrument:Telescope:Name", None),
    "FOCALLEN": ("Instrument:Telescope:FocalLength", 1000.0), "XPIXSZ": ("Instrument:Sensor:XPixelSize", 1.0),
    "XBINNING": ("Instrument:Camera:XBinning", 1.0), "YBINNING": ("Instrument:Camera:YBinning", 1.0),
    "CCD-TEMP": ("Instrument:Sensor:Temperature", 1.0),
}  # fmt: skip
STRUCTURE = ("SIMPLE", "BITPIX", "EXTEND", "BZERO", "BSCALE", "BLANK", "CHECKSUM", "DATASUM", "ROWORDER", "END")
LONGEST_HEADER = 256 * 1024 * 1024
UNSURE = (
    "This XISF file carries a position only as FITS entries, which do not say which way up the picture was, so it could be mirrored. "
    "It is not used. The position can be found again from the stars."
)
MIN_SIDE = 16  # smaller ones are not pictures


@dataclass(slots=True)
class Image:
    index: int
    element: ET.Element
    width: int
    height: int
    stored: int  # channels in the file
    channels: int  # of them, 1 or 3 are the picture; the others are masks
    kind: str  # of numpy
    data: ET.Element  # the element that says where the pixels are


def is_xisf_name(name: str) -> bool:
    return name.lower().endswith(SUFFIX)


# ---- the header --------------------------------------------------------------------------------
def _open(path: str) -> BinaryIO:
    name = Path(path).name
    try:
        return open(path, "rb")
    except FileNotFoundError as exc:
        raise FitsReadError(f"{name} is no longer at {path}.") from exc
    except OSError as exc:
        raise FitsReadError(f"{name} cannot be opened: permission denied or in use by another program.") from exc


def _root(f: BinaryIO, name: str) -> ET.Element:
    start = f.read(16)
    if start[:8] != b"XISF0100" or len(start) < 16:
        raise FitsReadError(f"{name} is not an XISF file of version 1.0, or its beginning is damaged.")
    length = struct.unpack("<I", start[8:12])[0]
    if not 0 < length <= LONGEST_HEADER:
        raise FitsReadError(f"{name} is damaged: its header has an impossible length.")
    text = f.read(length)
    end = text.rfind(b"</xisf>")  # filled up with zeros, and a signature may follow
    if len(text) < length or end < 0:
        raise FitsReadError(f"{name} is incomplete. The copy was probably interrupted.")
    if b"<!DOCTYPE" in text or b"<!ENTITY" in text:  # not allowed in XISF, and a known way to do harm
        raise FitsReadError(f"{name} is not a usual XISF file.")
    try:
        root = ET.fromstring(text[: end + 7])
    except ET.ParseError as exc:
        raise FitsReadError(f"{name} is damaged: its header cannot be read ({exc}).") from exc
    for e in root.iter():
        if isinstance(e.tag, str):
            e.tag = e.tag.rpartition("}")[2]
    return root


def _image(root: ET.Element, name: str, index: int | None = None) -> Image:
    why = "it holds no picture"
    for i, e in enumerate(root.findall("Image")):
        if index is not None and i != index:
            continue
        try:
            width, height, stored = (int(v) for v in e.get("geometry", "").split(":"))
        except ValueError:
            why = "its picture does not have two dimensions"
            continue
        kind, space = FORMATS.get(e.get("sampleFormat", "")), e.get("colorSpace", "Gray")
        channels = {"Gray": 1, "RGB": 3}.get(space, 0)
        if min(width, height) < MIN_SIDE or stored < channels:
            why = "its picture is too small or damaged"
        elif kind is None:
            why = f"pixels of the kind {e.get('sampleFormat')} cannot be read here"
        elif not channels:
            why = f"the colours are stored as {space}. Convert it to RGB in PixInsight"
        else:
            inside = e.find("Data") if e.get("location") == "embedded" else e
            if inside is None:
                raise FitsReadError(f"{name} is damaged: its picture has no pixels.")
            return Image(i, e, width, height, stored, channels, kind, inside)
    raise FitsReadError(f"{name} cannot be used: {why}.")


def _of(image: Image, root: ET.Element, tag: str) -> list[ET.Element]:
    """The elements of a kind that belong to an image, also those it only refers to."""
    named = {e.get("uid"): e for e in root if e.get("uid")}
    out = [named.get(e.get("ref")) if e.tag == "Reference" else e for e in image.element]
    return [e for e in out if e is not None and e.tag == tag]


def _value(text: str) -> Any:
    """The value of a FITS entry as it was written: 'text', T, F or a number."""
    text = text.strip()
    if text.startswith("'"):
        return text[1:].removesuffix("'").replace("''", "'").rstrip()
    if text in ("T", "F"):
        return text == "T"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            continue
    return text


def _properties(image: Image, root: ET.Element) -> dict[str, ET.Element]:
    return {str(e.get("id")): e for e in _of(image, root, "Property")}


def _said(f: BinaryIO, e: ET.Element, name: str) -> Any:
    """The value of a property: text, a number, or an array of numbers. None if it is of another kind or damaged."""
    kind = e.get("type", "")
    try:
        if kind == "String":
            return (_block(f, e, name).decode("utf-8") if e.get("location") else e.text or "").strip()
        if kind in ("F64Vector", "Vector", "F64Matrix", "Matrix"):
            rows, columns = int(e.get("rows", 1)), int(e.get("columns", e.get("length", 0)))
            values = np.frombuffer(_block(f, e, name), ">f8" if e.get("byteOrder") == "big" else "<f8")
            return values.reshape(rows, columns).astype(float) if "Matrix" in kind else values.astype(float) if len(values) == columns else None
        return e.get("value")
    except (FitsReadError, ValueError):
        return None


def _header(f: BinaryIO, image: Image, root: ET.Element, name: str) -> tuple[dict[str, Any], bool]:
    """The entries, and whether a position was left out because it does not say which way up it is."""
    cards: dict[str, Any] = {}
    history = []
    for e in _of(image, root, "FITSKeyword"):
        key = str(e.get("name", "")).strip().upper()
        if key in ("HISTORY", "COMMENT"):
            history.append(f"{e.get('value', '')} {e.get('comment', '')}".strip())
        elif key and key not in STRUCTURE and not key.startswith("NAXIS") and key not in cards:
            cards[key] = _value(str(e.get("value", "")))
    if history:
        cards["HISTORY"] = "\n".join(history)
    said = _properties(image, root)
    for key, (prop, factor) in FALLBACKS.items():
        if cards.get(key) in (None, "") and prop in said and (v := _said(f, said[prop], name)) not in (None, ""):
            v = v if factor is None else None if (n := number(v)) is None else n * factor
            if v is not None:
                cards[key] = v
    if patterns := _of(image, root, "ColorFilterArray"):
        if patterns[0].get("width") == patterns[0].get("height") == "2":
            cards = {k: v for k, v in cards.items() if k not in ("XBAYROFF", "YBAYROFF")}  # it starts at the first pixel
            cards["BAYERPAT"] = patterns[0].get("pattern", "")
    places = {k: cards.pop(k) for k in list(cards) if WCS_KEY.match(k)}
    solution = _solution(f, said, name)
    cards |= solution
    if not solution and str(places.get("CTYPE1", "")).upper().startswith("RA") and not {"RA", "OBJCTRA"} & set(cards):
        cards |= {"RA": places.get("CRVAL1"), "DEC": places.get("CRVAL2")}
    cards |= {"BITPIX": int(image.kind[1]) * (-8 if image.kind[0] == "f" else 8), "NAXIS": 3 if image.channels == 3 else 2}
    cards |= {"NAXIS1": image.width, "NAXIS2": image.height} | ({"NAXIS3": 3} if image.channels == 3 else {})
    return cards, not solution and "CRVAL1" in places


# ---- places in the sky -------------------------------------------------------------------------
def _solution(f: BinaryIO, said: dict[str, ET.Element], name: str) -> dict[str, Any]:
    """The linear part of PixInsight's solution as FITS entries. It leaves out the fine distortion of the optics."""
    for prefix in SOLUTIONS:
        parts = ("ProjectionSystem", "ReferenceCelestialCoordinates", "ReferenceImageCoordinates", "LinearTransformationMatrix")
        if any(prefix + p not in said for p in parts):
            continue
        system, sky, place, m = (_said(f, said[prefix + p], name) for p in parts)
        code = PROJECTIONS.get(system) if isinstance(system, str) else None
        if code is None or any(not isinstance(a, np.ndarray) or a.shape != s or not np.isfinite(a).all() for a, s in ((sky, (2,)), (place, (2,)), (m, (2, 2)))):
            continue
        out: dict[str, Any] = {
            "CTYPE1": f"RA---{code}", "CTYPE2": f"DEC--{code}", "CRVAL1": float(sky[0]), "CRVAL2": float(sky[1]), "CRPIX1": float(place[0]) + 0.5,
            "CRPIX2": float(place[1]) + 0.5, "CD1_1": float(m[0, 0]), "CD1_2": float(m[0, 1]), "CD2_1": float(m[1, 0]), "CD2_2": float(m[1, 1]),
        }  # fmt: skip
        for part, keys in (("ReferenceNativeCoordinates", ("PV1_1", "PV1_2")), ("CelestialPoleNativeCoordinates", ("LONPOLE", "LATPOLE"))):
            v = _said(f, said[prefix + part], name) if prefix + part in said else None
            usual = part.startswith("Reference") and isinstance(v, np.ndarray) and v.shape == (2,) and tuple(v) == (0.0, 90.0) and code in ("TAN", "STG", "ZEA", "SIN")
            if isinstance(v, np.ndarray) and v.shape == (2,) and not usual:
                out |= dict(zip(keys, map(float, v), strict=True))
        return out
    return {}


# ---- blocks of data ----------------------------------------------------------------------------
def _block(f: BinaryIO, e: ET.Element, name: str, expected: int | None = None) -> bytes | bytearray:
    """The bytes an element refers to, checked and unpacked."""
    where = e.get("location", "embedded" if e.tag == "Data" else "")
    kind, *rest = where.split(":")
    if kind == "attachment" and len(rest) == 2:
        start, size = (int(v) for v in rest)
        total = os.fstat(f.fileno()).st_size
        if start < 0 or size < 0 or start + size > total:
            raise FitsReadError(f"{name} is incomplete: {total:,} of {start + size:,} bytes are present. The copy was probably interrupted.")
        f.seek(start)
        data: bytes = f.read(size)
    elif kind == "inline" or e.tag == "Data":
        code = rest[0] if rest else e.get("encoding", "base64")
        try:
            text = "".join((e.text or "").split())
            data = base64.b64decode(text, validate=True) if code == "base64" else bytes.fromhex(text)
        except (ValueError, binascii.Error) as exc:
            raise FitsReadError(f"{name} is damaged.") from exc
    else:
        raise FitsReadError(f"The pixels of {name} are in another file. Save it in PixInsight as one ordinary XISF file.")
    if check := e.get("checksum"):
        way, _, digest = check.partition(":")
        algorithm = HASHES.get(way.lower().replace("-", ""))
        if algorithm and hashlib.new(algorithm, data).hexdigest() != digest.strip().lower():
            raise FitsReadError(f"{name} is damaged: its contents do not match the checksum written into it.")
    if not (packing := e.get("compression")):
        return data
    codec, *sizes = packing.split(":")
    full = int(sizes[0])
    if expected is not None and full != expected:
        raise FitsReadError(f"{name} is damaged: its pixels do not match its header.")
    parts = [tuple(int(v) for v in p.split(",")) for p in e.get("subblocks", "").split(":") if p] or [(len(data), full)]
    if sum(p[0] for p in parts) != len(data) or sum(p[1] for p in parts) != full:
        raise FitsReadError(f"{name} is damaged: its packed parts do not fit together.")
    out, at = bytearray(), 0
    shown = memoryview(data)
    for packed, size in parts:
        piece = shown[at : at + packed]
        out += _unpack(codec.removesuffix("+sh"), piece, size, name)
        at += packed
    return _unshuffle(out, int(sizes[1])) if codec.endswith("+sh") else out


def _unpack(codec: str, piece: memoryview, size: int, name: str) -> bytes | memoryview:
    try:
        if codec == "zlib":
            out = zlib.decompressobj().decompress(piece, size + 1)
        elif codec in ("lz4", "lz4hc"):
            import lz4.block

            out = lz4.block.decompress(piece, uncompressed_size=size)
        elif codec == "zstd":
            import zstandard

            out = zstandard.ZstdDecompressor().decompress(piece, max_output_size=size)
        else:
            raise FitsReadError(f"{name} is compressed in a way that cannot be read here ({codec}). Save it in PixInsight with zlib or without compression.")
        if len(out) == size:
            return out
    except (FitsReadError, MemoryError):
        raise
    except Exception:  # each library has its own kind of error for damaged data
        pass
    if len(piece) == size:  # parts that packing does not make smaller are stored as they are
        return piece
    raise FitsReadError(f"{name} is damaged: its compressed pixels cannot be unpacked.")


def _unshuffle(data: bytearray, item: int) -> bytes | bytearray:
    """Before packing, the first bytes of all numbers were put first, then all second ones, and so on."""
    n = len(data) // item if item > 0 else 0
    if item < 2 or not n:
        return data
    whole = np.frombuffer(data, np.uint8, n * item).reshape(item, n).T.tobytes()
    return whole + bytes(data[n * item :])


# ---- what the reader uses ----------------------------------------------------------------------
def read_xisf_exposure(path: str, content_id: str) -> Exposure:
    name = Path(path).name
    with _open(path) as f:
        stat = os.fstat(f.fileno())
        root = _root(f, name)
        image = _image(root, name)
        try:
            header, unsure = _header(f, image, root, name)
        except (ValueError, OverflowError) as exc:
            raise FitsReadError(f"{name} is damaged: its header cannot be read ({exc}).") from exc
        kind, *rest = image.data.get("location", "").split(":")
        if kind == "attachment" and len(rest) == 2 and all(r.isdigit() for r in rest) and sum(map(int, rest)) > stat.st_size:
            raise FitsReadError(f"{name} is incomplete: {stat.st_size:,} of {sum(map(int, rest)):,} bytes are present. The copy was probably interrupted.")
    e = parse_header(header, path)
    e.hdu_index = image.index
    if unsure:
        e.issues.append(UNSURE)
    e.file_size, e.mtime_ns, e.content_id = stat.st_size, stat.st_mtime_ns, content_id
    return e


def read_xisf_pixels(e: Exposure) -> np.ndarray:
    """The numbers as stored, native-endian, shape (h, w) or (3, h, w). A private copy."""
    with _open(e.path) as f:
        if e.file_size and os.fstat(f.fileno()).st_size != e.file_size:
            raise FitsReadError(f"{e.name} has changed since it was imported. Import it again.")
        image = _image(_root(f, e.name), e.name, e.hdu_index)
        if (image.height, image.width, image.channels) != (e.height, e.width, e.channels):
            raise FitsReadError(f"{e.name} has changed since it was imported. Import it again.")
        need = image.width * image.height * image.stored * int(image.kind[1])
        try:
            data = _block(f, image.data, e.name, need)
        except (ValueError, IndexError) as exc:
            raise FitsReadError(f"{e.name} is damaged: it does not say correctly where its pixels are.") from exc
    if len(data) != need:
        raise FitsReadError(f"{e.name} is damaged: its pixels do not match its header.")
    order = ">" if "big" in (image.data.get("byteOrder"), image.element.get("byteOrder")) else "<"
    a = np.frombuffer(data, order + image.kind)
    if image.element.get("pixelStorage", "Planar").lower() == "normal":
        a = np.moveaxis(a.reshape(image.height, image.width, image.stored), -1, 0)
    else:
        a = a.reshape(image.stored, image.height, image.width)
    a = a[:3] if image.channels == 3 else a[0]
    return np.array(a, dtype=a.dtype.newbyteorder("="), order="C", copy=True)
