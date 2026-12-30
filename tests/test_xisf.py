"""XISF files of PixInsight. The files made here hold plain number patterns, written byte by byte after the XISF 1.0 specification.

They prove that pixels, entries and places arrive as the specification says. They were not written by PixInsight.
"""

import base64
import hashlib
import struct
import zlib
from pathlib import Path

import lz4.block
import numpy as np
import pytest
import zstandard
from astropy.io import fits

from jbvbs.core.errors import FitsReadError
from jbvbs.ingest import platesolve, scanner, xisf
from jbvbs.ingest.pictures import is_picture_name, open_picture
from jbvbs.ingest.reader import read_exposure, read_raw

H, W = 40, 60
CARDS = {"DATE-OBS": "'2026-01-02T22:30:00'", "EXPTIME": "120.", "IMAGETYP": "'LIGHT'", "OBJECT": "'Pattern'", "INSTRUME": "'Camera'", "GAIN": "100"}
NAMES = {"u1": "UInt8", "u2": "UInt16", "u4": "UInt32", "f4": "Float32", "f8": "Float64"}
SKY = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 83.6, "CRVAL2": 22.0, "CRPIX1": 21.0, "CRPIX2": 11.0,
       "CD1_1": -0.001, "CD1_2": 0.0002, "CD2_1": 0.0002, "CD2_2": 0.001}  # fmt: skip


def ramp(kind="u2", channels=1):
    y, x = np.mgrid[:H, :W]
    a = np.stack([(y * W + x + 5000 * c) % (250 if kind == "u1" else 60000) for c in range(channels)]).astype(kind)
    return a / a.dtype.type(20000) if kind[0] == "f" else a


def shuffled(b, item):
    return np.frombuffer(b, np.uint8).reshape(-1, item).T.tobytes()


def write(path, a, cards=CARDS, inside="", codec="", extra="", big=False, space=None, parts=1, order="Planar", after=""):
    """``a``: (channels, h, w)."""
    data = (np.moveaxis(a, 0, -1) if order == "Normal" else a).astype(a.dtype.newbyteorder(">" if big else "<")).tobytes()
    full, item, attributes = len(data), a.dtype.itemsize, extra
    if codec:
        if codec.endswith("+sh"):
            data = shuffled(data, item)
        pack = {"zlib": zlib.compress, "lz4": lambda b: lz4.block.compress(b, store_size=False), "zstd": zstandard.ZstdCompressor().compress,
                "lz4hc": lambda b: lz4.block.compress(b, mode="high_compression", store_size=False)}[codec.removesuffix("+sh")]  # fmt: skip
        pieces = [bytes(p) for p in np.array_split(np.frombuffer(data, np.uint8), parts)]
        packed = [pack(p) for p in pieces]
        data = b"".join(packed)
        attributes += f' compression="{codec}:{full}{f":{item}" if codec.endswith("+sh") else ""}"'
        if parts > 1:
            attributes += ' subblocks="' + ":".join(f"{len(p)},{len(q)}" for p, q in zip(packed, pieces, strict=True)) + '"'
    if big:
        attributes += ' byteOrder="big"'
    if "CHECK" in attributes:
        attributes = attributes.replace("CHECK", "sha-1:" + hashlib.sha1(data).hexdigest())
    words = "".join(f'<FITSKeyword name="{k}" value="{v}" comment=""/>' for k, v in cards.items())
    text = (
        '<?xml version="1.0" encoding="UTF-8"?><xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
        f'<Image geometry="{a.shape[2]}:{a.shape[1]}:{a.shape[0]}" sampleFormat="{NAMES[a.dtype.str[1:]]}" pixelStorage="{order}" '
        f'colorSpace="{space or ("RGB" if len(a) >= 3 else "Gray")}" location="attachment:8192:{len(data)}"{attributes}>{words}{inside}</Image>{after}</xisf>'
    ).encode()
    assert len(text) < 8176
    path.write_bytes(b"XISF0100" + struct.pack("<II", len(text), 0) + text.ljust(8176, b"\0") + data)
    return path


def vector(name, *values, kind="F64Vector", prefix="PCL:AstrometricSolution:"):
    size = 'rows="2" columns="2"' if "Matrix" in kind else f'length="{len(values)}"'
    body = base64.b64encode(np.array(values, "<f8").tobytes()).decode()
    return f'<Property id="{prefix}{name}" type="{kind}" {size} location="inline:base64">{body}</Property>'


def solution(prefix="PCL:AstrometricSolution:", system="Gnomonic"):
    """SKY, as PixInsight stores it: counted from the corner of the first pixel, the top row first."""
    return (
        f'<Property id="{prefix}ProjectionSystem" type="String">{system}</Property>'
        + vector("ReferenceCelestialCoordinates", 83.6, 22.0, prefix=prefix) + vector("ReferenceImageCoordinates", 20.5, 10.5, prefix=prefix)
        + vector("LinearTransformationMatrix", -0.001, 0.0002, 0.0002, 0.001, kind="F64Matrix", prefix=prefix)
        + vector("ReferenceNativeCoordinates", 0, 90, prefix=prefix)
    )  # fmt: skip


# ---- pixels ------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", list(NAMES))
@pytest.mark.parametrize("channels", [1, 3])
def test_every_kind_of_pixel(tmp_path, kind, channels):
    a = ramp(kind, channels)
    path = write(tmp_path / "a.xisf", a)
    before = path.read_bytes()
    e = read_exposure(path)
    got = read_raw(e)
    assert got.dtype == np.dtype(kind) and got.flags.writeable and (e.width, e.height, e.channels) == (W, H, channels)
    np.testing.assert_array_equal(got, a if channels == 3 else a[0])
    assert path.read_bytes() == before


@pytest.mark.parametrize("codec", ["zlib", "zlib+sh", "lz4", "lz4+sh", "lz4hc", "lz4hc+sh", "zstd", "zstd+sh"])
@pytest.mark.parametrize("parts", [1, 3])
def test_every_kind_of_packing(tmp_path, codec, parts):
    a = ramp("f4", 3)
    e = read_exposure(write(tmp_path / "a.xisf", a, codec=codec, parts=parts, extra=' checksum="CHECK"'))
    np.testing.assert_array_equal(read_raw(e), a)


def test_parts_that_do_not_get_smaller_are_stored_as_they_are(tmp_path):
    a = ramp("u2")
    path = write(tmp_path / "a.xisf", a, extra=f' compression="zlib:{a.nbytes}" subblocks="{a.nbytes},{a.nbytes}"')
    np.testing.assert_array_equal(read_raw(read_exposure(path)), a[0])


@pytest.mark.parametrize("options", [{"big": True}, {"order": "Normal"}, {"big": True, "order": "Normal", "codec": "zlib+sh"}])
def test_other_orders(tmp_path, options):
    a = ramp("u2", 3)
    np.testing.assert_array_equal(read_raw(read_exposure(write(tmp_path / "a.xisf", a, **options))), a)


def test_a_mask_beside_the_picture_is_left_out(tmp_path):
    a = ramp("u2", 4)
    np.testing.assert_array_equal(read_raw(read_exposure(write(tmp_path / "a.xisf", a))), a[:3])
    np.testing.assert_array_equal(read_raw(read_exposure(write(tmp_path / "b.xisf", a[:2]))), a[0])


# ---- entries -----------------------------------------------------------------------------------
def test_entries_arrive_like_those_of_a_fits_file(tmp_path):
    e = read_exposure(write(tmp_path / "a.xisf", ramp()))
    hdu = fits.PrimaryHDU(ramp()[0], fits.Header({k: v.strip("'") if v[0] == "'" else float(v) for k, v in CARDS.items()}))
    hdu.writeto(tmp_path / "a.fits")
    f = read_exposure(tmp_path / "a.fits")
    for key in ("jd_utc_mid", "date_obs", "exposure_s", "image_type", "object_name", "camera", "gain", "is_stack", "bayer_pattern", "width", "height"):
        assert getattr(e, key) == getattr(f, key), key
    assert e.jd_utc_mid and not e.is_stack and e.image_type == "light"


def test_properties_stand_in_for_missing_entries(tmp_path):
    said = (
        '<Property id="Observation:Time:Start" type="TimePoint" value="2026-01-02T22:30:00.000Z"/><Property id="Instrument:ExposureTime" type="Float32" value="60"/>'
        '<Property id="Instrument:Telescope:FocalLength" type="Float32" value="0.4"/><Property id="Observation:Object:Name" type="String">M 1</Property>'
    )
    e = read_exposure(write(tmp_path / "a.xisf", ramp(), {}, said))
    assert (e.exposure_s, e.focal_length_mm, e.object_name) == (60, pytest.approx(400), "M 1") and e.date_obs.startswith("2026-01-02T22:30")
    e = read_exposure(write(tmp_path / "b.xisf", ramp(), {"EXPTIME": "120"}, said))
    assert e.exposure_s == 120


def test_colour_pattern(tmp_path):
    cfa = '<ColorFilterArray pattern="GRBG" width="2" height="2"/>'
    e = read_exposure(write(tmp_path / "a.xisf", ramp(), CARDS | {"BAYERPAT": "'RGGB'", "YBAYROFF": "1", "ROWORDER": "'BOTTOM-UP'"}, cfa))
    assert e.bayer_pattern == "GRBG"
    e = read_exposure(write(tmp_path / "b.xisf", ramp(), CARDS | {"BAYERPAT": "'RGGB'"}))
    assert e.bayer_pattern == "RGGB"


def test_entries_the_picture_only_refers_to(tmp_path):
    path = write(tmp_path / "a.xisf", ramp(), {}, '<Reference ref="K1"/>', after='<FITSKeyword uid="K1" name="OBJECT" value="\'M 1\'" comment=""/>')
    assert read_exposure(path).object_name == "M 1"


# ---- places ------------------------------------------------------------------------------------
def places(e):
    wcs, origin = platesolve.plate_solution(e)
    assert origin == "header"
    return np.array(wcs.all_pix2world([0, 20, 59], [0, 10, 39], 0))


def wanted():
    from astropy.wcs import WCS

    return np.array(WCS(fits.Header(SKY)).all_pix2world([0, 20, 59], [0, 10, 39], 0))


@pytest.mark.parametrize("prefix", xisf.SOLUTIONS)
def test_the_solution_of_pixinsight(tmp_path, prefix):
    e = read_exposure(write(tmp_path / "a.xisf", ramp(), inside=solution(prefix)))
    assert e.has_wcs
    np.testing.assert_allclose(places(e), wanted(), atol=1e-9)


def test_fits_entries_that_may_be_upside_down_are_only_a_start(tmp_path):
    sky = {k: f"'{v}'" if isinstance(v, str) else v for k, v in SKY.items()}
    path = write(tmp_path / "a.xisf", ramp(), CARDS | sky)
    e = read_exposure(path)
    assert not e.has_wcs and platesolve.plate_solution(e) is None and xisf.UNSURE in e.issues
    assert (e.ra_deg, e.dec_deg) == (83.6, 22.0)
    p = open_picture(path)
    assert p.wcs is None and p.note == xisf.UNSURE
    e = read_exposure(write(tmp_path / "b.xisf", ramp(), CARDS | sky | {"RA": "84.0", "DEC": "21.5"}))
    assert (e.ra_deg, e.dec_deg) == (84.0, 21.5)


def test_the_solution_wins_over_the_entries_and_nonsense_is_no_place(tmp_path):
    wrong = {k: f"'{v}'" if isinstance(v, str) else v for k, v in (SKY | {"CRVAL1": 10.0}).items()}
    e = read_exposure(write(tmp_path / "a.xisf", ramp(), wrong, solution()))
    np.testing.assert_allclose(places(e), wanted(), atol=1e-9)
    assert xisf.UNSURE not in e.issues
    assert not read_exposure(write(tmp_path / "b.xisf", ramp(), inside=solution(system="Unheard of"))).has_wcs


def test_deep_sky_opens_it_the_right_way_round(tmp_path):
    a = ramp("f4", 3)
    p = open_picture(write(tmp_path / "a.xisf", a, inside=solution()))
    assert p.wcs is not None and p.solved_by == "header" and p.is_stack
    # East is to the right of north here, so the picture is turned over and its places with it.
    assert p.flipped
    np.testing.assert_array_equal(p.raw, a[:, ::-1])
    assert p.to_sky(20, H - 1 - 10) == (pytest.approx(83.6), pytest.approx(22.0))


# ---- damaged and other files -------------------------------------------------------------------
def test_damaged_files_are_explained(tmp_path):
    good = write(tmp_path / "a.xisf", ramp(), codec="zlib", extra=' checksum="CHECK"').read_bytes()
    bad = tmp_path / "b.xisf"
    for body, said in ((good[:9000], "incomplete"), (good[:3000], "incomplete"), (b"SIMPLE  = " + good, "not an XISF"), (b"", "not an XISF"),
                       (good.replace(good[16:54], b"<!DOCTYPE xisf>".ljust(38)), "not a usual"), (good.replace(b"</Image>", b"</Imaga>"), "damaged")):  # fmt: skip
        bad.write_bytes(body)
        with pytest.raises(FitsReadError, match=said):
            read_exposure(bad)
    changed = bytearray(good)
    changed[-5] ^= 255
    bad.write_bytes(changed)
    with pytest.raises(FitsReadError, match="checksum"):
        read_raw(read_exposure(bad))
    bad.write_bytes(bytes(changed).replace(b"checksum=", b"nochecks="))
    with pytest.raises(FitsReadError, match="unpacked"):
        read_raw(read_exposure(bad))
    with pytest.raises(FitsReadError, match="no longer"):
        read_exposure(tmp_path / "gone.xisf")


def test_what_cannot_be_read_is_said_plainly(tmp_path):
    path = write(tmp_path / "a.xisf", ramp("f4", 3), space="CIELab")
    with pytest.raises(FitsReadError, match="Convert it to RGB"):
        read_exposure(path)
    path.write_bytes(write(path, ramp()).read_bytes().replace(b"UInt16", b"UInt64"))
    with pytest.raises(FitsReadError, match="UInt64"):
        read_exposure(path)
    e = read_exposure(write(path, ramp()))
    path.write_bytes(path.read_bytes().replace(b'"attachment:8192:4800"', b'"url(other.xisb)"     '))
    with pytest.raises(FitsReadError, match="another file"):
        read_raw(e)


# ---- the rest of the application -----------------------------------------------------------------
def test_it_is_found_and_protected(tmp_path):
    from jbvbs.core.errors import JbvbsError
    from jbvbs.reporting.text import atomic

    write(tmp_path / "Light_1.XISF", ramp())
    failed = []
    assert [Path(p).name for p in scanner.find_files([str(tmp_path)], True, failed)] == ["Light_1.XISF"] and not failed
    assert is_picture_name("a.XISF")
    with pytest.raises(JbvbsError), atomic(tmp_path / "Light_1.XISF"):
        pass


def test_astap_gets_a_fits_copy(tmp_path):
    e = read_exposure(write(tmp_path / "a.xisf", ramp()))
    assert platesolve.needs_copy(e.path) and not platesolve.needs_copy("a.fits") and platesolve.needs_copy("a.cr2")
    np.testing.assert_array_equal(fits.getdata(platesolve.fits_copy(e, tmp_path)), ramp()[0])
