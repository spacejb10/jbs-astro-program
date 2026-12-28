"""Raw photos from cameras. The files made here hold plain number patterns in the DNG layout, not pictures of anything.

They prove that the right pixels, colours and settings arrive; they cannot prove that every camera's own format works.
"""

import io
import struct
from datetime import datetime

import numpy as np
import pytest
import tifffile
from astropy.io import fits

from jbvbs.core.errors import FitsReadError
from jbvbs.core.models import Exposure
from jbvbs.ingest import platesolve, raw, scanner
from jbvbs.ingest.headers import shift_pattern
from jbvbs.ingest.pictures import is_picture_name, open_picture
from jbvbs.ingest.reader import read_exposure, read_plane, read_raw

H, W = 160, 240
LEVEL = {"R": 1000, "G": 2000, "B": 3000}


def pattern_photo(path, pattern="RGGB", margin=(0, 0), extra=(), size=(H, W)):
    """Every pixel tells its colour (thousands) and its place (units), so a shift by one pixel cannot go unnoticed."""
    y, x = np.mgrid[: size[0], : size[1]]
    colour = np.array([LEVEL[c] for c in pattern]).reshape(2, 2)
    data = (colour[y % 2, x % 2] + (y * 7 + x) % 500).astype(np.uint16)
    top, left = margin
    inside = shift_pattern(pattern, left, top)  # DNG counts the colours from the corner of the picture area
    tags = [
        (50706, "B", 4, (1, 4, 0, 0), True), (50708, "s", 0, "Pattern Maker One", True), (271, "s", 0, "Pattern Maker", True),
        (272, "s", 0, "One", True), (33421, "H", 2, (2, 2), True), (33422, "B", 4, tuple("RGB".index(c) for c in inside), True),
        (50721, "2i", 9, (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1), True), (50714, "H", 1, 100, True),
        (50717, "H", 1, 15000, True), (50829, "I", 4, (top, left, size[0], size[1]), True), (33434, "2I", 1, (30, 1), True),
        (34855, "H", 1, 800, True), (37386, "2I", 1, (135, 1), True), (36867, "s", 0, "2024:01:02 22:30:00", True), *extra,
    ]  # fmt: skip
    tifffile.imwrite(path, data, photometric=32803, extratags=tags, metadata=None, software="")
    return data[top:, left:]


OFFSET = ((36881, "s", 0, "+01:00", True),)


@pytest.mark.parametrize("margin", [(0, 0), (1, 0), (0, 1), (3, 5), (4, 6)])
@pytest.mark.parametrize("pattern", ["RGGB", "GBRG"])
def test_colours_stay_in_place_when_the_sensor_has_a_margin(tmp_path, pattern, margin):
    path = tmp_path / "IMG_1.dng"
    expected = pattern_photo(path, pattern, margin, OFFSET)
    e = read_exposure(path)
    pixels = read_raw(e)
    assert pixels.dtype == np.uint16 and pixels.shape == (e.height, e.width)
    # LibRaw leaves out one more row or column after an odd margin, so that the colours start on an even one.
    top, left = margin[0] % 2, margin[1] % 2
    np.testing.assert_array_equal(pixels, expected[top : top + e.height, left : left + e.width])
    assert e.height >= expected.shape[0] - 2 and e.width >= expected.shape[1] - 2
    for plane, level in LEVEL.items():
        data = read_plane(e, plane).data
        assert level <= data.min() and data.max() < level + 500


def test_settings_become_the_same_entries_as_in_fits(tmp_path):
    path = tmp_path / "Ünïcode ☆" / "IMG_2.DNG"
    path.parent.mkdir()
    pattern_photo(path, extra=OFFSET)
    e = read_exposure(path)
    assert (e.camera, e.exposure_s, e.gain, e.focal_length_mm, e.egain) == ("Pattern One", 30, 800, 135, None)
    assert e.date_obs == "2024-01-02T21:30:00.000000"
    assert e.jd_utc_mid == pytest.approx(2460312.395833333 + 15 / 86400, abs=1e-8)
    assert "UTC+01:00, from the photo" in e.time_source and not any("clock" in i for i in e.issues)
    assert e.header["SATURATE"] == 15000 and e.offset == 100
    assert e.image_type == "unknown" and e.is_light and not e.is_stack and len(e.content_id) == 32


def test_without_a_time_zone_the_computers_is_used_and_said(tmp_path):
    path = tmp_path / "a.dng"
    pattern_photo(path)
    e = read_exposure(path)
    there = datetime(2024, 1, 2, 22, 30).astimezone()
    assert datetime.fromisoformat(e.date_obs) == there.replace(tzinfo=None) - there.utcoffset()
    assert any("does not say which time zone" in i for i in e.issues) and "from this computer" in e.time_source
    counts = {}
    scanner._summarise(e, counts)
    assert any("time zone" in c for c in counts)


def test_a_clock_that_was_never_set_gives_no_time():
    assert raw.camera_time({"DateTimeOriginal": "0000:00:00 00:00:00"})[0] is None
    assert raw.camera_time({"DateTimeOriginal": "1980:01:01 00:00:00"})[0] is None
    assert raw.camera_time({})[0] is None


def test_fractions_and_negative_zones():
    when, _, _ = raw.camera_time({"DateTimeOriginal": "2024:01:01 20:00:00", "SubSecTimeOriginal": "25", "OffsetTimeOriginal": "-05:30"})
    assert when == datetime(2024, 1, 2, 1, 30, 0, 250000)


@pytest.mark.parametrize(
    ("folder", "kind"),
    [("Darks", "dark"), ("flats", "flat"), ("Bias", "bias"), ("biases", "bias"), ("offsets", "bias"), ("Lights", "light"),
     ("dark frames", "dark"), ("dark flats", "dark"), ("Dark skies trip", "unknown"), ("M 31", "unknown")],
)  # fmt: skip
def test_frame_type_from_the_folder(tmp_path, folder, kind):
    path = tmp_path / folder / "IMG_3.dng"
    path.parent.mkdir()
    pattern_photo(path, extra=OFFSET)
    assert read_exposure(path).image_type == kind


def tiff_block(entries):
    """A little-endian TIFF directory of text entries, the form in which cameras store their settings."""
    at, body, data = 8 + 2 + 12 * len(entries) + 4, b"", b""
    for tag, text in entries:
        value = text.encode() + b"\0"
        body += struct.pack("<HHII", tag, 2, len(value), at + len(data))
        data += value
    return b"II*\0" + struct.pack("<IH", 8, len(entries)) + body + struct.pack("<I", 0) + data


def box(kind, body):
    return struct.pack(">I4s", len(body) + 8, kind) + body


def test_settings_of_a_canon_cr3():
    one = tiff_block([(271, "Canon"), (272, "Canon EOS R6")])
    two = tiff_block([(36867, "2024:05:06 01:02:03"), (36881, "+02:00")])
    uuid = box(b"uuid", raw._CR3_SETTINGS + box(b"CMT1", one) + box(b"CMT2", two))
    s = raw.read_settings(io.BytesIO(box(b"ftyp", b"crx 0000") + box(b"moov", uuid)))
    assert raw._camera_name(s) == "Canon EOS R6"
    assert raw.camera_time(s)[0] == datetime(2024, 5, 5, 23, 2, 3)


def test_settings_of_olympus_and_panasonic_files():
    block = tiff_block([(272, "E-M1"), (271, "OLYMPUS CORPORATION")])
    for number in (b"RO", b"U\0"):
        s = raw.read_settings(io.BytesIO(block[:2] + number + block[4:]))
        assert raw._camera_name(s) == "Olympus E-M1"


def test_pixel_size():
    assert raw._pixel_size({"FocalPlaneXResolution": 5798.6577, "FocalPlaneResolutionUnit": 2.0}) == pytest.approx(4.38, abs=0.01)
    assert raw._pixel_size({"FocalPlaneXResolution": 72.0, "FocalPlaneResolutionUnit": 2.0}) is None
    assert raw._pixel_size({}) is None


def test_unusable_files_say_why(tmp_path):
    junk = tmp_path / "junk.cr2"
    junk.write_bytes(b"this is not a photo" * 500)
    with pytest.raises(FitsReadError, match="not a raw photo|damaged"):
        read_exposure(junk)
    with pytest.raises(FitsReadError, match="no longer at"):
        read_exposure(tmp_path / "gone.nef")
    colour = tmp_path / "colour.dng"
    tags = [(50706, "B", 4, (1, 4, 0, 0), True), (50708, "s", 0, "Pattern", True), (50721, "2i", 9, (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1), True)]
    tifffile.imwrite(colour, np.full((H, W, 3), 500, np.uint16), photometric=34892, extratags=tags, metadata=None)
    with pytest.raises(FitsReadError, match="full RAW|damaged|not a raw"):
        read_exposure(colour)


def test_a_file_changed_after_import_is_refused(tmp_path):
    path = tmp_path / "a.dng"
    pattern_photo(path)
    e = read_exposure(path)
    pattern_photo(path, size=(H + 20, W))
    with pytest.raises(FitsReadError, match="has changed"):
        read_raw(e)


def test_import_finds_raw_photos_and_leaves_previews_alone(tmp_path):
    pattern_photo(tmp_path / "IMG_1.dng")
    (tmp_path / "IMG_1.JPG").write_bytes(b"x")
    failed = []
    assert [p[-9:] for p in scanner.find_files([str(tmp_path)], True, failed)] == ["IMG_1.dng"] and not failed
    list(scanner.find_files([str(tmp_path / "IMG_1.JPG")], True, failed))
    assert "nor a raw photo" in failed[0][1]


def test_deep_sky_opens_a_raw_photo(tmp_path):
    path = tmp_path / "a.dng"
    data = pattern_photo(path)
    p = open_picture(path)
    assert is_picture_name("X.CR3") and p.bayer == "RGGB" and not p.is_stack
    np.testing.assert_array_equal(p.raw, data[: p.raw.shape[0], : p.raw.shape[1]])


def test_astap_gets_the_same_pixels_as_fits(tmp_path):
    path = tmp_path / "a.dng"
    pattern_photo(path)
    before = path.read_bytes()
    e = read_exposure(path)
    copy = platesolve.fits_copy(e, tmp_path)
    np.testing.assert_array_equal(fits.getdata(copy), read_raw(e))
    assert fits.getheader(copy)["FOCALLEN"] == 135 and path.read_bytes() == before
    a = platesolve.attempts(None, True)[0]
    args = platesolve.command(tmp_path / "astap.exe", e, tmp_path / "o", None, a, copy)
    assert args[args.index("-f") + 1] == str(copy) and "-fov" in args
    assert isinstance(e, Exposure)


def test_settings_line_of_an_empty_dataset():
    from jbvbs.ui.datasets import settings_text

    assert settings_text([])[1] == ""
    assert settings_text([Exposure(path="a.fit", image_type="dark", exposure_s=5)])[1].startswith("5")
