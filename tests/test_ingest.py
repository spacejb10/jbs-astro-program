"""Header, time, session and error-handling logic. No image data is created anywhere in these tests."""

import json
from datetime import datetime

import numpy as np
import pytest

from jbvbs.core.errors import Cancelled, FitsReadError
from jbvbs.core.models import Exposure
from jbvbs.core.settings import Settings
from jbvbs.ingest import headers, reader, scanner
from jbvbs.ingest.headers import parse_header

ASIAIR = {
    "SIMPLE": True, "BITPIX": 16, "NAXIS": 2, "NAXIS1": 6248, "NAXIS2": 4176, "BZERO": 32768, "BSCALE": 1,
    "CREATOR": "ZWO ASIAIR Plus", "INSTRUME": "ZWO ASI2600MC Pro", "TELESCOP": "Mount", "IMAGETYP": "Light",
    "EXPOSURE": 60.0, "EXPTIME": 60.0, "GAIN": 100, "OFFSET": 50, "EGAIN": 0.25, "CCD-TEMP": -10.0, "SET-TEMP": -10,
    "XBINNING": 1, "YBINNING": 1, "XPIXSZ": 3.76, "FOCALLEN": 400, "RA": 83.8221, "DEC": -5.3911,
    "OBJCTRA": "05 35 17.3", "OBJCTDEC": "-05 23 28", "BAYERPAT": "RGGB", "OBJECT": "M 42",
    "SITELAT": 51.5, "SITELONG": 359.9, "DATE-OBS": "2024-01-01T00:00:00.000000", "STACKCNT": 1,
}  # fmt: skip


def parse(path="C:/x/a.fit", drop=(), **changes):
    h = {k: v for k, v in ASIAIR.items() if k not in drop}
    h.update({k.replace("_", "-"): v for k, v in changes.items()})
    return parse_header(h, path)


def said(e, words):
    return any(words in i for i in e.issues)


def test_asiair_header():
    e = parse()
    assert e.issues == []
    assert (e.width, e.height, e.channels, e.bitpix) == (6248, 4176, 1, 16)
    assert e.jd_utc_mid == pytest.approx(2460310.5 + 30 / 86400, abs=1e-9)
    assert e.time_source == "DATE-OBS + EXPTIME/2"
    assert (e.bayer_pattern, e.image_type, e.is_stack) == ("RGGB", "light", False)
    assert (e.gain, e.offset, e.egain, e.focal_length_mm) == (100, 50, 0.25, 400)
    assert e.site_lon_deg == pytest.approx(-0.1)
    json.dumps(e.header)


def test_date_only_is_not_a_time():
    e = parse(DATE_OBS="2024-01-01")
    assert e.jd_utc_mid is None and e.date_obs is None and said(e, "only a date")


def test_date_and_separate_time():
    e = parse_header({**ASIAIR, "DATE-OBS": "2024-01-01", "TIME-OBS": "12:00:00"}, "a.fit")
    assert e.jd_utc_mid == pytest.approx(2460311.0 + 30 / 86400, abs=1e-9)


def test_missing_exposure_gives_no_mid_time():
    e = parse(drop=("EXPTIME", "EXPOSURE"))
    assert e.date_obs and e.jd_utc_mid is None and said(e, "without an exposure time")


@pytest.mark.parametrize(
    ("extra", "seconds", "source"),
    [
        ({"DATE-AVG": "2024-01-01T00:01:00"}, 60, "DATE-AVG"),
        ({"DATE-END": "2024-01-01T00:01:00"}, 30, "DATE-END - EXPTIME/2"),
        ({"MJD-OBS": 60310.0}, 30, "MJD-OBS + EXPTIME/2"),
        ({"JD": 2460310.5}, 30, "JD + EXPTIME/2"),
    ],
)
def test_other_time_sources(extra, seconds, source):
    h = {k: v for k, v in ASIAIR.items() if k != "DATE-OBS"} | extra
    e = parse_header(h, "a.fit")
    assert e.jd_utc_mid == pytest.approx(2460310.5 + seconds / 86400, abs=1e-8)
    assert e.time_source == source


def test_contradictory_times_and_exposures_are_reported():
    assert said(parse(DATE_AVG="2024-01-01T00:10:00"), "DATE-AVG disagrees")
    assert said(parse(EXPOSURE=10.0), "disagree")


def test_local_time_alone_is_not_used():
    h = {k: v for k, v in ASIAIR.items() if k != "DATE-OBS"} | {"DATE-LOC": "2024-01-01T01:00:00"}
    e = parse_header(h, "a.fit")
    assert e.jd_utc_mid is None and said(e, "Only a local time")


def test_right_ascension_in_hours_is_recognised_by_the_sky_solution():
    """The values of a public WASP-12 exposure from AstroImageJ, and of a star that NASA's TESS files give in degrees."""
    where = {"CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP", "CRVAL1": 97.67974, "CRVAL2": 29.67644, "CRPIX1": 2048.0,
             "CRPIX2": 2048.0, "CD1_1": -1e-4, "CD2_2": 1e-4}  # fmt: skip
    h = {"NAXIS": 2, "NAXIS1": 4096, "NAXIS2": 4096, "RA_OBJ": 6.523715, "DEC_OBJ": 29.660812}
    e = parse_header({**h, **where}, "a.fits")
    assert e.ra_deg == pytest.approx(97.855725) and said(e, "in hours")
    assert parse_header(h, "a.fits").ra_deg == pytest.approx(6.523715)  # nothing to decide by: left as written
    e = parse_header({**h, **where, "CRVAL1": 6.6}, "a.fits")
    assert e.ra_deg == pytest.approx(6.523715) and not said(e, "in hours")


def test_unset_clock_and_garbage_values():
    assert parse(DATE_OBS="1970-01-01T00:00:10").jd_utc_mid is None
    e = parse(
        DATE_OBS="yesterday", GAIN="high", CCD_TEMP=900, RA=400.0, OBJCTRA="xx", EXPTIME=-1, EXPOSURE="?"
    )
    assert (e.jd_utc_mid, e.gain, e.ccd_temp, e.ra_deg, e.exposure_s) == (None, None, None, None, None)
    assert len(e.issues) >= 6


def test_empty_header_does_not_raise():
    e = parse_header({}, "a.fit")
    assert e.image_type == "unknown" and e.width == 0 and e.issues


def test_utc_offset_and_time_system():
    assert headers.parse_datetime("2024-01-01T01:00:00+01:00") == (datetime(2024, 1, 1), True)
    e = parse(TIMESYS="TAI", DATE_OBS="2024-01-01T00:00:37")  # TAI - UTC = 37 s since 2017
    assert e.jd_utc_mid == pytest.approx(2460310.5 + 30 / 86400, abs=1e-8)


def test_position_variants():
    assert parse(drop=("RA", "DEC")).ra_deg == pytest.approx(83.822, abs=1e-3)
    assert parse(RA=5.5881, DEC=-5.3911).ra_deg == pytest.approx(83.822, abs=1e-3)  # hours by mistake
    assert parse(RA=0.0, DEC=0.0, OBJCTRA="", OBJCTDEC="").ra_deg is None
    assert said(parse(RA=10.0), "differ by")
    assert headers.sexagesimal("-00 30 00") == -0.5


def test_type_from_name_only_without_header_value():
    e = parse("C:/x/Dark_60.0s_Bin1.fit", drop=("IMAGETYP",))
    assert e.image_type == "dark" and said(e, "file name")
    assert parse("C:/x/Dark_60.0s.fit").image_type == "light"
    assert parse("C:/x/Darkness.fit", drop=("IMAGETYP",)).image_type == "unknown"


def test_stacks():
    assert parse(STACKCNT=20).is_stack
    assert parse("C:/x/Stacked_20_M42.fit").is_stack
    assert parse(BITPIX=-32, drop=("STACKCNT",)).is_stack  # ASIAIR never writes single exposures as floats
    e = parse(BITPIX=-32, CREATOR="Other", drop=("STACKCNT",))
    assert not e.is_stack and said(e, "floating point")


def test_bayer_offsets_and_row_order():
    assert parse(XBAYROFF=1).bayer_pattern == "GRBG"
    assert parse(YBAYROFF=1).bayer_pattern == "GBRG"
    assert parse(ROWORDER="BOTTOM-UP").bayer_pattern == "GBRG"
    assert parse(ROWORDER="BOTTOM-UP", NAXIS2=4175).bayer_pattern == "RGGB"
    assert parse(ROWORDER="TOP-DOWN").bayer_pattern == "RGGB"
    assert parse(INSTRUME="ZWO ASI2600MM Pro").bayer_pattern is None


def test_plane_from_tiny_mosaic():
    raw = np.array([[1, 10, 2, 20, 9], [30, 5, 40, 6, 9], [9, 9, 9, 9, 9]], np.uint16)
    assert reader.bayer_plane(raw, "RGGB", "G").tolist() == [[20.0, 30.0]]
    assert reader.bayer_plane(raw, "RGGB", "R").tolist() == [[1.0, 2.0]]
    assert reader.bayer_plane(raw, "RGGB", "B").tolist() == [[5.0, 6.0]]
    assert reader.bayer_any(raw == 40, "RGGB", "G").tolist() == [[False, True]]


def test_scaling_is_exact():
    stored = np.array([-32768, 0, 32767], np.int16)
    out = reader._scaled(stored, 32768.0, 1.0, None)
    assert out.dtype == np.uint16 and out.tolist() == [0, 32768, 65535]
    out = reader._scaled(np.array([1, -5], np.int16), 0.0, 2.0, -5)
    assert out[0] == 2 and np.isnan(out[1])


def test_saturation_level_follows_bit_depth():
    assert reader.saturation_level(np.array([[1, 3], [5, 6]], np.uint16), {}) == pytest.approx(0.99 * 65535)
    assert reader.saturation_level(np.array([[4, 12], [20, 24]], np.uint16), {}) == pytest.approx(
        0.99 * 65532
    )
    assert reader.saturation_level(np.array([[1, 3]], np.uint16), {"SATURATE": 50000}) == pytest.approx(49500)


def test_bad_files_are_reported_not_raised(store, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "notes.fits").write_text("this is a text file, not an image\n" * 50)
    (folder / "empty.fit").write_bytes(b"")
    (folder / "readme.txt").write_text("ignored")
    ds = store.create_dataset("t")
    out = scanner.import_paths(store, ds, [str(folder), str(folder / "gone.fit"), str(folder / "readme.txt")],
                               True, Settings(), lambda f, m: None, lambda: False)  # fmt: skip
    assert out.added == 0 and len(out.failed) == 4
    assert store.exposures(ds) == []
    with pytest.raises(FitsReadError):
        reader.read_exposure(folder / "notes.fits")


def test_import_can_be_cancelled(store, tmp_path):
    (tmp_path / "a.fits").write_text("x")
    ds = store.create_dataset("t")
    with pytest.raises(Cancelled):
        scanner.import_paths(store, ds, [str(tmp_path)], True, Settings(), lambda f, m: None, lambda: True)


def test_find_files(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("b.fit", "a.fits.gz", "c.fits.fz", "d.jpg", "._e.fit", "sub/f.FTS"):
        (tmp_path / name).write_text("x")
    names = [
        p.replace("\\", "/").rsplit("/", 1)[-1] for p in scanner.find_files([str(tmp_path)] * 2, True, [])
    ]
    assert names == ["a.fits.gz", "b.fit", "c.fits.fz", "f.FTS"]
    assert len(list(scanner.find_files([str(tmp_path)], False, []))) == 3


def test_content_id_depends_on_content_only(tmp_path):
    a, b, c = (tmp_path / n for n in "abc")
    a.write_bytes(b"x" * 1000)
    b.write_bytes(b"x" * 1000)
    c.write_bytes(b"x" * 1001)
    assert reader.content_id(a) == reader.content_id(b) != reader.content_id(c)


def _exposure(name, jd):
    return Exposure(path=f"C:/x/{name}.fit", content_id=name, jd_utc_mid=jd)


def test_group_by_gap():
    assert scanner.group_by_gap([1.0, 0.0, 0.1, 1.1], 4.0) == [[1, 2], [0, 3]]
    assert scanner.group_by_gap([], 4.0) == []


def test_sessions_do_not_disturb_existing_ones(store):
    ds = store.create_dataset("t")
    store.add_exposures(ds, [_exposure("a", 2460310.5), _exposure("b", 2460311.5), _exposure("u", None)])
    scanner.assign_sessions(store, ds, {"a", "b", "u"}, 4.0)
    first = {e.content_id: e.session_id for e in store.exposures(ds)}
    assert len(set(first.values())) == 3
    store.rename_session(first["a"], "My night")
    store.add_exposures(ds, [_exposure("a2", 2460310.6), _exposure("c", 2460320.5)])
    scanner.assign_sessions(store, ds, {"a2", "c"}, 4.0)
    after = {e.content_id: e.session_id for e in store.exposures(ds)}
    assert {k: after[k] for k in first} == first
    assert after["a2"] == first["a"] and after["c"] not in first.values()
    assert "My night" in [s.name for s in store.sessions(ds)]


def test_a_border_that_saw_no_light_is_cut_off(tmp_path):
    from astropy.io import fits

    numbers = np.arange(80 * 120, dtype=np.int32).reshape(80, 120)
    hdu = fits.PrimaryHDU(numbers)
    hdu.header["TRIMSEC"], hdu.header["CRPIX1"], hdu.header["CRPIX2"] = "[11:110,5:74]", 60.5, 40.0
    hdu.writeto(tmp_path / "raw.fits")
    e = reader.read_exposure(tmp_path / "raw.fits")
    assert (e.width, e.height) == (100, 70) and (e.header["CRPIX1"], e.header["CRPIX2"]) == (50.5, 36.0)
    assert np.array_equal(reader.read_raw(e), numbers[4:74, 10:110])
    e.width, e.height = 120, 80  # imported by an earlier version
    assert np.array_equal(reader.read_raw(e), numbers)


@pytest.mark.parametrize("entry", ["[18:3071,5:2046]", "[1:120,1:80]", "[1:10,1:10]", "N/A", None])
def test_an_entry_that_does_not_fit_the_image_cuts_nothing(entry):
    from jbvbs.ingest.headers import light_area

    assert light_area({"NAXIS": 2, "NAXIS1": 120, "NAXIS2": 80, "TRIMSEC": entry}) is None
    assert light_area({"NAXIS": 2, "NAXIS1": 120, "NAXIS2": 80, "TRIMSEC": "[11:110,5:74]", "BAYERPAT": "RGGB"}) is None
