"""Darks, flats and bias frames. All files here hold plain number patterns, not pictures of anything: they show whether the
arithmetic, the matching and the import are right. No real calibration frames were available when this was written."""

import numpy as np
import pytest
from astropy.io import fits

from jbvbs.core import paths
from jbvbs.core.errors import FitsReadError
from jbvbs.core.models import Exposure
from jbvbs.core.settings import Settings
from jbvbs.ingest import calibration, reader, scanner
from jbvbs.ingest.reader import read_plane, read_raw

H, W = 64, 96
Y, X = np.mgrid[:H, :W]
DARK = (500 + (X * 7 + Y * 3) % 40).astype(np.float64)  # a different level in each pixel
SLOPE = (X + W * Y) / (W * H)  # no value may repeat often: that is what an overexposed picture looks like
FLAT = 1 + ((X + 2 * Y) % 5 - 2) / 10 + 0.1 * SLOPE  # 0.8 to 1.3
LIGHT = 2000 + (X * 5 + Y * 11) % 300


def write(path, data, kind=None, exposure=60.0, gain=100, extra=()):
    h = fits.Header()
    h["INSTRUME"], h["GAIN"], h["EXPTIME"], h["CCD-TEMP"], h["DATE-OBS"] = "Pattern", gain, exposure, -10.0, "2024-01-02T22:00:00"
    if kind:
        h["IMAGETYP"] = kind
    for k, v in extra:
        h[k] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.rint(data).astype(np.uint16), h).writeto(path)


@pytest.fixture
def files(tmp_path):
    for i in range(4):
        write(tmp_path / "lights" / f"a{i}.fits", DARK + LIGHT * FLAT + i, "Light")
        write(tmp_path / "darks" / f"d{i}.fits", DARK, "Dark", extra=[("SERIES", i)])
        write(tmp_path / "flats" / f"f{i}.fits", DARK + 20000 * FLAT, "Flat", exposure=1.0, extra=[("SERIES", i)])
        write(tmp_path / "bias" / f"b{i}.fits", DARK, "Bias", exposure=0.0, extra=[("SERIES", i)])
    return tmp_path


def bring_in(store, ds, where, kind=None):
    return scanner.import_paths(store, ds, [str(where)], True, Settings(), lambda f, m: None, lambda: False, kind)


def prepare(store, ds):
    return calibration.prepare(store, ds, lambda f, m: None, lambda: False)


def lights(store, ds):
    return [e for e in store.exposures(ds) if e.is_light]


def test_without_calibration_frames_nothing_changes(store, files):
    ds = store.create_dataset("t")
    bring_in(store, ds, files / "lights")
    out = prepare(store, ds)
    assert (out.used, out.kinds, out.messages) == (0, [], [])
    for e in lights(store, ds):
        assert e.calibration is None and e.pixels_id == e.content_id
        np.testing.assert_array_equal(read_plane(e).data, read_raw(e))


def test_darks_and_flats_give_back_the_pattern(store, files):
    ds = store.create_dataset("t")
    before = {p: p.read_bytes() for p in files.rglob("*.fits")}
    for part in ("lights", "darks", "flats", "bias"):
        bring_in(store, ds, files / part)
    out = prepare(store, ds)
    assert out.used == 4 and set(out.kinds) == {"dark", "flat"} and out.messages == []
    e = lights(store, ds)[0]
    frame = read_plane(e)
    level = e.calibration["level"]
    np.testing.assert_allclose(frame.data, LIGHT / np.median(1 / FLAT) + level, atol=3)
    assert frame.step == 1 and e.pixels_id != e.content_id
    assert e.calibration["text"] == "4 darks, 4 flats"
    assert {p: p.read_bytes() for p in files.rglob("*.fits")} == before  # the user's files are only read
    assert not list(calibration.folder().glob("working-*"))


def test_darks_alone(store, files):
    ds = store.create_dataset("t")
    bring_in(store, ds, files / "lights")
    bring_in(store, ds, files / "darks")
    assert prepare(store, ds).kinds == ["dark"]
    e = lights(store, ds)[0]
    np.testing.assert_allclose(read_plane(e).data, LIGHT * FLAT + e.calibration["level"], atol=1.1)


def test_a_flat_keeps_the_colours(store, tmp_path):
    colour = np.array([[1.0, 2.0], [2.0, 0.5]])[Y % 2, X % 2] * (1 + 0.0005 * SLOPE)  # the lamp is not white
    pattern = [("BAYERPAT", "RGGB")]
    for i in range(3):
        write(tmp_path / "l" / f"{i}.fits", DARK + 3000 + i, "Light", extra=pattern)
        write(tmp_path / "d" / f"{i}.fits", DARK, "Dark", extra=[*pattern, ("SERIES", i)])
        write(tmp_path / "f" / f"{i}.fits", DARK + 10000 * colour, "Flat", exposure=1.0, extra=[*pattern, ("SERIES", i)])
    ds = store.create_dataset("t")
    bring_in(store, ds, tmp_path)
    out = prepare(store, ds)
    assert out.used == 3 and "flat" in out.kinds  # the level of the darks stands in for bias frames
    e = lights(store, ds)[0]
    for plane in "RGB":
        assert np.ptp(read_plane(e, plane).data) < 30  # without bias frames, the pattern of 40 stays in the faint blue of the flat
        assert np.median(read_plane(e, plane).data) == pytest.approx(3000 + e.calibration["level"], abs=5)


def test_flats_alone_are_not_used(store, files):
    ds = store.create_dataset("t")
    bring_in(store, ds, files / "lights")
    bring_in(store, ds, files / "flats")
    out = prepare(store, ds)
    assert out.used == 0 and any("bias" in m for m in out.messages)


@pytest.mark.parametrize("change", [{"exposure": 30.0}, {"gain": 200}, {"extra": [("CCD-TEMP", 5.0)]}])
def test_darks_that_do_not_fit_are_left_out(store, files, change):
    for i in range(3):
        write(files / "other" / f"{i}.fits", DARK, "Dark", **{**change, "extra": [*change.get("extra", []), ("SERIES", i)]})
    ds = store.create_dataset("t")
    bring_in(store, ds, files / "lights")
    bring_in(store, ds, files / "other")
    out = prepare(store, ds)
    assert out.used == 0 and any("4 of 4 exposures have no darks that fit" in m for m in out.messages)


def test_too_few_too_bright_and_overexposed(store, files):
    ds = store.create_dataset("t")
    bring_in(store, ds, files / "lights")
    write(files / "few" / "1.fits", DARK, "Dark")
    bring_in(store, ds, files / "few")
    out = prepare(store, ds)
    assert out.used == 0 and out.messages == ["Some darks were not used: at least 3 are needed."]
    for i in range(3):
        write(files / "bright" / f"{i}.fits", DARK + 9000, "Dark", extra=[("SERIES", i)])
    other = store.create_dataset("u")
    bring_in(store, other, files / "lights")
    bring_in(store, other, files / "bright")
    out = prepare(store, other)
    assert out.used == 0 and any("brighter" in m for m in out.messages)
    for i in range(3):
        write(files / "white" / f"{i}.fits", np.full((H, W), 65535), "Flat", exposure=1.0, extra=[("SERIES", i)])
    third = store.create_dataset("v")
    for part in ("lights", "darks", "white"):
        bring_in(store, third, files / part)
    out = prepare(store, third)
    assert out.kinds == ["dark"] and "Some flats were not used: they are overexposed." in out.messages


def test_one_hit_does_not_count():
    block = np.full((5, 2, 2), 100, np.float32)
    block[3, 0, 0] = 60000
    assert calibration.trimmed_mean(block).tolist() == [[100, 100], [100, 100]]


def test_what_the_user_says_counts_only_where_the_file_is_silent(store, tmp_path):
    write(tmp_path / "x" / "silent.fits", DARK)
    write(tmp_path / "x" / "light.fits", DARK + 5, "Light")
    ds = store.create_dataset("t")
    out = bring_in(store, ds, tmp_path / "x", "dark")
    assert out.added == 1 and [n.rsplit("light", 1)[-1] for n, _ in out.failed] == [".fits"]
    (e,) = store.exposures(ds)
    assert e.image_type == "dark" and e.session_id is None
    other = store.create_dataset("u")  # imported as ordinary exposures first
    bring_in(store, other, tmp_path / "x" / "silent.fits")
    assert lights(store, other)
    bring_in(store, other, tmp_path / "x" / "silent.fits", "dark")
    assert not lights(store, other)


def test_stopping_and_tidying(store, files):
    ds = store.create_dataset("t")
    bring_in(store, ds, files / "lights")
    bring_in(store, ds, files / "darks")
    prepare(store, ds)
    e = lights(store, ds)[0]
    assert len(list(paths.calibration_dir().glob("*.npy"))) == 1
    prepare(store, ds)
    assert lights(store, ds)[0].pixels_id == e.pixels_id
    store.set_calibration(ds, None)
    assert all(x.calibration is None for x in store.exposures(ds))
    calibration._tidy(store)
    assert not list(paths.calibration_dir().iterdir())
    with pytest.raises(FitsReadError, match="missing"):  # never quietly measured without
        read_plane(e)


def test_files_cleaned_by_another_program_are_left_alone():
    assert calibration.can_be_cleaned(Exposure("a.fits", image_type="light"))
    assert not calibration.can_be_cleaned(Exposure("a.fits", image_type="light", header={"CALSTAT": "BDF"}))
    assert not calibration.can_be_cleaned(Exposure("a.fits", image_type="light", is_stack=True))


def test_the_job_brings_everything_in_at_once(store, files):
    from jbvbs.worker.jobs import ImportJob
    from jbvbs.worker.main import _import

    class Rep:
        cancelled = staticmethod(lambda: False)
        progress = staticmethod(lambda f, m="": None)

    ds = store.create_dataset("t")
    job = ImportJob(ds, [str(files)], True, {"dark": [str(files / "darks")], "flat": [str(files / "flats")]}, True)
    p = _import(job, Rep(), Settings())
    assert p["added"] == 16 and p["duplicates"] == 0 and p["failed"] == []
    assert p["calibrated"]["used"] == 4
    off = store.create_dataset("u")
    p = _import(ImportJob(off, [str(files)]), Rep(), Settings())
    assert p["added"] == 16 and "calibrated" not in p and all(e.calibration is None for e in store.exposures(off))


# ---- the dialog ------------------------------------------------------------------------------------
from test_ui import app, modules, settle, window  # noqa: E402, F401


def test_the_step_is_optional(window, app, files, monkeypatch):  # noqa: F811
    from jbvbs.ui import datasets
    from jbvbs.ui.calibration_form import CalibrationForm

    window.navigate("datasets")
    page = window.pages["datasets"]
    sent = []
    monkeypatch.setattr(window.ctx.jobs, "submit", lambda job, label: sent.append(job))
    ds = window.ctx.store.create_dataset("t")
    window.ctx.set_dataset(ds)
    settle(app)
    monkeypatch.setattr(CalibrationForm, "exec", lambda self: (self.accept(), 1)[1])
    page.import_paths([str(files / "lights")])
    assert sent[-1].calibration == {} and sent[-1].paths == [str(files / "lights")]
    monkeypatch.setattr(CalibrationForm, "exec", lambda self: 0)
    page.import_paths([str(files / "lights")])
    assert len(sent) == 1

    form = CalibrationForm(page, datasets.FITS_FILTER)
    form.set_paths("dark", [str(files / "darks")])
    assert form.chosen == {"dark": [str(files / "darks")]}
    form.switch.setChecked(False)
    assert form.chosen == {} and not form.use
    form.try_accept()
    assert not CalibrationForm(page, datasets.FITS_FILTER).use  # remembered
    later = CalibrationForm(page, datasets.FITS_FILTER, importing=False)
    later.try_accept()
    assert later.result() == 0 and later.use  # something has to be chosen here


def test_files_imported_before_their_border_was_cut_and_again_after(store, tmp_path, monkeypatch):
    """The same files in two datasets, with and without the border: neither the prepared frames nor stored results may be shared."""
    border = [("TRIMSEC", "[9:96,1:64]")]
    for i in range(3):
        write(tmp_path / "l" / f"{i}.fits", DARK + LIGHT + i, "Light", extra=border)
        write(tmp_path / "d" / f"{i}.fits", DARK, "Dark", extra=[*border, ("SERIES", i)])
    new, old = store.create_dataset("new"), store.create_dataset("old")
    with monkeypatch.context() as earlier:
        earlier.setattr(reader, "light_area", lambda h: None)  # as it was before version 3
        bring_in(store, old, tmp_path)
    bring_in(store, new, tmp_path)
    for ds, width in ((old, W), (new, W - 8)):
        assert prepare(store, ds).used == 3
        e = lights(store, ds)[0]
        assert read_plane(e).data.shape == (H, width)
        np.testing.assert_allclose(read_plane(e).data, LIGHT[:, W - width :] + e.calibration["level"], atol=1.1)
    a, b = lights(store, old)[0], lights(store, new)[0]
    a.calibration = b.calibration = None
    assert a.content_id == b.content_id and a.pixels_id != b.pixels_id
