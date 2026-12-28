"""The thinking behind Blink, without a screen: brightness, order, memory, undo, and the pictures kept on disk.

The arrays are plain number patterns and the exposures are bookkeeping records; none of them is a picture of anything.
"""

import os

import numpy as np
import pytest
from astropy.io import fits

from jbvbs.core.errors import FitsReadError
from jbvbs.core.models import Exposure
from jbvbs.imaging import blink, products
from jbvbs.imaging.display import levels_of, render, stretch_to_u8
from jbvbs.ingest.reader import read_exposure
from jbvbs.ui import blink_run as br

H, W = 48, 64


def pattern(add=0):
    y, x = np.mgrid[:H, :W]
    return (1000 + (y * 7 + x * 3) % 50 + add).astype(np.uint16)


def saved(path, add=0, **cards):
    h = fits.Header({"IMAGETYP": "LIGHT", "EXPTIME": 60.0, "FILTER": "L"} | cards)
    fits.PrimaryHDU(pattern(add), h).writeto(path, overwrite=True)
    return path


def row(i, **changes):
    values = {"path": f"C:/none/row {i}.fit", "id": i, "content_id": f"row{i}", "width": 60, "height": 40, "image_type": "light"}
    return Exposure(**(values | changes))


# ---- one brightness for all ------------------------------------------------------------------------
@pytest.mark.parametrize("colour", [False, True])
def test_the_reference_looks_as_before_and_a_brighter_exposure_comes_out_brighter(colour):
    data = pattern().astype(np.float32)
    data = np.stack([data, 2 * data, 3 * data]) if colour else data
    alone = stretch_to_u8(data, None, 100).data
    linear = np.moveaxis(data, 0, -1) if colour else data
    levels = levels_of(linear)
    np.testing.assert_array_equal(stretch_to_u8(data, None, 100, levels=levels).data, alone)
    np.testing.assert_array_equal(render(linear, levels), alone)
    brighter = stretch_to_u8(data + 10, None, 100, levels=levels).data
    assert (brighter >= alone).all() and brighter.mean() > alone.mean() + 5
    if colour:
        assert (brighter.mean(axis=(0, 1)) > alone.mean(axis=(0, 1))).all()
    # by itself the same change is evened out, which is why black and white alone are not enough
    np.testing.assert_allclose(stretch_to_u8(data + 10, None, 100).data, alone, atol=1)


def test_levels_of_another_kind_are_refused():
    with pytest.raises(ValueError):
        render(pattern().astype(np.float32), levels_of(np.dstack([pattern()] * 3).astype(np.float32)))


# ---- pictures kept on disk ---------------------------------------------------------------------------
@pytest.mark.parametrize("bayer", [None, "RGGB"])
def test_a_kept_picture_gives_the_same_view_with_any_levels(bayer):
    raw = pattern()
    kept = blink.unpack(blink.pack(blink.reduce(raw, bayer)))
    own = stretch_to_u8(raw, bayer, blink.MAX_SIDE).data
    assert kept.raw_shape == raw.shape
    assert np.abs(kept.picture().astype(int) - own.astype(int)).max() <= 2  # of 255: cannot be seen, and nothing is measured on it
    other = blink.reduce(raw + 10, bayer).picture(kept.levels)
    assert other.mean() > own.mean() + 5


def test_missing_pixels_and_an_even_picture_are_handled():
    raw = pattern().astype(np.float32)
    raw[3, 4] = np.nan
    r = blink.reduce(raw, None)
    assert r.codes[3, 4] == 0 and np.isnan(r.values(0)[0])
    even = blink.reduce(np.full((H, W), 7, np.uint16), None)
    assert np.unique(even.picture()).size == 1


def test_the_library_keeps_pictures_and_notices_another_file(tmp_path, monkeypatch):
    path = saved(tmp_path / "a.fits")
    e = read_exposure(path)
    before = path.read_bytes()
    lib = blink.PictureLibrary(tmp_path / "cache", 1.0)
    assert not lib.has(e)
    first = lib.get(e)
    assert lib.has(e) and path.read_bytes() == before
    from jbvbs.ingest import reader

    monkeypatch.setattr(reader, "read_raw", lambda _e: pytest.fail("the exposure was read again"))
    np.testing.assert_array_equal(lib.get(e).codes, first.codes)
    now = os.stat(path)
    os.utime(path, ns=(now.st_atime_ns, now.st_mtime_ns + 10**9))
    assert not lib.has(e)
    assert lib.get(e, lambda: False) is None  # no longer wanted: nothing is read
    path.unlink()
    with pytest.raises(FitsReadError, match="no longer at its place"):
        lib.get(e)


def test_the_name_holds_everything_the_picture_depends_on():
    e = row(1)
    names = {blink.picture_name(*a) for a in ((e, 1, 1), (e, 2, 1), (e, 1, 2), (e, 1, 1, 500), (row(2), 1, 1), (row(1, bayer_pattern="RGGB"), 1, 1))}
    assert len(names) == 6 and blink.picture_name(e, 1, 1) == blink.picture_name(row(1), 1, 1)


# ---- which exposures, in what order --------------------------------------------------------------------
def test_order_is_by_time_with_undated_last():
    rows = [row(1), row(2, date_obs="2024-01-02T03:00:00", jd_utc_mid=30.0), row(3, date_obs="2024-01-02T01:00:00", jd_utc_mid=10.0), row(4, path="C:/none/a.fit")]
    assert [e.id for e in br.in_order(rows)] == [3, 2, 4, 1]


def test_a_run_holds_lights_of_one_size_and_can_be_narrowed():
    rows = [row(1, filter="R", session_id=1), row(2, filter="G", session_id=1), row(3, filter="R", session_id=2),
            row(4, width=30, filter="R"), row(5, image_type="dark"), row(6, is_stack=True)]  # fmt: skip
    run = br.make_run(rows, br.Choice())
    assert {e.id for e in run.exposures} == {1, 2, 3} and run.size == (60, 40) and run.left_out == 2
    assert run.sizes == [((60, 40), 3), ((30, 40), 1)]
    assert [e.id for e in br.make_run(rows, br.Choice(size=(30, 40))).exposures] == [4]
    assert {e.id for e in br.make_run(rows, br.Choice(session=1, filter="R")).exposures} == {1}
    assert {e.id for e in br.make_run(rows, br.Choice(ids=frozenset({2, 5}))).exposures} == {2, 5}
    assert br.make_run([], br.Choice()).exposures == []


def test_each_kind_has_its_own_reference_with_middling_sky():
    assert br.setup(row(1, filter="R", exposure_s=60.0)) == br.setup(row(2, filter="r", exposure_s=60.01))
    assert br.what_differs([row(1, filter="R", exposure_s=60.0), row(2, filter="G", exposure_s=30.0)]) == ["filter", "exposure time"]
    assert br.middle({1: 900.0, 2: 100.0, 3: 200.0}) == 3 and br.middle({}) is None
    rows = [row(i, excluded=i == 3) for i in range(1, 12)]
    assert br.reference_sample(rows, {i: float(i) for i in range(1, 12)}) == (6, [])
    chosen, sample = br.reference_sample(rows, {})
    assert chosen is None and len(sample) == br.SAMPLE and 3 not in [e.id for e in sample]
    assert [e.id for e in br.reference_sample([row(1, excluded=True)], {})[1]] == [1]


def test_looping_back_and_forth_and_skipping():
    every, some = [True] * 4, [True, False, True, False]
    assert br.advance(3, 1, every, False) == (0, 1) and br.advance(2, 1, some, False) == (0, 1)
    assert br.advance(3, 1, every, True) == (2, -1) and br.advance(0, -1, every, True) == (1, 1)
    assert br.advance(2, 1, some, True) == (0, -1)
    assert br.advance(0, 1, [True], False) is None and br.advance(0, 1, [True, False], True) is None
    assert br.neighbour(3, 1, every) is None and br.neighbour(0, 1, some) == 2


def test_what_is_needed_soonest_comes_first():
    assert br.ranking(2, 1, [True] * 5, False) == [2, 3, 4, 0, 1]
    assert br.ranking(2, -1, [True] * 5, True) == [2, 1, 0, 3, 4]
    assert br.ranking(0, 1, [True, False, True], False) == [0, 2, 1]
    assert br.ranking(0, 1, [], False) == []


# ---- memory ----------------------------------------------------------------------------------------------
def test_memory_stays_within_the_budget_and_the_furthest_go_first():
    shelf, order = br.Shelf(), [2, 3, 4, 0, 1]
    for k in range(5):
        shelf.put(k, k, 10)
    assert shelf.trim(30, order) == [1, 0] and shelf.size == 30
    assert shelf.next_missing(30, order, lambda _k: False) is None
    assert shelf.next_missing(40, order, lambda _k: False) == 0
    assert shelf.next_missing(40, order, {0}.__contains__) == 1
    shelf.trim(0, order)
    assert 2 in shelf and 3 in shelf and len(shelf) == br.KEEP_AT_LEAST


def test_the_budget_follows_the_free_memory():
    gb = 1024**3
    assert br.memory_budget(2 * gb, 0, gb) == gb // 2
    assert br.memory_budget(0, 0, gb) == br.LEAST and br.memory_budget(64 * gb, 0, gb) == br.MOST


# ---- undo --------------------------------------------------------------------------------------------------
def test_undo_gives_back_state_and_reason():
    a, b = row(1), row(2, excluded=True, exclude_reason="Trail")
    changes = br.Changes()
    changes.record([a, b])
    states = changes.undo()
    assert states == {1: br.State(False), 2: br.State(True, "Trail")} and changes.undo() == {}
    assert br.by_state({1: br.State(True, "x"), 2: br.State(False), 3: br.State(True, "x")}) == [(br.State(True, "x"), [1, 3]), (br.State(False), [2])]


# ---- a saved alignment ------------------------------------------------------------------------------------
def test_an_alignment_is_put_into_stored_pixels():
    # Two raw pixels per plane pixel; plane x' = x + 3, y' = y - 1 is raw x' = x + 6, y' = y - 2.
    shift = np.array([[1.0, 0, 3], [0, 1, -1], [0, 0, 1]])
    np.testing.assert_allclose(products.raw_transform(shift, 2), [[1, 0, 6], [0, 1, -2], [0, 0, 1]])
    # Half a turn about plane (0, 0), whose centre is raw (0.5, 0.5): raw (0.5, 0.5) stays, raw (2, 3) goes to (-1, -2).
    turned = products.raw_transform(np.diag([-1.0, -1, 1]), 2)
    np.testing.assert_allclose(turned @ [0.5, 0.5, 1], [0.5, 0.5, 1])
    np.testing.assert_allclose(turned @ [2, 3, 1], [-1, -2, 1])


def test_only_a_saved_alignment_is_used(tmp_path):
    rows = [row(1), row(2), row(3)]
    assert products.saved_alignment(tmp_path, 1.0, rows, {1, 2, 3}) == {}
    cache = products.DiskCache(tmp_path, 1.0)
    shift = np.array([[1.0, 0, 5], [0, 1, 0], [0, 0, 1]])
    name = products._registration_name(rows[0], products.default_plane(rows[0]))
    cache.save_arrays(cache.path("registration", name), {
        "ids": np.array(["row2", "row3"]), "transforms": np.array([shift, np.full((3, 3), np.nan)]), "rms": np.zeros(2),
        "matches": np.zeros(2, np.int64), "errors": np.array(["", "too few"]),
    })  # fmt: skip
    found = products.saved_alignment(tmp_path, 1.0, rows, {1, 2, 3})
    assert set(found) == {1, 2}
    np.testing.assert_allclose(found[1], np.eye(3))
    np.testing.assert_allclose(found[2], shift)
