"""The Blink page, run without a screen. The files hold plain number patterns, not pictures of anything."""

import numpy as np
import pytest
from astropy.io import fits
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel
from test_ui import app, discard, filled, modules, rows, settle, window  # noqa: F401

from jbvbs.imaging import blink
from jbvbs.ingest.reader import read_exposure
from jbvbs.ui import blink_run as br

H, W = 48, 64


def made(tmp_path, n=5, size=(H, W), start=0, **cards):
    """Exposure i has its own stored level, so a picture shown under a wrong name cannot go unnoticed."""
    y, x = np.mgrid[: size[0], : size[1]]
    out = []
    for i in range(start, start + n):
        values = {"IMAGETYP": "LIGHT", "EXPTIME": 60.0, "FILTER": "L", "DATE-OBS": f"2024-01-02T03:{i:02d}:00"} | cards
        path = tmp_path / f"pattern {i:02d}.fits"
        fits.PrimaryHDU((1000 + 20 * i + (y * 7 + x * 3) % 50).astype(np.uint16), fits.Header(values)).writeto(path)
        out.append(read_exposure(path))
    return out


def opened(window, app, exposures, wait=True):  # noqa: F811
    store = window.ctx.store
    ds = store.create_dataset("Number patterns")
    store.add_exposures(ds, exposures)
    window.ctx.data_changed.emit()
    window.ctx.set_dataset(ds)
    window.navigate("blink")
    page = window.pages["blink"]
    if wait:
        settle(app, lambda: ready(page))
    return page


def ready(page):
    return bool(page.run.exposures) and not page._busy and all(e.id in page.shelf or e.id in page.problems for e in page.run.exposures)


def own_picture(page):
    """What the present exposure must look like, worked out from its own file."""
    e = page.current
    levels = page.references[br.setup(e)].levels if page.options.same else None
    return blink.reduce(blink_raw(e), e.bayer_pattern).picture(levels)


def blink_raw(e):
    return fits.getdata(e.path)


def is_right(page):
    np.testing.assert_array_equal(page.shelf.get(page.current.id).data, own_picture(page))
    assert page.shown_id == page.current.id and page.canvas._name == page.current.name


def press(page, key, modifier=Qt.KeyboardModifier.NoModifier):
    QTest.keyClick(page.window().focusWidget() or page, key, modifier)


def test_every_exposure_is_shown_with_its_own_picture_and_one_brightness(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path))
    assert [e.name for e in page.run.exposures] == [f"pattern {i:02d}.fits" for i in range(5)]
    assert {r.exposure_id for r in page.references.values()} == {page.run.exposures[2].id}  # middling sky
    means = []
    for i in range(5):
        page._jump(i)
        is_right(page)
        means.append(page.shelf.get(page.current.id).data.mean())
    assert means == sorted(means) and means[-1] > means[0] + 10
    page.options.mode.setCurrentIndex(1)
    settle(app, lambda: ready(page))
    is_right(page)
    alone = [page.shelf.get(e.id).data.mean() for e in page.run.exposures]
    assert max(alone) - min(alone) < 2
    page.options.mode.setCurrentIndex(0)
    page._jump(0)
    page._use_as_reference()
    settle(app, lambda: ready(page))
    is_right(page)
    assert next(iter(page.references.values())).exposure_id == page.current.id and "reference" in page.canvas.readout.text()


def test_steps_keep_zoom_and_stop_at_the_ends(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path))
    page.scene.set_zoom(20)
    page.scene.centerOn(20, 15)
    app.processEvents()
    before, middle = page.scene.zoom(), page.scene.mapToScene(page.scene.viewport().rect().center())
    page.step(1)
    after = page.scene.mapToScene(page.scene.viewport().rect().center())
    assert page.scene.zoom() == pytest.approx(before) and abs(after.x() - middle.x()) + abs(after.y() - middle.y()) < 0.2
    page._end(1)
    page.step(1)
    assert page.index == 4


def test_paused_and_zoomed_in_shows_the_stored_pixels(window, app, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(blink, "MAX_SIDE", 16)
    monkeypatch.setattr(blink.PictureLibrary.get.__globals__["reduce"], "__defaults__", (16,))
    page = opened(window, app, made(tmp_path))
    assert page.shelf.get(page.current.id).scale > 1
    page.scene.set_zoom(8)
    settle(app, lambda: page.scene.has_stored_pixels)
    page.step(1)
    assert not page.scene.has_stored_pixels  # never the pixels of the one before
    settle(app, lambda: page.scene.has_stored_pixels)
    np.testing.assert_array_equal(page.scene._raw, blink_raw(page.current))


def test_playback_loops_goes_back_and_waits_for_pictures(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path, 3))
    page.transport.speed.setCurrentIndex(len(br.SPEEDS) - 1)
    seen = []
    page.play()
    settle(app, lambda: seen.append(page.index) is None and len([1 for a, b in zip(seen, seen[1:], strict=False) if a != b]) >= 5)
    assert page.playing and set(seen) == {0, 1, 2}
    page.pause()
    page._go(0)
    gone = page.run.exposures[1]
    page.play()
    page.shelf._items.pop(gone.id)
    page._active = False  # nothing is prepared
    page._tick()
    assert page.waiting and page.index == 0 and page.shown_id == page.run.exposures[0].id  # its own name and picture stay
    assert "aiting" in page.transport.progress.text()
    page._active = True
    page._kick()
    settle(app, lambda: not page.waiting)
    page.pause()
    is_right(page)


def test_skipping_excluded_also_counts_for_steps(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path))
    page._change_ids([page.run.exposures[1].id, page.run.exposures[2].id], True, None)
    page._go(0)
    page.step(1)
    assert page.index == 1
    page._go(0)
    page.options.skip.setChecked(True)
    page.step(1)
    assert page.index == 3


def test_leaving_out_and_undo_reach_the_other_pages(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path))
    ds, store = window.ctx.dataset_id, window.ctx.store
    store.set_excluded([page.run.exposures[1].id], True, "Trail")  # as on an earlier day
    window.ctx.data_changed.emit()
    settle(app, lambda: ready(page) and page.run.exposures[1].excluded)
    told = []
    window.ctx.data_changed.connect(lambda: told.append(1))
    page._jump(1)
    assert any("Trail" in t.text() for t in page.canvas.excluded.findChildren(QLabel)) and not page.canvas.excluded.isHidden()
    page.toggle_excluded()
    assert not store.exposures(ds)[1].excluded and told and page.canvas.excluded.isHidden()
    page.undo()
    e = store.exposures(ds)[1]
    assert e.excluded and e.exclude_reason == "Trail"
    page._jump(3)
    page.toggle_excluded()
    assert page.canvas.why.isVisible()
    page.canvas.reason_chosen.emit(page.canvas.why_ids, "Clouds")
    assert store.exposures(ds)[3].exclude_reason == "Clouds"
    settle(app)
    window.navigate("datasets")
    settle(app)
    assert {e.name for e in window.pages["datasets"].model.rows if e.excluded} == {"pattern 01.fits", "pattern 03.fits"}
    page.undo()  # the visit is over
    assert store.exposures(ds)[3].excluded
    assert all((tmp_path / f"pattern {i:02d}.fits").is_file() for i in range(5))


def test_excluding_pauses_at_that_picture_and_drops_none(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path))
    page.play()
    held, shown = len(page.shelf), page.current.id
    page.toggle_excluded()
    page.canvas.reason_chosen.emit(page.canvas.why_ids, "Clouds")
    settle(app)
    assert not page.playing and page.current.id == shown and len(page.shelf) == held
    page.pause()


def test_several_rows_change_together(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path))
    table = page.listing.table
    table.selectAll()
    assert page.listing.several.isVisible()
    page.listing._change(True, "Out of focus")
    assert all(e.excluded and e.exclude_reason == "Out of focus" for e in window.ctx.store.exposures(window.ctx.dataset_id))
    page.undo()
    assert not any(e.excluded for e in window.ctx.store.exposures(window.ctx.dataset_id))


def test_ticking_a_row(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path))
    m = page.listing.model
    assert m.data(m.index(2, 0), Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked
    m.setData(m.index(2, 0), Qt.CheckState.Unchecked.value, Qt.ItemDataRole.CheckStateRole)
    assert window.ctx.store.exposures(window.ctx.dataset_id)[2].excluded and page.index == 0


def test_a_missing_and_an_unreadable_file_are_marked_and_skipped(window, app, tmp_path):  # noqa: F811
    exposures = made(tmp_path)
    (tmp_path / "pattern 01.fits").unlink()
    (tmp_path / "pattern 02.fits").write_bytes(b"not an exposure")
    page = opened(window, app, exposures)
    bad = [e.id for e in page.run.exposures[1:3]]
    assert set(page.problems) == set(bad) and "no longer at its place" in page.problems[bad[0]]
    assert not page.listing.table.isColumnHidden(3)
    page.step(1)
    assert page.index == 3
    is_right(page)
    page._jump(1)
    assert page.shown_id is None and page.current.id == bad[0]
    page.play()
    page._tick()
    assert page.index == 3
    page.pause()


def test_nothing_readable_at_all(window, app):  # noqa: F811
    filled(window, app, 3, width=W, height=H)
    window.navigate("blink")
    page = window.pages["blink"]
    settle(app, lambda: len(page.problems) == 3 and not page._busy)
    page.play()
    assert not page.playing and page.shown_id is None


def test_a_late_result_never_lands_on_another_exposure(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path), wait=False)
    settle(app, lambda: ready(page))
    late = page.run.exposures[0]
    picture = page.shelf.get(late.id)
    page._jump(3)
    shown = page.shown_id
    from jbvbs.ui.blink import Prepared

    page._arrived(Prepared(late.id, picture))
    assert page.shown_id == shown == page.run.exposures[3].id
    # another dataset while the first is still being prepared
    page._restretch()
    (tmp_path / "b").mkdir()
    ds = window.ctx.store.create_dataset("Second")
    window.ctx.store.add_exposures(ds, made(tmp_path / "b", 2, start=30))
    window.ctx.data_changed.emit()
    window.ctx.set_dataset(ds)
    settle(app, lambda: ready(page) and len(page.run.exposures) == 2)
    assert {e.id for e in page.run.exposures} == set(page.shelf._items)
    is_right(page)


def test_playback_stops_when_hidden_or_the_dataset_changes(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path))
    page.play()
    window.navigate("datasets")
    assert not page.playing and not page._timer.isActive() and len(page.shelf) == 0
    settle(app)
    window.navigate("blink")
    settle(app, lambda: ready(page))
    is_right(page)
    page.play()
    assert page.playing
    window.ctx.set_dataset(window.ctx.store.create_dataset("Empty"))
    assert not page.playing
    settle(app)
    assert page.is_empty


def test_a_single_exposure(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path, 1))
    is_right(page)
    page.play()
    page.step(1)
    assert not page.playing and page.index == 0 and not page.transport.play.isEnabled()


def test_only_darks_are_shown_on_request(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path, 2, IMAGETYP="DARK"), wait=False)
    settle(app)
    assert page.is_empty and "No light exposures" in page.empty_title
    page.options.others.setChecked(True)
    settle(app, lambda: ready(page))
    assert not page.is_empty and len(page.run.exposures) == 2


def test_image_sizes_are_never_mixed(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path, 3) + made(tmp_path, 2, (30, 40), start=10))
    assert len(page.run.exposures) == 3 and page.banner.isVisible() and page.listing.sizes.isVisible()
    page._choose_size((40, 30))
    settle(app, lambda: ready(page))
    assert len(page.run.exposures) == 2
    is_right(page)


def test_other_filters_have_their_own_reference(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path, 3) + made(tmp_path, 3, start=10, FILTER="Ha"))
    assert len(page.references) == 2 and "own reference" in page.options.kinds.text()
    assert page.banner.isVisible()


def test_the_chosen_ones_come_from_datasets(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path))
    ids = [page.run.exposures[i].id for i in (1, 4)]
    window.navigate("datasets")
    window.navigate("blink", exposure_ids=ids)
    settle(app, lambda: ready(page))
    assert [e.id for e in page.run.exposures] == ids
    page._show_all()
    assert len(page.run.exposures) == 5


def test_keys(window, app, tmp_path):  # noqa: F811
    page = opened(window, app, made(tmp_path, 5, (700, 1000)))
    window.activateWindow()
    page.scene.setFocus()
    app.processEvents()
    press(page, Qt.Key.Key_Right)
    assert page.index == 1
    press(page, Qt.Key.Key_End)
    assert page.index == 4
    press(page, Qt.Key.Key_Home)
    assert page.index == 0
    press(page, Qt.Key.Key_X)
    assert page.current.excluded
    press(page, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert not page.current.excluded
    speed = page.transport.per_second
    press(page, Qt.Key.Key_Up)
    assert page.transport.per_second > speed
    press(page, Qt.Key.Key_Down)
    press(page, Qt.Key.Key_1)
    assert page.scene.zoom() == pytest.approx(1)
    press(page, Qt.Key.Key_F)
    assert page.scene.fitted
    press(page, Qt.Key.Key_Space)
    assert page.playing
    press(page, Qt.Key.Key_Space)
    assert not page.playing


def test_lining_up_needs_a_saved_alignment(window, app, tmp_path):  # noqa: F811
    from jbvbs.core import paths
    from jbvbs.imaging import products

    exposures = made(tmp_path)
    page = opened(window, app, exposures)
    page.panel.open("options")
    settle(app, lambda: page.aligned is not None)
    assert not page.options.line_up.isEnabled() and "no alignment" in page.options.line_note.text()
    first, second = page.run.exposures[:2]
    cache = products.DiskCache(paths.cache_dir(), 1.0)
    name = products._registration_name(first, products.default_plane(first))
    cache.save_arrays(cache.path("registration", name), {
        "ids": np.array([second.content_id]), "transforms": np.array([[[1.0, 0, 5], [0, 1, -2], [0, 0, 1]]]), "rms": np.zeros(1),
        "matches": np.zeros(1, np.int64), "errors": np.array([""]),
    })  # fmt: skip
    page._forget_alignment()
    page._look_for_alignment()
    settle(app, lambda: page.aligned is not None)
    assert page.options.line_up.isEnabled() and "2 of 5" in page.options.line_note.text()
    page.options.line_up.setChecked(True)
    page._jump(1)
    assert page.canvas.not_lined.isHidden()
    page._jump(2)
    assert page.canvas.not_lined.isVisible()
    page.options.line_up.setChecked(False)
    assert page.canvas.not_lined.isHidden()


@pytest.mark.parametrize("size", [(1366, 768), (860, 480)])
def test_the_page_fits_and_a_long_name_keeps_its_end_and_time(window, app, tmp_path, size):  # noqa: F811
    exposures = made(tmp_path, 2)
    for i, e in enumerate(exposures):
        e.path = str(tmp_path / f"{'a long name ' * 9}{i:04d}.fits")
        (tmp_path / f"pattern {i:02d}.fits").rename(e.path)
    page = opened(window, app, exposures)
    window.resize(*size)
    settle(app)
    assert page.minimumSizeHint().width() <= page.width()
    text = page.canvas.readout.text()
    assert "03:00:00" in text and text.split("   ")[0].endswith("s") and "\u2026" in text
    page.panel.open("options")
    settle(app)
    assert page.canvas.readout.geometry().right() <= page.canvas.width()
