"""Interface tests, run without a screen.

Rows used here are bookkeeping records named "test bookkeeping row": index entries without any image,
measurement or detection behind them. The integer arrays only check where pixels are drawn.
"""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QRectF, Qt
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from jbvbs.core import paths, settings
from jbvbs.core.models import Exposure, Measurement
from jbvbs.engines.base import Param
from jbvbs.ui import background, engine_info, icons, registry, theme
from jbvbs.ui import exposure_model as em
from jbvbs.ui import format as fmt
from jbvbs.ui.engine_info import EngineInfo
from jbvbs.ui.jobs import JobManager
from jbvbs.ui.params import ParamForm, decimals_for
from jbvbs.ui.settings_page import clear_folder, parse_site
from jbvbs.ui.viewer import Loaded, sky_function
from jbvbs.ui.viewer_scene import ImageScene, Mark, close_up, pixel_at, shape_path
from jbvbs.ui.window import MainWindow
from jbvbs.worker.jobs import AnalysisJob, EventKind, ImportJob, JobEvent


@pytest.fixture(scope="session")
def app():
    a = QApplication.instance() or QApplication([])
    theme.apply(a)
    return a


def settle(app, until=lambda: True, seconds=10.0):
    """Let background tasks finish and their results arrive."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        background.pool().waitForDone(50)
        app.processEvents()
        if background.pool().activeThreadCount() == 0 and until():
            app.processEvents()
            return
    raise AssertionError("the interface did not settle in time")


def discard(app, w):
    """Close a window and really delete it: processEvents alone leaves deleteLater undone, and every leftover widget
    makes the next change of theme slower."""
    w.ctx.jobs.shutdown()
    w.close()
    settle(app)
    w.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture
def modules(monkeypatch):
    """Descriptions only, so no numerical library is imported and nothing can be run."""
    infos = [
        EngineInfo(
            "forensics", "Test module", "0", "Test text", "Test text", 1, (Param("n", "N", 3, "Test", 1, 9),)
        ),
        EngineInfo("transit", "Transit", error="This module could not be loaded: test reason"),
    ]
    monkeypatch.setattr(engine_info, "load", lambda: infos)
    return infos


@pytest.fixture
def window(app, store, modules):
    w = MainWindow(store, settings.load())
    w.resize(1366, 768)
    w.show()
    settle(app)
    yield w
    discard(app, w)


def rows(n, **changes):
    out = []
    for i in range(n):
        e = Exposure(path=f"C:/none/test bookkeeping row {i:05d}.fit", content_id=f"row{i}")
        for k, v in changes.items():
            setattr(e, k, v(i) if callable(v) else v)
        out.append(e)
    return out


def filled(window, app, n=6, **changes):
    ds = window.ctx.store.create_dataset("Test bookkeeping rows")
    window.ctx.store.add_exposures(ds, rows(n, **changes))
    window.ctx.data_changed.emit()
    window.ctx.set_dataset(ds)
    settle(app)
    return ds


# ---- window and pages --------------------------------------------------------------------------
def test_window_builds_with_an_empty_store(window):
    assert window.current_key == registry.HOME
    assert not window.dataset_box.isVisible()


@pytest.mark.parametrize("key", [p.key for p in registry.PAGES])
def test_every_page_builds_refreshes_and_explains_an_empty_store(window, app, key):
    window.navigate(key)
    settle(app)
    page = window.pages[key]
    page.refresh()
    settle(app)
    assert window.stack.currentWidget() is page
    if key in ("dashboard", "datasets", "viewer"):
        assert page.is_empty and page.empty_title == "No exposures yet"
    if key == "analysis":
        assert not page.combined.run_button.isEnabled()
        assert "No exposures yet" in page.combined.reason.text()


@pytest.mark.parametrize("size", [(1366, 768), (911, 512), (860, 480)])
def test_pages_fit_small_and_scaled_screens(window, app, size):
    filled(window, app)
    for p in registry.PAGES:
        window.navigate(p.key)
        window.resize(*size)
        settle(app)
        assert p.key in window.pages
        assert (window.width(), window.height()) == size, p.key


def test_registry_is_consistent():
    keys = [p.key for p in registry.PAGES]
    assert len(set(keys)) == len(keys)
    for p in registry.PAGES:
        assert p.icon in icons.names()
        assert registry.load(p).__name__ == p.target.split(":")[1]


def test_navigation_history_and_unknown_pages(window, app):
    window.navigate("datasets")
    window.ctx.navigate("settings")
    assert window.current_key == "settings"
    window.navigate("no such page")
    assert window.current_key == "settings"
    window.go_back()
    assert window.current_key == "datasets"


def test_links_to_unregistered_pages_are_hidden(window, app, monkeypatch):
    monkeypatch.setattr(registry, "PAGES", tuple(p for p in registry.PAGES if p.key != "candidates"))
    filled(window, app)
    window.navigate("viewer")
    settle(app)
    assert not window.ctx.has_page("candidates")
    table = window.pages.get("analysis")
    window.navigate("analysis")
    settle(app)
    table = window.pages["analysis"].combined.table
    assert table._page.isHidden() and not table._image.isHidden()


def test_a_broken_page_is_reported_without_closing(window, monkeypatch):
    def fail(_entry):
        raise RuntimeError("test failure")

    monkeypatch.setattr(registry, "load", fail)
    window.navigate("settings")
    assert "could not be opened" in window._broken.title_text
    window.navigate("home")
    assert window.stack.currentWidget() is window.pages["home"]


# ---- datasets ----------------------------------------------------------------------------------
def test_dataset_page_lists_rows_and_opens_one(window, app):
    filled(window, app, 6)
    window.navigate("datasets")
    settle(app)
    page = window.pages["datasets"]
    assert page.model.rowCount() == 6 and not page.is_empty
    wanted = page.model.rows[4].id
    page.activate(exposure_id=wanted)
    settle(app)
    assert [e.id for e in page.selected()] == [wanted]
    page.panel.open("exposure")
    settle(app)
    assert page.details.name.text() == "test bookkeeping row 00004.fit"
    assert "not at this location" in "\n".join(w.text() for w in page.details.missing_file.findChildren(QLabel))


def test_excluding_updates_the_table_and_keeps_the_selection(window, app):
    filled(window, app, 4)
    window.navigate("datasets")
    settle(app)
    page = window.pages["datasets"]
    page.table.selectRow(2)
    chosen = page.selected()[0].id
    window.ctx.store.set_excluded([chosen], True, "test reason")
    window.ctx.data_changed.emit()
    settle(app)
    assert [e.id for e in page.selected()] == [chosen]
    assert page.selected()[0].exclude_reason == "test reason"
    assert not page._restore.isHidden() and page._exclude.isHidden()


def test_removing_the_chosen_dataset_leaves_a_valid_choice(window, app):
    ds = filled(window, app)
    window.ctx.store.delete_dataset(ds)
    window.ctx.data_changed.emit()
    settle(app)
    assert window.ctx.dataset_id is None


# ---- exposure table ----------------------------------------------------------------------------
def model_with(items):
    m = em.ExposureModel()
    m.set_exposures(items, {1: "First", 2: "Second"})
    return m


def names_of(m):
    return [int(e.name[21:26]) for e in m.rows]


def test_sorting_keeps_missing_values_last_in_both_directions(app):
    m = model_with(rows(4, exposure_s=lambda i: [3.0, None, 1.0, 2.0][i]))
    column = em.AT["exposure"]
    m.sort(column, Qt.SortOrder.AscendingOrder)
    assert names_of(m) == [2, 3, 0, 1]
    m.sort(column, Qt.SortOrder.DescendingOrder)
    assert names_of(m) == [0, 3, 2, 1]
    assert m.data(m.index(3, column)) == "Not recorded"


def test_filtering_by_text_state_and_session(app):
    items = rows(6, filter=lambda i: "Ha" if i % 2 else None, session_id=lambda i: 1 if i < 3 else 2)
    items[5].excluded = True
    m = model_with(items)
    m.set_filter("ha")
    assert sorted(names_of(m)) == [1, 3, 5]
    m.set_filter("HA", "excluded")
    assert names_of(m) == [5]
    m.set_filter("", "all", 2)
    assert sorted(names_of(m)) == [3, 4, 5]
    m.set_filter("nothing matches")
    assert m.rowCount() == 0 and m.total == 6


def test_thousands_of_rows_stay_quick(app):
    m = model_with(rows(5000, exposure_s=lambda i: float(i % 7)))
    start = time.perf_counter()
    m.sort(2)
    m.set_filter("row 0", "included")
    assert m.rowCount() == 5000
    assert time.perf_counter() - start < 2.0


# ---- viewer geometry ---------------------------------------------------------------------------
def test_pixel_under_the_cursor_uses_centres_on_integers():
    assert pixel_at(-0.49, 0.49, (4, 6)) == (0, 0)
    assert pixel_at(0.51, 3.49, (4, 6)) == (1, 3)
    assert pixel_at(5.49, 0, (4, 6)) == (5, 0)
    assert pixel_at(-0.51, 0, (4, 6)) is None and pixel_at(0, 3.51, (4, 6)) is None


@pytest.mark.parametrize("bayer,max_side", [(None, 100), (None, 16), ("RGGB", 100), ("RGGB", 16)])
def test_image_covers_exactly_its_raw_pixels(app, bayer, max_side):
    display = pytest.importorskip("jbvbs.imaging.display")
    raw = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
    scene = ImageScene()
    shown = display.stretch_to_u8(raw, bayer, max_side)
    scene.set_image(raw, bayer, shown, keep_view=False)
    area = scene.overview.mapRectToParent(QRectF(0, 0, scene.overview.width(), scene.overview.height()))
    k = int(shown.scale)  # the reduced picture leaves out an incomplete block at the far edges
    assert (area.left(), area.top()) == (-0.5, -0.5)
    assert (area.right(), area.bottom()) == (48 // k * k - 0.5, 32 // k * k - 0.5)
    # A display pixel's centre lands where the display module says it lies in the file.
    p = scene.overview.mapToParent(1.5, 2.5)
    assert (p.x(), p.y()) == shown.to_raw(1, 2)
    assert scene.box.state["yInverted"]  # row 0 at the top
    if shown.scale > 1:
        scene.look_at(10, 7, span=6)
        scene._update_detail()
        x0, y0, _, _ = scene._detail_box
        corner = scene.detail.mapToParent(0, 0)
        assert (corner.x(), corner.y()) == (x0 - 0.5, y0 - 0.5)
        centre = scene.detail.mapToParent(10 - x0 + 0.5, 7 - y0 + 0.5)
        assert (centre.x(), centre.y()) == (10, 7)
    scene.close()


def test_close_up_uses_the_curve_of_each_colour_at_any_corner():
    raw = np.zeros((6, 6), dtype=np.uint16)
    curves = [(np.array([0.0, 1.0]), np.array([v, v])) for v in (10.0, 20.0, 30.0)]
    whole = close_up(raw, "RGGB", curves, (0, 0, 6, 6))
    assert whole[:2, :2].tolist() == [[10, 20], [20, 30]]
    assert (close_up(raw, "RGGB", curves, (1, 3, 5, 6)) == whole[3:6, 1:5]).all()


def test_color_close_up_is_the_same_at_any_corner():
    raw = np.arange(48, dtype=np.uint16).reshape(6, 8)
    curves = [(np.array([0.0, 47.0]), np.array([0.0, 47.0]))] * 3
    whole = close_up(raw, "RGGB", curves, (0, 0, 8, 6), color=True)
    assert whole.shape == (6, 8, 3)
    assert (close_up(raw, "RGGB", curves, (1, 3, 5, 6), color=True) == whole[3:6, 1:5]).all()
    assert close_up(raw, None, curves[:1], (0, 0, 8, 6), color=True).ndim == 2  # a mono camera has no colour


def test_color_option_is_remembered_and_changes_no_value(window, app):
    display = pytest.importorskip("jbvbs.imaging.display")
    filled(window, app, 1)
    window.navigate("viewer")
    settle(app)
    page = window.pages["viewer"]
    raw = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
    e = Exposure(path="C:/none/test bookkeeping row.fit", bayer_pattern="RGGB", width=48, height=32)
    page._image_ready(Loaded(e, raw.copy(), display.stretch_to_u8(raw, "RGGB", 16), None), keep_view=False)
    page.scene.look_at(10, 7, span=6)
    page.scene._update_detail()
    assert page.scene.detail.image.ndim == 2 and not page.adjust.color.isChecked()
    page.adjust.color.setChecked(True)
    assert page.scene.detail.image.ndim == 3 and "neighbouring" in page.readout.note.text()
    assert settings.load().color_close_ups and np.array_equal(page.loaded.raw, raw)
    page.adjust.color.setChecked(False)
    assert page.scene.detail.image.ndim == 2 and not settings.load().color_close_ups


def test_overlay_outlines_are_in_raw_pixels():
    box = shape_path(10, 20, {"type": "box", "w": 4, "h": 6}).boundingRect()
    assert (box.left(), box.top(), box.right(), box.bottom()) == (8, 17, 12, 23)
    line = shape_path(
        None, None, {"type": "line", "x1": 0, "y1": 5, "x2": 10, "y2": 5, "width": 2}
    ).boundingRect()
    assert (line.left(), line.top(), line.right(), line.bottom()) == (-4, 1, 14, 9)
    assert shape_path(None, None, {"type": "circle", "r": 3}).isEmpty()


def test_readout_shows_the_stored_value_of_the_pixel(window, app):
    display = pytest.importorskip("jbvbs.imaging.display")
    filled(window, app, 1)
    window.navigate("viewer")
    settle(app)
    page = window.pages["viewer"]
    raw = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)  # each value names its own position
    e = Exposure(path="C:/none/test bookkeeping row.fit", bayer_pattern="RGGB", width=48, height=32)
    page._image_ready(Loaded(e, raw, display.stretch_to_u8(raw, "RGGB", 16), None), keep_view=False)
    page._show_readout((9.6, 6.6))
    assert page.readout.text() == f"x 10  y 7  {7 * 48 + 10} ADU, green pixel"
    page._show_readout((11.4, 6.6))
    assert page.readout.text() == f"x 11  y 7  {7 * 48 + 11} ADU, blue pixel"
    page._show_readout((-3, 0))
    assert "ADU" not in page.readout.text()
    adjust = page.adjust
    for kind in range(adjust.stretch.count()):
        adjust.stretch.setCurrentIndex(kind)
    adjust.white.setValue(700)
    assert adjust.white_value is not None
    adjust.reset()
    assert adjust.white_value is None and np.array_equal(page.loaded.raw, raw)


def test_markers_are_drawn_at_the_stored_raw_position(app):
    scene = ImageScene()
    marks = [
        Mark(
            1,
            "anomaly",
            "TEST",
            "test bookkeeping record",
            "low",
            "new",
            10.25,
            7.0,
            {"type": "circle", "r": 2},
        ),
        Mark(2, "image_quality", "TEST", "test bookkeeping record", "low", "new", None, None),
    ]
    scene.set_marks(marks, hidden=set())
    layer = scene.layers["anomaly"]
    assert all((s.data["x"][0], s.data["y"][0]) == (10.25, 7.0) for s in layer.symbols)
    layer.set_scale(1000.0)  # large enough on the screen for the outline itself
    assert all(o.path().boundingRect().center().toTuple() == (10.25, 7.0) for o in layer.outlines)
    assert scene.layers["image_quality"].marks == []  # it has no position, so nothing is drawn
    scene.show_category("anomaly", False)
    assert not any(item.isVisible() for item in layer.items) and scene.visible_marks() == []
    scene.close()


def test_header_coordinates_use_zero_based_pixels():
    header = {
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 101.0, "CRPIX2": 51.0, "CRVAL1": 30.0, "CRVAL2": 10.0,
        "CD1_1": -0.001, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 0.001, "COMMENT": "test keywords",
    }  # fmt: skip
    sky = sky_function(Exposure("a", width=200, height=100, has_wcs=True, header=header))
    solved = sky_function(Exposure("a", width=200, height=100, solution={"cards": header}))
    assert solved is not None and solved(100, 50) == pytest.approx((30.0, 10.0))
    assert sky is not None and sky(100, 50) == pytest.approx((30.0, 10.0))
    assert sky(100, 51)[1] == pytest.approx(10.001, abs=1e-6)
    assert sky_function(Exposure("a", width=200, height=100, has_wcs=True, header={"CTYPE1": "LINEAR"})) is None


# ---- settings ----------------------------------------------------------------------------------
def test_site_validation():
    assert parse_site("", "", "") == ((None, None, None), None)
    assert parse_site("-45.5", "10", "") == ((-45.5, 10.0, None), None)
    for bad in (
        ("91", "0", ""),
        ("x", "0", ""),
        ("nan", "0", ""),
        ("10", "", ""),
        ("", "", "5"),
        ("0", "181", ""),
    ):
        site, problem = parse_site(*bad)
        assert site == (None, None, None) and problem


def leave(field, text):
    """What typing and moving on does."""
    field.setText(text)
    field.editingFinished.emit()


def test_settings_apply_at_once_and_refuse_bad_values(window, app):
    window.navigate("settings")
    page = window.pages["settings"]
    assert page.reserve.value() == window.ctx.settings.min_free_ram_gb
    assert not page.online.isChecked()
    leave(page.lat, "95")
    assert "between" in page.rows["lat"].problem.text() and page.rows["lon"].problem.text() == ""
    leave(page.lat, "45")
    assert page.rows["lat"].problem.text() == "" and "both latitude and longitude" in page.rows["lon"].problem.text()
    assert settings.load().site_lat_deg is None  # half a position is never stored
    leave(page.lon, "10")
    assert (settings.load().site_lat_deg, settings.load().site_lon_deg) == (45.0, 10.0)
    assert page.saved.text() == "Saved"
    leave(page.lon, "x")
    window.navigate("dashboard")
    window.navigate("settings")
    assert page.lon.text() == "x" and settings.load().site_lon_deg == 10.0


@pytest.mark.parametrize(
    "text,stored", [("", None), ("10", 10.0), ("5000", 5000.0), ("9", "bad"), ("5001", "bad"), ("a", "bad")]
)
def test_telescope_aperture_is_optional_and_checked(window, app, text, stored):
    window.navigate("settings")
    page = window.pages["settings"]
    leave(page.aperture, "50")
    assert settings.load().telescope_aperture_mm == 50
    leave(page.aperture, text)
    problem = page.rows["aperture"].problem.text()
    if stored == "bad":
        assert "Telescope aperture" in problem and settings.load().telescope_aperture_mm == 50
    else:
        assert not problem and settings.load().telescope_aperture_mm == stored


def test_only_the_cache_can_be_cleared(app_home):
    (paths.cache_dir() / "a").mkdir()
    (paths.cache_dir() / "a" / "b.txt").write_text("x")
    keep = paths.runs_dir() / "keep.txt"
    keep.write_text("x")
    with pytest.raises(ValueError):
        clear_folder(paths.runs_dir())
    assert clear_folder(paths.cache_dir()) == []
    assert keep.exists() and not any(paths.cache_dir().iterdir())


# ---- jobs --------------------------------------------------------------------------------------
class NoProcess:
    """Stands in for JobHandle so that no process starts; events are handed over by the test."""

    def __init__(self, job):
        self.events, self.cancelled = [], False

    def start(self): ...

    def poll(self):
        out, self.events = self.events, []
        return out

    def cancel(self):
        self.cancelled = True

    def shutdown(self): ...


def test_jobs_run_one_at_a_time_and_track_modules(app, monkeypatch):
    monkeypatch.setattr("jbvbs.ui.jobs.JobHandle", NoProcess)
    jobs = JobManager()
    ended = []
    jobs.finished.connect(ended.append)
    first = jobs.submit(AnalysisJob(1, ["a", "b"], combined=True), "first")
    second = jobs.submit(ImportJob(1, []), "second")
    third = jobs.submit(ImportJob(1, []), "third")
    assert jobs.current is first and jobs.waiting == [second, third]
    jobs.cancel(third)
    assert third.outcome == EventKind.CANCELLED and jobs.waiting == [second]
    first.handle.events = [
        JobEvent(
            EventKind.MODULE_FINISHED, 1.0, "", "a", {"status": "completed", "run_id": 5, "n_candidates": 0}
        ),
        JobEvent(EventKind.MODULE_PROGRESS, 0.5, "half", "b"),
    ]
    jobs._poll()
    assert first.fraction == 0.75 and first.modules["a"].run_id == 5
    jobs.cancel()
    assert first.handle.cancelled and first.cancelling
    first.handle.events = [JobEvent(EventKind.CANCELLED, message="Cancelled.")]
    jobs._poll()
    assert first.modules["b"].status == "cancelled"
    assert jobs.current is second and ended == [third, first]
    jobs.shutdown()


def test_looking_up_names_has_its_own_part_of_the_bar(app, monkeypatch):
    monkeypatch.setattr("jbvbs.ui.jobs.JobHandle", NoProcess)
    jobs = JobManager()
    info = jobs.submit(AnalysisJob(1, ["transit"], combined=True), "x")
    info.handle.events = [
        JobEvent(EventKind.PROGRESS, 1.0, "Module 1 of 1"),
        JobEvent(EventKind.MODULE_FINISHED, 1.0, "", "transit", {"status": "completed"}),
    ]
    jobs._poll()
    before = info.fraction
    info.handle.events = [JobEvent(EventKind.LOOKUP, 0.5, "Looking up names online, 3 of 4")]
    jobs._poll()
    assert before < info.fraction < 1 and info.message == "Looking up names online, 3 of 4"
    info.handle.events = [JobEvent(EventKind.DONE)]
    jobs._poll()
    assert info.fraction == 1.0
    jobs.shutdown()


def test_unavailable_module_is_shown_with_its_reason(window, app):
    filled(window, app)
    window.navigate("analysis")
    settle(app)
    page = window.pages["analysis"]
    assert page.combined.chosen() == ["forensics"]
    assert page.combined.rows["transit"].message.text().endswith("test reason")
    assert page.combined.run_button.isEnabled()
    page.activate(engine="transit")
    assert page.module.runner.isHidden()


def test_parameters_store_only_what_was_changed(window, app):
    filled(window, app)
    window.navigate("analysis", engine="forensics")
    settle(app)
    form = window.pages["analysis"].module.form
    form._fields["n"].setValue(5)
    assert settings.load().engine_params == {"forensics": {"n": 5}}
    form.reset()
    assert settings.load().engine_params == {}


def test_parameter_fields_can_show_their_limits(app):
    p = Param("p", "P", 0.001, "", 0.00001, 0.5)
    assert decimals_for(p) >= 5
    form = ParamForm()
    form.set_params(
        [p, Param("on", "On", True, ""), Param("m", "M", "a", "", choices=("a", "b"))], {"m": "b"}
    )
    assert form.values() == {"p": 0.001, "on": True, "m": "b"}
    assert form.overrides() == {"m": "b"}


# ---- text --------------------------------------------------------------------------------------
def test_missing_values_are_never_replaced():
    assert (
        fmt.number(None) == fmt.number(float("nan")) == fmt.ra(None) == fmt.duration(None) == "Not recorded"
    )
    assert fmt.with_unit(None, "s") == "Not recorded"


def test_numbers_and_coordinates():
    assert fmt.ra(180.0) == "12 00 00.0" and fmt.ra(359.9999999) == "00 00 00.0"
    assert fmt.dec(-0.5) == "-00 30 00" and fmt.dec(10.99999999) == "+11 00 00"
    assert fmt.measurement(Measurement("m", 1.23456, "s", 0.0123)) == "1.235 ± 0.012 s"
    assert fmt.duration(3660) == "1 h 01 min" and fmt.number(12345) == "12,345"


def test_unexpected_errors_are_shown_once_and_logged(app, monkeypatch):
    from jbvbs.ui import app as application

    shown = []
    monkeypatch.setattr(
        application, "inform", lambda _p, title, text, details="": shown.append((title, details))
    )
    report = application.ErrorReporter()
    error = ValueError("test failure")
    for _ in range(3):
        report(ValueError, error, None)
        app.processEvents()
    assert len(shown) == 1 and "test failure" in shown[0][1]


@pytest.mark.parametrize("width", [1300, 1366, 1480, 1700])
def test_no_button_of_the_light_curves_is_cut_off(window, app, width):
    filled(window, app)
    window.navigate("lightcurves")
    window.resize(width, 768)
    settle(app)
    buttons = window.pages["lightcurves"].tools.findChildren(QPushButton)
    assert [b.text() for b in buttons if b.isVisible() and b.width() < b.minimumSizeHint().width()] == []
