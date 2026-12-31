# ruff: noqa: F811  (pytest fixtures are imported by name)
"""The results pages: light curves, candidates, timeline and reports, run without a screen.

No light curve, candidate finding or brightness is made up here. Records are bookkeeping rows without any image or
measurement behind them, and the small integer lists only check arithmetic: where gaps are shortened, which pixels a
cut-out covers, how a filter works.
"""

import subprocess
import sys

import numpy as np
import pyqtgraph as pg
import pytest
from test_ui import app, filled, modules, settle, window  # noqa: F401  (fixtures)

from jbvbs.core.models import Candidate, Exposure, HistoryEntry, LightCurve, Measurement, Session, Sighting
from jbvbs.reporting import curves as cv
from jbvbs.ui import cutouts, exports, registry
from jbvbs.ui import timeline_model as tm
from jbvbs.ui.candidate_compare import comparison_rows
from jbvbs.ui.candidate_detail import catalogue_blocker, sky_position
from jbvbs.ui.candidates import passes
from jbvbs.ui.curve_list import Entry, distance, matches, parse_pixel
from jbvbs.ui.curve_plot import CurvePlot, Options
from jbvbs.ui.legend import Key, Legend
from jbvbs.ui.reports import parse_exports, problem_with
from jbvbs.ui.time_ticks import clock, marks, nice_seconds
from jbvbs.worker.jobs import EventKind, ReportJob

RESULTS = ("candidates", "lightcurves", "timeline", "reports")
DAY0 = 2451544.5  # 2000-01-01 00:00 UTC, a round number for arithmetic


def bare(**changes):
    """A candidate row with nothing measured."""
    c = Candidate("anomaly", "test bookkeeping record", "none", "low", [], [], f"test {changes.get('title')}")
    for k, v in changes.items():
        setattr(c, k, v)
    return c


def store_bare(window, app, n=1):
    ds = filled(window, app, 2)
    store = window.ctx.store
    run = store.start_run(ds, "cosmic_ray", "0", {})
    ids = store.save_candidates(ds, run, "cosmic_ray", [bare(title=f"test bookkeeping record {i}") for i in range(n)])
    window.ctx.data_changed.emit()
    return ds, ids


def open_page(window, app, key, **kwargs):
    window.navigate(key, **kwargs)
    settle(app)
    return window.pages[key]


# ---- empty states ------------------------------------------------------------------------------
@pytest.mark.parametrize("key", RESULTS)
def test_empty_store_and_empty_dataset(window, app, key):
    page = open_page(window, app, key)
    assert page.is_empty and page.empty_title == "No exposures yet"
    ds = window.ctx.store.create_dataset("Test without exposures")
    window.ctx.data_changed.emit()
    window.ctx.set_dataset(ds)
    settle(app)
    assert page.is_empty == (key != "reports")  # a report about an empty dataset is allowed and says so


def test_datasets_without_results_say_what_to_do(window, app):
    filled(window, app, 3)
    assert open_page(window, app, "candidates").empty_title == "No candidates have been recorded"
    assert open_page(window, app, "lightcurves").empty_title == "No light curves have been measured yet"
    page = open_page(window, app, "timeline")
    assert not page.is_empty and not page.no_time.isHidden()
    assert page.rest.count() == 3 and page.plot.isHidden()  # no times: listed, not placed


def test_the_interface_does_not_load_drawing_libraries():
    code = (
        "import sys; from jbvbs.ui import registry, window; [registry.load(p) for p in registry.PAGES];"
        "print([m for m in ('matplotlib', 'plotly', 'reportlab', 'scipy') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True)
    assert out.stdout.strip() == "[]"


# ---- candidates --------------------------------------------------------------------------------
def test_review_of_a_bare_record(window, app, monkeypatch):
    _ds, (cid,) = store_bare(window, app)
    store = window.ctx.store
    page = open_page(window, app, "candidates", candidate_id=cid)
    assert page.detail.detail.candidate.id == cid
    page._set_status("follow_up")
    settle(app, lambda: store.candidate(cid).status == "follow_up")
    monkeypatch.setattr("jbvbs.ui.candidates.ask_long_text", lambda *_a: "test reason")
    page._dismiss()
    settle(app, lambda: store.candidate(cid).status == "dismissed")
    settle(app)
    assert store.candidate(cid).status_reason == "test reason"
    assert page.model.rowCount() == 0  # hidden by the default filter ...
    page.activate(candidate_id=cid)  # ... but a link to it still works
    settle(app)
    assert page.detail.detail.candidate.id == cid
    page._set_status("new")
    settle(app, lambda: store.candidate(cid).status == "new")
    page._note()
    settle(app, lambda: any(h.action == "note" for h in store.history(candidate_id=cid)))


def test_two_records_are_compared_and_missing_values_say_so(window, app):
    store_bare(window, app, 3)
    page = open_page(window, app, "candidates")
    page._select([0, 1])
    settle(app)
    assert page.side.currentWidget() is page.comparison
    a, b = bare(measurements=[Measurement("Test count", 3)]), bare()
    cells = dict(comparison_rows([a, b]))
    assert cells["Test count"] == ["3\nCalculated", "Not measured"]
    assert "Test count" not in dict(comparison_rows([a, b], shared=True))  # nothing to compare it with


def test_the_page_opens_with_the_surest_hits_the_largest_on_top(window, app):
    ds = filled(window, app, 2)
    store = window.ctx.store
    hits = [bare(category="cosmic_ray", dedupe_key=f"test {n}", title=f"test record {n}", quality=q,
                 measurements=[Measurement("Pixels", n, "px")]) for n, q in ((3, "high"), (15, "medium"), (9, "high"))]  # fmt: skip
    store.save_candidates(ds, store.start_run(ds, "cosmic_ray", "0", {}), "cosmic_ray", hits)
    window.ctx.data_changed.emit()
    page = open_page(window, app, "candidates")
    assert [c.title for c in page.model.rows] == ["test record 9", "test record 3", "test record 15"]


def test_candidate_filters():
    c = bare(uid="ANO-000001", engine="cosmic_ray", status="dismissed", status_reason="test reason")
    assert passes(c, ["ano-0"], "", "", "", "") and passes(c, ["reason"], "", "dismissed", "", "")
    assert not passes(c, [], "", "open", "", "") and not passes(c, [], "transit", "", "", "")
    assert not passes(c, ["absent"], "", "", "", "") and not passes(c, [], "", "", "high", "")


def test_catalogues_need_coordinates_and_permission():
    assert "no sky coordinates" in catalogue_blocker(bare(), True)
    assert "not something in the sky" in catalogue_blocker(bare(category="cosmic_ray"), True)
    placed = bare(ra_deg=0.0, dec_deg=0.0)  # zero is a position, not a missing value
    assert sky_position(placed) == (0.0, 0.0)
    assert "switched off" in catalogue_blocker(placed, False) and catalogue_blocker(placed, True) is None


# ---- cut-outs ----------------------------------------------------------------------------------
def test_cutout_bounds_and_choice():
    assert cutouts.bounds(10.4, 10.6, 2, 100, 100) == (8, 9, 13, 14)
    assert cutouts.bounds(0, 99, 2, 100, 100) == (0, 97, 3, 100)
    x0, y0, x1, y1 = cutouts.bounds(-50, 5, 2, 100, 100)
    assert x1 <= x0 and y1 > y0
    seen = [Sighting(i, i, 0) for i in range(10)] + [Sighting(99, None, None)]
    assert [s.exposure_id for s in cutouts.pick(seen, 4)] == [0, 3, 6, 9]
    assert cutouts.centre_and_half(Sighting(1, None, None)) is None
    assert cutouts.centre_and_half(Sighting(1, 0, 0, shape={"type": "line", "x1": 0, "y1": 0, "x2": 100, "y2": 0})) == (50, 0, 60)


@pytest.mark.parametrize(("x0", "y0"), [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_each_bayer_colour_keeps_its_own_level(x0, y0):
    """Index arithmetic: every pixel holds the number of its colour, so all of them must become black."""
    cell = np.array([[10, 20], [20, 30]])
    whole = np.tile(cell, (4, 4))
    c = cutouts.Cutout("test", 0, 0, x0, y0, whole[y0 : y0 + 5, x0 : x0 + 6], "RGGB")
    black, span = cutouts.shared_levels([c])
    assert black == {"R": 10, "G": 20, "B": 30}
    assert not cutouts.render(c, black, span).any()


def test_cutouts_switch_to_color_and_back(window, app):
    c = cutouts.Cutout("test", 2, 2, 1, 0, np.tile([[10, 20], [20, 30]], (3, 3)), "RGGB")
    black, span = cutouts.shared_levels([c])
    assert cutouts.render(c, black, span, color=True).shape == (6, 6, 3)
    strip = cutouts.CutoutStrip(window.ctx)
    strip._show([c])
    assert not strip.color.isHidden() and strip.note.text().startswith("Original pixels")
    strip.color.setChecked(True)
    assert window.ctx.settings.color_close_ups and strip.note.text().startswith("Colour filled in")
    window.ctx.set_color(False)  # as the image viewer does
    assert not strip.color.isChecked() and strip.note.text().startswith("Original pixels")
    strip._show([cutouts.Cutout("test", 2, 2, 0, 0, np.ones((6, 6)))])
    assert strip.color.isHidden()  # a mono camera has no colour to show
    strip.deleteLater()


# ---- light curves ------------------------------------------------------------------------------
def test_empty_graph_has_no_scale(app):
    plot = CurvePlot()
    for unit in (cv.FLUX, cv.MAG):
        for view in ("time", "phase", "transit"):
            plot.set_data([], None, Options(unit=unit, view=view, aux=("airmass",), bin_d=1.0))
            assert not plot._shown[0].rows and plot.legend.keys == []
    assert not plot._shown[0].plot.getAxis("left").style["showValues"]


def test_star_search_and_distance():
    assert parse_pixel("12, 34.5") == (12, 34.5) and parse_pixel("12") is None and parse_pixel("a, b") is None
    e = Entry(("test",), "Star 7", 3, 4, note="Comparison star")
    assert distance(e, (0, 0)) == 5 and distance(e, None) is None
    assert distance(Entry(("test",), "Star 8", None, None), (0, 0)) is None
    assert matches(e, ["star", "comparison"]) and not matches(e, ["8"])


def test_unknown_curve_is_explained(window, app):
    _ds, (cid,) = store_bare(window, app)
    page = open_page(window, app, "lightcurves", candidate_id=cid)
    assert page.is_empty  # nothing measured at all


# ---- time axes ---------------------------------------------------------------------------------
def test_clock_marks():
    assert nice_seconds(3600, 6) == 600 and nice_seconds(10 * 86400, 5) == 2 * 86400
    assert marks(DAY0 + 0.01, DAY0 + 0.1, 3600) == pytest.approx([DAY0 + 1 / 24, DAY0 + 2 / 24])
    assert clock(DAY0 + 0.25, 3600, False) == "06:00" and clock(DAY0, 60, True) == "1 Jan 00:00"


def test_long_pauses_are_shortened_and_the_rest_is_to_scale():
    h = 1 / 24
    m = tm.TimeMap([(DAY0, DAY0 + 2 * h), (DAY0 + 2.1 * h, DAY0 + 4 * h), (DAY0 + 1, DAY0 + 1 + 4 * h)])
    assert len(m.segments) == 2 and len(m.breaks) == 1
    assert m.width == pytest.approx(8 * (1 + tm.BREAK_WIDTH), rel=1e-6)
    assert m.x(DAY0 + 3 * h) == pytest.approx(3, abs=1e-5)
    assert m.x(DAY0 + 1 + h) - m.x(DAY0 + 1) == pytest.approx(1, abs=1e-5)
    for x in (0.5, 3.9, 4.2, 6.0):
        assert m.x(m.jd(x)) == pytest.approx(x, abs=1e-5)
    assert m.in_break(4.2) == m.breaks[0] and m.in_break(3.9) is None
    xs = [x for x, _ in m.ticks(0, m.width, 8)]
    assert xs == sorted(xs) and not any(m.in_break(x) for x in xs)


def test_every_day_of_a_long_campaign_is_shortened():
    m = tm.TimeMap([(DAY0 + i, DAY0 + i + 0.25) for i in range(30)])
    assert len(m.breaks) == 29
    assert m.width == pytest.approx(30 * 6 * (1 + tm.BREAKS_WIDTH), rel=1e-6)


def test_an_instant_or_nothing_does_not_break_the_axis():
    assert tm.TimeMap([]).ticks(0, 1, 5) == []
    one = tm.TimeMap([(DAY0, DAY0)])
    assert one.width == 0 and one.x(DAY0) == 0


def row(i, **changes):
    e = Exposure(path=f"C:/none/test bookkeeping row {i}.fit", id=i)
    for k, v in changes.items():
        setattr(e, k, v)
    return e


def test_timeline_placement():
    rows = [
        row(1, jd_utc_mid=DAY0 + 0.5, exposure_s=86400.0, filter="A", session_id=1),
        row(2, date_obs="2000-01-02T00:00:00", filter="B", session_id=1),  # no exposure time
        row(3, exposure_s=60.0),
        row(4, date_obs="2000-01-02T00:00:00", is_stack=True, exposure_s=60.0),
        row(5, date_obs="2000-01-02T01:00:00", image_type="dark", exposure_s=60.0),
    ]
    seen = [Sighting(1, None, None), Sighting(1, None, None), Sighting(3, None, None)]
    m = tm.build(rows, [Session(1, 1, "Test session")], [bare(sightings=seen), bare(sightings=seen[:1], status="dismissed")])
    assert [b.exposure.id for b in m.bars] == [1, 2, 5]
    assert m.bars[0].start == DAY0 and m.bars[0].duration_d == 1 and m.bars[1].duration_d is None
    assert m.lanes[:3] == ["A", "B", "Dark"] and len(m.lanes) == 4
    assert [e.id for e, _ in m.unplaced] == [3, 4]
    assert len(m.changes) == 1 and len(m.sessions) == 1
    assert len(m.markers) == 1 and len(m.markers[0].candidates) == 1 and m.n_unplaced_sightings == 1
    assert m.strips == []  # nothing recorded, nothing drawn


def test_timeline_page_places_rows_and_steps_through_them(window, app):
    filled(window, app, 4, date_obs=lambda i: f"2000-01-0{1 + i // 2}T00:0{i}:00", exposure_s=30.0, filter=lambda i: "AB"[i % 2])  # fmt: skip
    store = window.ctx.store
    store.set_excluded([store.exposures(window.ctx.dataset_id)[3].id], True, "test reason")
    page = open_page(window, app, "timeline")
    m = page.plot.model
    assert len(m.bars) == 4 and len(m.time.breaks) == 1 and page.rest_button.isHidden()
    texts = [k.text for k in page.legend.keys]
    assert "Excluded exposure" in texts and "Idle time, drawn shortened" in texts
    page.plot.choose(m.bars[0])
    settle(app)
    assert page.panel.open_key == "exposure" and page.details.found.isHidden()
    page.stepper.stepped.emit(1)
    assert page.plot.chosen is m.bars[1] and page.stepper.text.text() == "2 of 4"
    page.details.view()
    settle(app)
    assert window.current_key == "viewer"


# ---- reports and exports -----------------------------------------------------------------------
def test_report_form(window, app, tmp_path, monkeypatch):
    ds = window.ctx.store.create_dataset("Test without exposures")
    window.ctx.data_changed.emit()
    window.ctx.set_dataset(ds)
    page = open_page(window, app, "reports")
    submitted = []
    monkeypatch.setattr(window.ctx.jobs, "submit", lambda job, title: submitted.append(job))
    page.set_folder(tmp_path / "missing")
    assert not page.write.isEnabled() and "does not exist" in page.problem.text()
    page.set_folder(tmp_path)
    page._cards.button(2).click()
    page.name.setText("test")
    page._write()
    assert submitted == [ReportJob(ds, str(tmp_path / "test.zip"), "csv")]
    asked = []
    monkeypatch.setattr("jbvbs.ui.reports.confirm", lambda *a, **_k: asked.append(a) and False)
    (tmp_path / "test.zip").write_bytes(b"")
    page._write()
    assert len(asked) == 1 and len(submitted) == 1 and (tmp_path / "test.zip").exists()
    window.ctx.navigate("reports", candidate_ids=[4, 5])
    settle(app)
    assert page.scope.currentData()[0] == "candidates"


def test_report_result_is_shown(window, app, tmp_path):
    from jbvbs.ui.jobs import JobInfo

    window.ctx.store.create_dataset("Test without exposures")
    page = open_page(window, app, "reports")
    job = ReportJob(1, str(tmp_path / "a.pdf"), "pdf")
    page._finished(JobInfo(1, job, "test", outcome=EventKind.DONE, payload={"path": str(tmp_path / "a (2).pdf")}))
    assert "a (2).pdf" in page.status.text.text()
    page._finished(JobInfo(2, job, "test", outcome=EventKind.FAILED, message="test failure"))
    assert "test failure" in page.status.text.text() and page.status.property("banner") == "error"
    page._finished(JobInfo(3, job, "test", outcome=EventKind.CANCELLED, message="test"))
    assert page.status.text.text() == "Cancelled. No file was written."
    page._name_edited("other")
    assert page.status.isHidden()


def test_destination_checks(tmp_path):
    assert problem_with(str(tmp_path), "a") == "" and problem_with(str(tmp_path), " ") and problem_with("", "a")
    assert problem_with(str(tmp_path), "a/b") and problem_with("relative", "a")
    assert not exports.holds_fits(tmp_path)
    (tmp_path / "name only.FIT").write_bytes(b"")  # an empty file: only its name matters here
    assert exports.holds_fits(tmp_path)


def test_export_history(tmp_path):
    there = tmp_path / "a.pdf"
    there.write_bytes(b"")
    entries = [
        HistoryEntry(1, "2000-01-01T00:00:00Z", 1, None, "report exported", f"PDF: {there}"),
        HistoryEntry(2, "2000-01-01T00:00:00Z", 1, None, "candidates exported", f"CSV: {tmp_path / 'gone.zip'}"),
        HistoryEntry(3, "2000-01-01T00:00:00Z", 1, None, "note", "PDF: not an export"),
    ]
    assert [(x.what, x.fmt, x.exists) for x in parse_exports(entries)] == [("Report", "PDF", True), ("Candidates", "CSV", False)]


def test_legend_wraps_instead_of_forcing_the_width(app):
    legend = Legend()
    legend.set_keys([Key(f"Test entry {i}", "#ffffff") for i in range(6)])
    assert legend.heightForWidth(200) > legend.heightForWidth(2000) == Legend.ROW
    assert legend.minimumSizeHint().width() < 200


def test_every_result_page_is_registered():
    assert all(registry.has(k) for k in RESULTS)


def unmeasured(exposure_ids):
    """A stored curve in which every single brightness is missing."""
    n = len(exposure_ids)
    return LightCurve(key="test", label="Test record without measurements", exposure_ids=list(exposure_ids),
                    jd_utc_mid=[DAY0 + i for i in range(n)], rel_flux=[None] * n, rel_flux_err=[None] * n, flags=[0] * n)  # fmt: skip


def test_a_curve_without_measurements_draws_nothing(window, app):
    ds = filled(window, app, 3)
    store = window.ctx.store
    run = store.start_run(ds, "variable_star", "0", {})
    store.save_lightcurves(ds, run, [unmeasured([e.id for e in store.exposures(ds)])])
    window.ctx.data_changed.emit()
    page = open_page(window, app, "lightcurves")
    assert not page.is_empty and len(page._pairs()) == 1
    assert "3 exposures without a measurement" in page.readout.text()
    for unit in (cv.FLUX, cv.MAG):
        page.unit.pick(unit)
        for system in (cv.UTC_CLOCK, cv.JD):
            page.system.pick(system)
            page.means.pick(10)
            page.graph_menu.show_only(["raw_flux", "sky"])
            page.join.pick(True)
            settle(app)
            assert [p.size for s in page.plot._shown for _, p in s.rows] == [0]
    page._show_point((0, 1))
    page.panel.open("details")
    assert page.details.star_facts.isVisibleTo(page) and page.details.point_open.isEnabled()
    assert "phase" in page.view.reasons and cv.BJD in page.system.reasons  # neither a period nor a sky position


def test_light_curves_start_with_time_and_joined_points(window, app):
    ds = filled(window, app, 3)
    store = window.ctx.store
    run = store.start_run(ds, "variable_star", "0", {})
    store.save_lightcurves(ds, run, [unmeasured([e.id for e in store.exposures(ds)])])
    window.ctx.data_changed.emit()
    page = open_page(window, app, "lightcurves")
    assert page.options().view == "time" and page.options().join
    assert page.join_action.isChecked() and page.join_action.isEnabled()
    page.view.set("phase")
    page._redraw()
    assert not page.join_action.isEnabled() and "not when folded" in page.join_action.text()
    page.view.set("time")
    page._redraw()
    assert page.join_action.isEnabled() and "folded" not in page.join_action.text()


def test_timeline_geometry(window, app):
    """Header-only rows. The numbers 0, 1, 2 stand in for a header temperature to build the extra graph."""
    filled(window, app, 3, date_obs=lambda i: f"2000-01-01T00:0{i}:00", exposure_s=30.0, ccd_temp=float)
    page = open_page(window, app, "timeline")
    plot = page.plot
    assert plot.model.strips == []  # the temperature is drawn on request
    page._toggle_strip("temperature", True)
    settle(app)
    assert [s.key for s in plot.model.strips] == ["temperature"]
    app.processEvents()
    main, strip = plot._plots
    assert main.vb.height() > 20 and strip.vb.height() > 25
    assert plot.graphics.height() <= page.height()  # the time axis can never be scrolled out of sight
    b = plot.model.bars[1]
    at = main.vb.mapViewToScene(pg.Point(float(plot.model.time.x(b.start + b.duration_d / 2)), b.lane))
    assert plot._hit(at) is b and "00:01:00 UTC" in plot.describe(b)
    window.resize(860, 480)
    settle(app)
    assert plot.graphics.height() <= page.height()


def test_what_is_seen_most_of_the_time_is_one_line():
    rows = [row(i, jd_utc_mid=DAY0 + i / 100, exposure_s=60.0) for i in range(1, 11)]
    often = bare(category="variable_star", sightings=[Sighting(i, None, None) for i in range(2, 10)])
    once = bare(category="sensor_defect", sightings=[Sighting(3, i, i) for i in range(9)])
    m = tm.build(rows, candidates=[once, often])
    assert m.kinds == ["variable_star", "sensor_defect"]  # the camera comes last
    (line,) = m.lasting
    assert line.candidate is often and line.n == 8
    assert (line.start, line.end) == pytest.approx((DAY0 + 0.02, DAY0 + 0.09))
    assert [(x.exposure_id, len(x.candidates)) for x in m.markers] == [(3, 1)]  # nine places, one finding
    assert tm.build(rows, candidates=[once, often], hidden=["variable_star"]).kinds == ["sensor_defect"]


def test_extra_graphs_in_every_arrangement(app):
    from jbvbs.ui.curve_extras import BELOW, BESIDE, EXTRAS, OVER

    lc = unmeasured([1, 2, 3])  # times without any measurement: only the layout is looked at
    plot = CurvePlot()
    for arrange in (BELOW, BESIDE, OVER):
        plot.set_data([lc], None, Options(aux=EXTRAS, arrange=arrange))
        assert len(plot.extras.plots) == (0 if arrange == OVER else len(EXTRAS))
        plot.choose(0, 0)  # an exposure without a value is marked nowhere, and nothing fails
    plot.set_data([lc], None, Options(view="phase", aux=EXTRAS))
    assert plot.extras.plots == []  # no time axis, no extra graphs


def test_graph_menu_remembers_and_says_what_is_missing(window, app):
    from jbvbs.ui.curve_extras import BESIDE, GraphMenu

    menu = GraphMenu(window)
    menu.boxes["sky"].trigger()
    menu.boxes["airmass"].trigger()
    menu.place(BESIDE)
    assert menu.keys == ["sky", "airmass"]
    again = GraphMenu(window)
    assert again.keys == ["sky", "airmass"] and again.arrange == BESIDE
    again.follow(unmeasured([1, 2, 3]))
    assert again.boxes["sky"].text().endswith("(not recorded)")
    again.none.trigger()
    assert again.keys == [] and not again.boxes["sky"].isChecked()
