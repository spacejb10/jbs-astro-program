# ruff: noqa: F811  (pytest fixtures are imported by name)
"""The analysis page: modules, their side panel and earlier runs. Rows are bookkeeping only; no module is run."""

from PySide6.QtWidgets import QLabel
from test_ui import app, filled, modules, rows, settle, window  # noqa: F401  (fixtures)
from test_ui_results import open_page

from jbvbs.ui.analysis import MODULES, RUNS
from jbvbs.ui.engine_info import EngineInfo


def texts(widget):
    return "\n".join(w.text() for w in widget.findChildren(QLabel))


def test_a_module_opens_beside_the_list_and_closes_again(window, app):
    filled(window, app)
    page = open_page(window, app, "analysis", engine="forensics")
    assert page.shown_module == "forensics" and page.panel.open_key == "module"
    assert page.views.currentWidget() is page.host
    page.toggle_module("forensics")
    assert page.shown_module is None and page.panel.open_key is None


def test_too_few_exposures_are_announced_before_a_run(window, app):
    filled(window, app, 2)
    page = open_page(window, app, "analysis", engine="forensics")
    assert page.usable() == 2 and page.blocker(2) is None
    assert page.blocker(3) == "Needs at least 3 light exposures. This selection has 2."


def test_excluded_exposures_cannot_be_analysed(window, app):
    ds = filled(window, app, 2)
    store = window.ctx.store
    store.set_excluded([e.id for e in store.exposures(ds)], True, "test reason")
    window.ctx.data_changed.emit()
    page = open_page(window, app, "analysis")
    assert page.usable() == 0 and not page.combined.run_button.isEnabled()
    assert "restore excluded ones" in page.combined.reason.text()


def test_earlier_runs_open_in_full_and_lead_back(window, app):
    ds = filled(window, app, 2)
    store = window.ctx.store
    first, last = (store.start_run(ds, "forensics", "0", {}) for _ in range(2))
    store.finish_run(first, "completed")
    store.finish_run(last, "failed", error="test failure")
    window.ctx.data_changed.emit()
    page = open_page(window, app, "analysis", view=RUNS)
    assert page.views.currentWidget() is page.history
    assert page.latest_runs["forensics"].id == last
    page.open_run(last)
    settle(app)
    assert page.views.currentWidget() is page.results and page.results.run_id == last
    assert "test failure" in texts(page.results) or any("test failure" in w.toolTip() for w in page.results.findChildren(QLabel))
    page._leave_run()
    assert page.views.currentWidget() is page.history
    page.activate(view=MODULES)
    assert page.views.currentWidget() is page.host


def test_a_run_that_is_gone_is_said_to_be_gone(window, app):
    filled(window, app, 2)
    page = open_page(window, app, "analysis", run_id=987)
    assert "no longer stored" in texts(page.results)


def test_satellites_are_left_out_unless_ticked(window, app, modules):
    from jbvbs.engines.registry import ENGINES, REGULAR

    assert list(ENGINES)[-1] == "satellite" and "satellite" not in REGULAR
    modules.append(EngineInfo("satellite", "Satellite trails", "0", "Test text", "Test text", 1, ()))
    ds = filled(window, app, 2)
    page = open_page(window, app, "analysis")
    row = page.combined.rows["satellite"]
    assert "satellite" not in page.combined.chosen() and "forensics" in page.combined.chosen()
    assert not row.slow.isHidden() and "Takes a long time" in texts(row)
    assert page.combined.rows["forensics"].slow.isHidden()
    row.include.setChecked(True)
    assert page.combined.chosen() == ["forensics", "satellite"]
    store = window.ctx.store
    for asked, said in ((["forensics"], True), (["forensics", "satellite"], False)):
        run = store.start_run(ds, "combined", "1.0", {"modules": asked})
        store.finish_run(store.start_run(ds, "forensics", "0", {}, run), "completed")
        store.finish_run(run, "completed")
        page.open_run(run)
        settle(app)
        seen = [w.text() for w in page.results.findChildren(QLabel) if w.isVisibleTo(page.results)]
        assert any("Not searched in this run: satellite trails" in s for s in seen) is said


def test_narrowband_subs_get_a_small_note(window, app):
    filled(window, app, 4, filter=lambda i: "Ha" if i < 2 else "L")
    page = open_page(window, app, "analysis")
    assert "Some of these look like narrowband subs." in texts(page.combined.narrowband)
    ds = window.ctx.store.create_dataset("Test broadband")
    window.ctx.store.add_exposures(ds, rows(2, filter="R"))
    window.ctx.set_dataset(ds)
    settle(app)
    assert page.combined.narrowband.isHidden()
