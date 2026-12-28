# ruff: noqa: F811  (pytest fixtures are imported by name)
"""The analysis page: modules, their side panel and earlier runs. Rows are bookkeeping only; no module is run."""

from PySide6.QtWidgets import QLabel
from test_ui import app, filled, modules, settle, window  # noqa: F401  (fixtures)
from test_ui_results import open_page

from jbvbs.ui.analysis import MODULES, RUNS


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
