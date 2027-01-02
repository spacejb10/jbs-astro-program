# ruff: noqa: F811  (pytest fixtures are imported by name)
"""The candidates page. All records are bookkeeping rows without any image or measurement behind them. The one star is a
real one with its real catalogue entries, see test_identity_pages.py."""

from test_identity_pages import NSV_2175, record, show, words
from test_ui import app, modules, settle, window  # noqa: F401  (fixtures)
from test_ui_results import open_page, store_bare

from jbvbs.catalogues.identity import CLASSES
from jbvbs.core.models import CATEGORY_LABELS
from jbvbs.ui import kit
from jbvbs.ui.names import display_title, kind_name, split_file


# ---- names -------------------------------------------------------------------------------------
def named(**changes):
    return record(identity={**NSV_2175, **changes})


def test_a_star_named_by_the_catalogues_has_that_name():
    assert display_title(named(star="NSV 2175")) == "NSV 2175 (possible match)"
    assert display_title(named(star="NSV 2175", **{"class": "known_variable"})) == "NSV 2175 (known variable star)"


def test_without_a_name_the_stored_title_stays():
    stored = "test bookkeeping record"
    for c in (record(), record("cosmic_ray"), named(star=None), named(star="Gaia DR3 3403843877951805568"),
              named(**{"class": "unidentified"}), record(identity="x")):  # fmt: skip
        assert display_title(c) == stored


def test_no_class_is_worded_more_strongly_than_the_rules_allow():
    for k in CLASSES:
        text = display_title(named(star="NSV 2175", **{"class": k})).lower()
        assert ("known" in text) == k.startswith("known"), k
        assert "confirmed" not in text and "discover" not in text


def test_every_kind_has_both_names():
    for k, full in CATEGORY_LABELS.items():
        assert kind_name(k) == full and kind_name(k, short=True)


def test_a_stored_file_name_is_split_off():
    assert split_file("Test trail in Light 1_0026.fit") == ("Test trail", "Light 1_0026.fit")
    assert split_file("Test trail in a.fits and 2 more") == ("Test trail and 2 more", "a.fits")
    assert split_file("Test spot in the corner") == ("Test spot in the corner", "")


# ---- the page ----------------------------------------------------------------------------------
def three(window, app):
    ds, ids = store_bare(window, app, 3)
    return ds, ids, open_page(window, app, "candidates")


def test_after_a_decision_the_next_one_is_shown_and_the_last_can_be_found_again(window, app):
    _ds, _ids, page = three(window, app)
    store, first, second = window.ctx.store, page.model.rows[0].id, page.model.rows[1].id
    page._set_status("reviewed")
    settle(app, lambda: store.candidate(first).status == "reviewed")
    settle(app, lambda: [c.id for c in page.selected()] == [second])
    assert "marked as reviewed" in page.did.text()
    page.go_back.click()
    settle(app)
    assert [c.id for c in page.selected()] == [first]


def test_a_decision_applies_to_everything_selected_and_to_nothing_else(window, app):
    _ds, ids, page = three(window, app)
    store = window.ctx.store
    page._select([0, 2])
    chosen = {c.id for c in page.selected()}
    page._set_status("follow_up")
    settle(app, lambda: all(store.candidate(i).status == "follow_up" for i in chosen))
    assert {i for i in ids if store.candidate(i).status == "new"} == set(ids) - chosen


def test_other_pages_can_ask_for_one_kind_or_state(window, app):
    _ds, ids, page = three(window, app)
    window.ctx.store.set_status(ids[0], "reviewed", None)
    window.navigate("candidates", status="reviewed")
    window.ctx.data_changed.emit()
    settle(app, lambda: page.model.rowCount() == 1)
    assert page.model.rows[0].id == ids[0]
    page._clear_filters()
    assert page.model.rowCount() == 3
    page.activate(category="cosmic_ray")
    assert page.model.rowCount() == 0 and not page.clear.isHidden()


def test_a_small_window_shows_the_list_or_the_details(window, app):
    _ds, ids, page = three(window, app)
    window.resize(860, 480)
    settle(app)
    page.show_list()
    assert page.left.isVisible() and not page.right.isVisible()
    page.activate(candidate_id=ids[1])
    settle(app)
    assert page.right.isVisible() and not page.left.isVisible() and page.head.back.isVisible()


def test_close_ups_never_widen_the_details(window, app):
    from PySide6.QtWidgets import QHBoxLayout, QWidget

    from jbvbs.ui.cutouts import SIDE, CutoutStrip

    strip = CutoutStrip(window.ctx)
    assert isinstance(strip._line, QHBoxLayout)
    for _ in range(6):  # stands in for six pictures
        w = QWidget()
        w.setFixedSize(SIDE, SIDE)
        strip._line.addWidget(w)
    strip._area.show()
    assert strip.layout().minimumSize().width() < 2 * SIDE


def test_long_names_never_widen_the_details(window, app):
    """One long line used to push the whole column past the edge, where the text was cut off."""
    from PySide6.QtWidgets import QPushButton

    from jbvbs.ui.widgets import ElidedButton

    def named_match(name, **extra):
        return record(identity={**NSV_2175, "matches": [{**NSV_2175["matches"][0], "name": name}]}, **extra)

    _ds, ids, page = show(window, app, named_match("NSV 2175"), named_match("NSV 2175 " * 30, other=1))
    view, widths = page.detail, []
    for i in ids:  # compared with each other: letters are wider here than on a real screen
        window.navigate("candidates", candidate_id=i)
        settle(app, lambda i=i: view.detail is not None and view.detail.candidate.id == i)
        for f in view.findChildren(kit.Fold):
            f.set_open(True)
        settle(app)
        widths.append(view.inner.minimumSizeHint().width())
    assert widths[0] == widths[1]
    head = next(b for b in view.findChildren(ElidedButton) if b.text().startswith("NSV 2175 NSV"))
    head.resize(200, head.height())
    assert head.shown_text().endswith("…") and "NSV 2175" in head.toolTip()
    head.resize(head.sizeHint())
    assert head.shown_text() == head.text() and not head.toolTip()
    assert any(b.text() == "Minor Planet Center checker" for b in view.findChildren(QPushButton))
    assert "Enter there: 83.67636 +22.17628" in words(view)


def test_measurements_fit_a_narrow_panel(app):
    from jbvbs.core.models import Measurement
    from jbvbs.ui.candidate_detail import MeasurementGrid
    from jbvbs.ui.widgets import Scroll

    grid = MeasurementGrid([Measurement("A long name of a test row", 123456789, "a long unit"), Measurement("Pixels", 3, "px")])
    needed = grid.layout().minimumSize().width()
    least = grid.minimumSizeHint().width()
    assert least < needed
    panel = Scroll(grid)
    panel.resize(least + 20, 400)
    panel.show()
    app.processEvents()
    assert grid.width() <= panel.viewport().width() and grid.layout().minimumSize().width() <= grid.width()


def test_one_picture_can_be_picked_from_many_places():
    from jbvbs.core.models import Sighting
    from jbvbs.ui.cutouts import pick

    seen = [Sighting(i, 10.0 * i, 5.0) for i in range(1, 9)]
    assert [s.exposure_id for s in pick(seen, 1)] == [1]
    assert [s.exposure_id for s in pick(seen, 4)][::3] == [1, 8]


def test_compared_columns_stand_under_their_names(window, app):
    from jbvbs.ui.candidate_compare import ComparisonView

    view = ComparisonView(window.ctx, lambda _i: None)
    view.resize(560, 500)
    view.show()
    items = [record("cosmic_ray"), record("sensor_defect"), record("variable_star"), record("cosmic_ray")]
    view.show_candidates(items, {})
    settle(app)
    for width in (560, 900, 480):
        view.resize(width, 500)
        settle(app)
        head, body = (lay.itemAt(0).widget().layout() for lay in (view._top, view._rows))
        for i in range(1, 5):
            above, below = head.itemAtPosition(1, i).widget(), body.itemAtPosition(2, i).widget()
            assert above.mapToGlobal(above.rect().topLeft()).x() == below.mapToGlobal(below.rect().topLeft()).x()
    view.close()


def test_lists_leave_out_the_place_only_where_it_says_little():
    from jbvbs.ui.names import list_title

    c = record("cosmic_ray")
    c.title = "Straight track of 29 pixels at (1248, 1298)"
    assert list_title(c) == "Straight track of 29 pixels"
    c.category = "variable_star"
    assert list_title(c) == c.title


# ---- groups ------------------------------------------------------------------------------------
def many(window, app, n, **changes):
    """Bookkeeping rows of one kind, stored as a run does it."""
    from test_ui import filled
    from test_ui_results import bare

    ds, store = filled(window, app, 2), window.ctx.store
    items = [bare(category="satellite", title=f"Test trail in Light_{i:04d}.fit", dedupe_key=f"test {i}", **changes) for i in range(n)]
    items[n // 2].quality = "high"
    run = store.start_run(ds, "satellite", "0", {})
    ids = store.save_candidates(ds, run, "satellite", items)
    store.finish_run(run, "completed")
    window.ctx.data_changed.emit()
    return ds, ids, open_page(window, app, "candidates")


def test_similar_findings_share_one_line_and_the_strongest_stays_on_top(window, app):
    from jbvbs.ui.candidate_groups import Group

    _ds, ids, page = many(window, app, 79)
    rows = page.model.rows
    assert len(rows) == 2, "one strong finding, and one line for the 78 weak ones"
    assert rows[0].id == ids[39] and rows[0].quality == "high"
    assert isinstance(rows[1], Group) and len(rows[1].members) == 78 and rows[1].title == "Test trail"
    assert "79 candidates" in page.count.text()
    page.model.toggle(rows[1])
    assert page.model.rowCount() == 80
    page.model.toggle(page.model.rows[1])
    assert page.model.rowCount() == 2


def test_the_surest_come_first_whatever_kind_they_are():
    from test_ui_results import bare

    from jbvbs.core.models import Measurement
    from jbvbs.reporting.content import surest_first

    def moving(quality, snr, *more):
        return bare(category="moving_object", quality=quality, measurements=[Measurement("Signal-to-noise of the sum", snr), *more])

    weak, dip, trail = bare(category="transit", quality="low"), bare(category="transit", quality="medium"), bare(category="satellite", quality="high")
    faint, clear, named = moving("medium", 7.5), moving("medium", 12.0), moving("medium", 7.4, Measurement("Separation from Ceres", 2.0))
    assert surest_first([weak, faint, dip, clear, trail, named]) == [trail, dip, named, clear, faint, weak]


def test_a_link_to_a_grouped_finding_opens_its_group(window, app):
    _ds, ids, page = many(window, app, 12)
    page.activate(candidate_id=ids[2])
    settle(app)
    assert [c.id for c in page.selected()] == [ids[2]]


def test_sorting_keeps_the_groups_together(window, app):
    from PySide6.QtCore import Qt

    from jbvbs.ui.candidate_groups import Group

    _ds, _ids, page = many(window, app, 12)
    page.model.toggle(page.model.rows[1])
    page.model.sort(2, Qt.SortOrder.DescendingOrder)
    assert isinstance(page.model.rows[0], Group) and page.model.rows[-1].quality == "high"
    assert len(page.model.rows) == 13


def test_a_few_findings_or_different_ones_are_not_hidden_in_a_group():
    from test_ui_results import bare

    from jbvbs.ui.candidate_groups import arrange

    few = [bare(title=f"Test trail in {i}.fit") for i in range(3)]
    other = [bare(title=t) for t in ("One test", "Another test", "A third test", "A fourth test")]
    assert arrange([*few, *other], set(), {}) == [*few, *other]


def test_findings_the_newest_run_no_longer_lists_stand_apart(window, app):
    from jbvbs.ui.candidate_groups import Group

    ds, _ids, page = many(window, app, 12)
    store = window.ctx.store
    run = store.start_run(ds, "satellite", "1", {})
    store.finish_run(run, "completed")
    window.ctx.data_changed.emit()
    settle(app, lambda: page.model.rowCount() == 1)
    (group,) = page.model.rows
    assert isinstance(group, Group) and len(group.members) == 12 and "not found again" in group.title


# ---- deciding ----------------------------------------------------------------------------------
def test_one_click_says_not_real_and_it_can_be_undone(window, app):
    _ds, _ids, page = three(window, app)
    store, first = window.ctx.store, page.model.rows[0].id
    page._select([0])
    page.head.not_real.click()  # no question in between
    settle(app, lambda: store.candidate(first).status == "dismissed")
    assert store.candidate(first).status_reason == "Not real"
    settle(app, lambda: page.model.rowCount() == 2)
    page.go_back.click()
    settle(app)
    page.head.reopen.click()
    settle(app, lambda: store.candidate(first).status == "new")


def test_not_real_works_for_a_whole_group(window, app):
    _ds, ids, page = many(window, app, 12)
    page._select([1])
    assert len(page.selected()) == 11
    page.head.not_real.click()
    store = window.ctx.store
    settle(app, lambda: sum(store.candidate(i).status == "dismissed" for i in ids) == 11)
    settle(app, lambda: page.model.rowCount() == 1)
    assert page.model.rows[0].quality == "high"


# ---- what one finding says -----------------------------------------------------------------------
def test_the_first_sentence_says_what_it_might_be_and_how_sure_we_are():
    from jbvbs.ui.names import opening

    for kind in CATEGORY_LABELS:
        texts = {}
        for q, word in (("high", "strong"), ("medium", "moderate"), ("low", "weak")):
            c = record(kind)
            c.quality = q
            texts[q] = opening(c)
            assert word in texts[q] and texts[q].count(".") <= 2, texts[q]
            assert not any(w in texts[q].lower() for w in ("confirmed", "proven", "discover", "%")), texts[q]
        assert len(set(texts.values())) == 3


def test_the_page_starts_with_the_sentence_and_folds_the_numbers(window, app):
    from PySide6.QtWidgets import QLabel
    from test_ui_results import bare

    from jbvbs.core.models import Measurement
    from jbvbs.ui.candidate_detail import Detail, MeasurementGrid
    from jbvbs.ui.kit import Fold
    from jbvbs.ui.names import opening

    _ds, _ids, page = three(window, app)
    c = bare(id=1, uid="ANO-000001", measurements=[Measurement("Test count", 3)], quality_reasons=["Test reason with 7 sigma"])
    page.detail.show_detail(Detail(c), {})
    settle(app)
    assert page.detail._lay.itemAt(0).widget().text() == opening(c)
    maths = [f for f in page.detail.findChildren(Fold) if f.head.text() == "Show the maths"][-1]  # the first is on its way out
    assert not maths.is_open
    grids = page.detail.findChildren(MeasurementGrid)
    assert grids and all(maths.isAncestorOf(g) for g in grids)
    reason = next(w for w in page.detail.findChildren(QLabel) if w.text() == "Test reason with 7 sigma")
    assert maths.isAncestorOf(reason)


def test_a_number_stands_right_beside_its_name(app):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel

    from jbvbs.core.models import Measurement
    from jbvbs.ui.candidate_detail import MeasurementGrid

    grid = MeasurementGrid([Measurement("Pixels", 3, "px"), Measurement("Frames with the same pixel raised", 0), Measurement("A name " * 12, 1)])
    for width in (320, 520, 1100):
        grid.resize(width, 300)
        grid.show()
        app.processEvents()
        for r in range(3):
            name, value = (grid.layout().itemAtPosition(2 * r, i).widget() for i in (0, 1))
            assert isinstance(name, QLabel)
            ink = name.mapTo(grid, name.rect().topRight()).x()  # names end at the right edge of their column
            assert name.alignment() & Qt.AlignmentFlag.AlignRight
            assert 0 < value.x() - ink <= 20 and value.x() < 280
    grid.close()


# ---- the picture of a trail ----------------------------------------------------------------------
LINE = {"type": "line", "x1": 100.0, "y1": 50.0, "x2": 2900.0, "y2": 1850.0}


def test_the_whole_trail_is_in_the_picture():
    from jbvbs.core.models import Sighting
    from jbvbs.ui.cutouts import window_of

    x0, y0, x1, y1 = window_of(Sighting(1, 1500.0, 950.0, shape=LINE), 3000, 2000)
    assert x0 < 100 and y0 < 50 and x1 > 2900 and y1 > 1850 and x0 >= 0 and y0 >= 0 and x1 <= 3000 and y1 <= 2000
    flat = {**LINE, "y1": 900.0, "y2": 900.0}
    x0, y0, x1, y1 = window_of(Sighting(1, 1500.0, 900.0, shape=flat), 3000, 2000)
    assert x1 - x0 > 2800 and y1 - y0 > 300, "a level trail still shows some sky above and below"


def test_a_large_piece_is_averaged_within_each_colour():
    """Index arithmetic: every pixel holds the number of its colour."""
    import numpy as np

    from jbvbs.ui.cutouts import averaged

    out = averaged(np.tile([[10, 20], [20, 30]], (40, 60)), "RGGB", 3, 5, 8)
    assert out.shape == (3, 10, 15)
    assert averaged(np.ones((80, 120)), None, 0, 0, 8).shape == (10, 15)
    shifted = averaged(np.tile([[20, 10], [30, 20]], (40, 60)), "RGGB", 1, 0, 8)
    assert [float(p.mean()) for p in shifted] == [10, 20, 30]


def test_the_thin_line_runs_beside_the_trail_and_can_be_turned_off(window, app):
    import math

    import numpy as np

    from jbvbs.ui import cutouts

    c = cutouts.Cutout("test", 1500, 950, 0, 0, np.ones((200, 300)), step=10, line=(100, 50, 2900, 1850))
    p = cutouts.Picture(c, np.zeros((200, 300), dtype=np.uint8), 300)
    x1, y1, x2, y2 = p.beside()
    along = math.hypot(2800, 1800) / 10
    assert abs(math.hypot(x2 - x1, y2 - y1) - along) < 2
    away = abs((x1 - 10) * 180 - (y1 - 5) * 280) / math.hypot(180, 280)
    assert 4 <= away <= 14, "beside the trail, never on it"

    strip = cutouts.CutoutStrip(window.ctx)
    strip._show([c])
    assert not strip.beside.isHidden() and strip.beside.isChecked()
    assert all(w.line_shown for w in strip.findChildren(cutouts.Picture))
    assert all(w.height() <= cutouts.TALL for w in strip.findChildren(cutouts.Picture))
    strip.beside.setChecked(False)
    assert not any(w.line_shown for w in strip.findChildren(cutouts.Picture))
    strip.beside.setChecked(True)
    strip._show([cutouts.Cutout("test", 2, 2, 0, 0, np.ones((6, 6)))])
    assert strip.beside.isHidden()
    strip.deleteLater()


# ---- uncertain lines -----------------------------------------------------------------------------
def uncertain_run(window, app, n_candidates):
    from test_ui import filled
    from test_ui_results import bare

    ds, store = filled(window, app, 2), window.ctx.store
    e = store.exposures(ds)[0]
    run = store.start_run(ds, "satellite", "0", {})
    items = [bare(category="satellite", title=f"Test trail {i}", dedupe_key=f"t{i}") for i in range(n_candidates)]
    store.save_candidates(ds, run, "satellite", items)
    line = {"file": e.name, "exposure_id": e.id, "x1": 1.0, "y1": 2.0, "x2": 90.0, "y2": 60.0, "length_px": 107.0, "width_px": 4.0,
            "sigma": 11.0, "required_sigma": 10.5, "share_in_other_exposures": None, "why": "Test reason"}  # fmt: skip
    store.finish_run(run, "completed", tables={"uncertain": [line, {**line, "x1": 5.0}]}, warnings=["3 trails is an unlikely number. Test"])
    window.ctx.data_changed.emit()
    return ds, open_page(window, app, "candidates")


def test_uncertain_lines_are_counted_and_shown_only_when_asked_for(window, app):
    _ds, page = uncertain_run(window, app, 1)
    assert page.model.rowCount() == 1 and page.uncertain.text() == "Show uncertain ones (2)" and not page.uncertain.isChecked()
    assert "unlikely number" in page.warning.text() and not page.warning.isHidden()
    page.uncertain.setChecked(True)
    assert page.model.rowCount() == 3 and [c.uid for c in page.model.rows[1:]] == [None, None]
    page._select([1])
    settle(app)
    assert "too uncertain" in page.detail._lay.itemAt(0).widget().text()
    assert page.head.not_real.isHidden() and page.head.reviewed.isHidden() and not page.export.isEnabled()
    page._select([0, 1])  # a decision about both only concerns the numbered one
    page._set_status("reviewed")
    settle(app, lambda: window.ctx.store.candidates()[0].status == "reviewed")
    page.uncertain.setChecked(False)
    assert page.model.rowCount() == 1


def test_uncertain_lines_can_be_seen_when_nothing_else_was_found(window, app):
    _ds, page = uncertain_run(window, app, 0)
    assert not page.is_empty and page.model.rowCount() == 0
    page.uncertain.setChecked(True)
    assert page.model.rowCount() == 2
