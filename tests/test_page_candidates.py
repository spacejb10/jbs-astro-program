# ruff: noqa: F811  (pytest fixtures are imported by name)
"""The candidates page. All records are bookkeeping rows without any image or measurement behind them. The one star is a
real one with its real catalogue entries, see test_identity_pages.py."""

from test_identity_pages import NSV_2175, record
from test_ui import app, modules, settle, window  # noqa: F401  (fixtures)
from test_ui_results import open_page, store_bare

from jbvbs.catalogues.identity import CLASSES
from jbvbs.core.models import CATEGORY_LABELS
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
