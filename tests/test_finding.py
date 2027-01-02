"""Finding your way: the search, the lists on the tiles, the groups of the menu, the line that explains a page."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.catalogues import events
from jbvbs.ui import features, icons, lunar, planetary, radio, registry, sections, solar
from jbvbs.ui.finder import FEATURE, Finder
from jbvbs.ui.settings_page import SettingsPage

VIEWS = {"planetary": planetary.CHIPS, "solar": solar.CHIPS, "lunar": lunar.CHIPS, "radio": radio.CHIPS}


def titles(text):
    return [f.title for f in features.search(text)]


# ---- what can be found ---------------------------------------------------------------------------
def test_every_page_view_and_module_can_be_found():
    from jbvbs.engines.registry import ENGINES

    listed = [(f.page, v) for f in features.FEATURES for v in (f.args.get("view"), f.args.get("engine")) if v]
    assert {p.key for p in registry.PAGES} == {f.page for f in features.FEATURES}
    for page, chips in VIEWS.items():
        assert {k for k, _ in chips} == {v for p, v in listed if p == page}, page
    assert {k for k, _ in SettingsPage.CATEGORIES} == {v for p, v in listed if p == "settings"}
    assert {*ENGINES, "modules", "runs"} == {v for p, v in listed if p == "analysis"}


def test_the_names_differ_and_every_page_is_explained():
    names = [f.title for f in features.FEATURES]
    assert len(set(names)) == len(names) and all(f.about for f in features.FEATURES)
    assert all(p.about.endswith(".") and len(p.about) <= 100 for p in registry.PAGES) and "help" in icons.names()
    assert set(registry.KEYS) == {p.key for p in registry.PAGES} and len(set(registry.KEYS.values())) == len(registry.KEYS)


@pytest.mark.parametrize(
    ("text", "first"),
    [
        ("moon craters", "The Moon tonight"), ("aurora", "Flares and aurora chance"), ("northern lights", "Flares and aurora chance"),
        ("meteor shower", "Meteor showers and radio storms"), ("dark mode", "Change the colours"), ("ISS", "ISS in front of the Sun"),
        ("how do I import my subs?", "Import exposures"), ("asteroid", "Find asteroids and comets"), ("satelite", "Find satellites"),
        ("Saturn's rings", "Saturn and its rings"), ("pdf", "Reports"), ("where do I set my location", "Set my place"),
        ("pulsars", "Pulsars"), ("which galaxy is this", "Find galaxies and nebulae in my picture"),
    ],
)  # fmt: skip
def test_ordinary_words_find_the_right_place(text, first):
    assert titles(text)[0] == first


def test_searches_that_find_several_nothing_or_everything():
    assert {"Solar eclipses", "Moon events and lunar eclipses"} <= set(titles("when is the next eclipse"))
    assert titles("xyzzy qwrt") == [] and len(titles("")) == len(titles("  ?! ")) == len(features.FEATURES)


def test_nothing_leads_to_a_page_that_is_not_there(monkeypatch):
    monkeypatch.setattr(registry, "PAGES", tuple(p for p in registry.PAGES if p.key != "radio"))
    assert titles("pulsars") == [] and all(f.page != "radio" for f in features.shown())


# ---- the search window -----------------------------------------------------------------------------
def test_type_choose_and_open(window, app, monkeypatch):  # noqa: F811
    def use(self):
        self.show()
        QTest.keyClicks(self.field, "eclipse")
        shown = [self.list.item(i).data(FEATURE).title for i in range(self.list.count())]
        assert self.list.currentRow() == 0 and not self.none.isVisible()
        for _ in range(shown.index("Solar eclipses")):
            QTest.keyClick(self.field, Qt.Key.Key_Down)
        QTest.keyClick(self.field, Qt.Key.Key_Return)
        return self.result()

    monkeypatch.setattr(Finder, "exec", use)
    window._find.click()
    settle(app)
    assert window.current_key == "solar" and window.pages["solar"].chips.key == "eclipses"
    window.navigate("home")
    monkeypatch.setattr(Finder, "exec", lambda self: 0)  # closed without a choice
    window.pages["home"].find.click()
    assert window.current_key == "home"


def test_empty_it_lists_everything_in_groups(window, app):  # noqa: F811
    f = Finder(window)
    f.show()
    heads = [f.list.item(i).text() for i in range(f.list.count()) if f.list.item(i).data(FEATURE) is None]
    assert heads == [registry.IMAGES, registry.CHANGES, registry.SKY, "Settings"]
    assert f.list.count() == len(features.FEATURES) + 4 and f.list.currentItem().data(FEATURE).page == "home"
    QTest.keyClick(f.field, Qt.Key.Key_Down)
    assert f.list.currentItem().data(FEATURE).page == "variables"
    QTest.keyClick(f.field, Qt.Key.Key_Down)
    assert f.list.currentItem().data(FEATURE).page == "earlier"
    QTest.keyClick(f.field, Qt.Key.Key_Down)
    assert f.list.currentItem().data(FEATURE).title == "Dashboard"  # the heading between them is stepped over
    f.field.setText("xyzzy")
    assert f.none.isVisible() and f.list.count() == 0
    QTest.keyClick(f.field, Qt.Key.Key_Return)
    assert f.isVisible() and f.chosen is None
    f.close()


@pytest.mark.parametrize("f", [x for x in features.FEATURES if x.args], ids=lambda f: f.title)
def test_every_entry_opens_what_it_says(window, app, modules, monkeypatch, f):  # noqa: F811
    from jbvbs.engines.registry import ENGINES
    from jbvbs.ui.datasets import DatasetsPage
    from jbvbs.ui.engine_info import EngineInfo

    modules += [EngineInfo(k, k, "0", "Test", "Test", 1, ()) for k in ENGINES if k not in {m.key for m in modules}]
    asked = []
    monkeypatch.setattr(DatasetsPage, "import_folder", lambda self: asked.append(1))
    window.navigate(f.page, **f.args)
    page = window.pages[f.page]
    view = f.args.get("view")
    if f.page in VIEWS:
        assert page.chips.key == view
    elif f.page == "deepsky":
        settle(app)
        assert page.view.key == view and page.picker.isVisibleTo(page) == (view == "targets")
    elif f.page == "settings":
        assert page.CATEGORIES[page.stack.currentIndex()][0] == view
    elif f.page == "analysis":
        settle(app, lambda: bool(page.engines))
        settle(app)
        assert page.chooser.key == ("runs" if view == "runs" else "modules")
        if "engine" in f.args:
            assert page.shown_module == f.args["engine"]
    else:
        settle(app, lambda: bool(asked))


# ---- the tiles ------------------------------------------------------------------------------------
def test_tiles_open_what_is_inside(window, app):  # noqa: F811
    tiles = {t.section.title: t for t in window.pages["home"].tiles}
    for t in tiles.values():
        assert 2 <= len(t.links) <= 4 and all(b.geometry().bottom() < t.height() and b.geometry().right() < t.width() for b in t.links)
        for link in t.section.inside:
            assert registry.has(link.page)
            known = [k for k, _ in VIEWS.get(link.page, [])]
            assert not known or link.args["view"] in known
            assert "kind" not in link.args or link.args["kind"] in events.KINDS
    QTest.mouseClick(tiles["Lunar"].links[3], Qt.MouseButton.LeftButton)
    assert window.current_key == "lunar" and window.pages["lunar"].chips.key == "dark"  # not the page the tile itself opens
    window.navigate("home")
    QTest.mouseClick(tiles["Sky events"].links[0], Qt.MouseButton.LeftButton)
    settle(app)
    assert window.current_key == "events"


def test_a_placeholder_lists_nothing():
    from jbvbs.ui.home import Tile

    assert Tile(sections.Section("New", "Test", "sun", "", (sections.Link("A", "viewer"),))).links == []


# ---- the menu and the line --------------------------------------------------------------------------
def test_groups_can_be_closed_and_stay_closed(window, app):  # noqa: F811
    window.resize(1280, 760)
    settle(app)
    head = window._nav_heads[registry.SKY]
    head.click()
    assert not window._nav_buttons["lunar"].isVisible() and window._nav_buttons["viewer"].isVisible() and "closed" in head.accessibleName()
    window.navigate("lunar")
    assert window._nav_buttons["lunar"].isVisible() and not window._nav_buttons["solar"].isVisible()  # where you are is always shown
    window.set_theme("light")
    settle(app)
    assert not window._nav_buttons["solar"].isVisible()
    window.resize(860, 480)
    settle(app)
    assert window._nav_buttons["solar"].isVisible()  # no headings there, so nothing may be hidden
    window.resize(1280, 760)
    settle(app)
    window._nav_heads[registry.SKY].click()
    assert window._nav_buttons["solar"].isVisible()
    window.set_theme("midnight")


@pytest.mark.parametrize("size", [(1080, 690), (1280, 700), (860, 480), (1920, 1080)])
def test_the_whole_menu_fits(window, app, size):  # noqa: F811
    window.resize(*size)
    settle(app)
    assert (window.width(), window.height()) == size
    all_of_it = [window._find, *window._nav_buttons.values(), *(window._nav_heads.values() if window._nav_wide else ())]
    boxes = sorted((w.geometry() for w in all_of_it), key=lambda g: g.y())
    assert all(w.isVisible() and w.height() >= 18 for w in all_of_it)
    assert all(a.bottom() < b.y() for a, b in zip(boxes, boxes[1:], strict=False)) and boxes[-1].bottom() <= window.nav.height()


def test_the_line_explains_each_page_until_closed(window, app):  # noqa: F811
    assert not window._about.isVisible()  # Home explains itself
    window.navigate("candidates")
    assert window._about.isVisible() and window._about_text.text() == registry.entry("candidates").about and not window._what.isVisible()
    window._toggle_about()
    window.navigate("solar")
    assert not window._about.isVisible() and window._what.isVisible() and "Sun" in window._what.toolTip() + window._title.toolTip()
    window._what.click()
    assert window._about.isVisible() and "Sun" in window._about_text.text()
