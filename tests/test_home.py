"""Home screen: greeting, the question for a name, the line of facts, and the tiles."""

import json

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from test_ui import app, discard, filled, modules, settle, window  # noqa: F401

from jbvbs.core import paths, settings
from jbvbs.core.models import Status
from jbvbs.ui import greeting, icons, registry, sections, theme
from jbvbs.ui.window import MainWindow


@pytest.mark.parametrize(
    ("hour", "part"),
    [(0, "evening"), (4, "evening"), (5, "morning"), (11, "morning"), (12, "afternoon"), (17, "afternoon"), (18, "evening"), (23, "evening")],
)
def test_greeting_follows_the_clock_and_the_name(hour, part):
    assert greeting.greeting("", hour) == f"Good {part}"
    assert greeting.greeting("Test", hour) == f"Good {part}, Test"


def test_names_are_tidied():
    assert greeting.clean_name("  A \n  B ") == "A B" and greeting.clean_name("   ") == ""
    assert len(greeting.clean_name("x" * 200)) == greeting.MAX_NAME


def test_late_lines_only_late_at_night():
    assert [h for h in range(24) if greeting.late_lines(h)] == [0, 1, 2, 3, 4, 23]


def test_facts_say_what_is_stored_and_nothing_else(window, app):  # noqa: F811
    store = window.ctx.store
    assert greeting.facts(store) == ["No exposures imported yet"]
    ds = filled(window, app, 3)
    known = [(e.exposure_s, e.date_obs) for e in store.exposures(ds)]
    said = greeting.facts(store)
    assert not any("candidate" in t for t in said)
    assert any(t.startswith("3 exposures") for t in said) or not any(e.is_light for e in store.exposures(ds))
    assert ("of light in total" in " ".join(said)) == all(s is not None for s, _ in known)


def test_facts_count_new_candidates(window, monkeypatch):  # noqa: F811
    def count(n):
        monkeypatch.setattr(window.ctx.store, "candidates", lambda status=None: [None] * (n if status == Status.NEW else 0))
        return [t for t in greeting.facts(window.ctx.store) if "waiting" in t]

    assert count(0) == [] and count(1) == ["1 candidate is waiting"] and count(70) == ["70 candidates are waiting"]


def test_the_application_opens_at_home_and_asks_once(window, app, store, modules):  # noqa: F811
    page = window.pages["home"]
    assert window.current_key == "home" and page.question.isVisible() and "," not in page.hello.text()
    page.name.setText("  <b>Test</b>  ")
    page.save.click()
    assert page.hello.text().endswith(", <b>Test</b>") and page.hello.textFormat() == Qt.TextFormat.PlainText
    assert not page.question.isVisible()
    assert json.loads(paths.settings_file().read_text(encoding="utf-8"))["user_name"] == "<b>Test</b>"
    again = MainWindow(store, settings.load())
    try:
        again.show()
        assert again.pages["home"].hello.text() == page.hello.text() and not again.pages["home"].question.isVisible()
    finally:
        discard(app, again)


def test_skipping_leaves_the_name_out(window):  # noqa: F811
    page = window.pages["home"]
    page.name.setText("half typed")
    page.skip.click()
    s = settings.load()
    assert s.user_name == "" and s.name_asked and not page.question.isVisible() and "," not in page.hello.text()


def test_the_name_can_be_changed_in_settings(window, app):  # noqa: F811
    window.navigate("settings")
    field = window.pages["settings"].name
    field.setText(" Other  name ")
    field.editingFinished.emit()
    assert settings.load().user_name == "Other name"
    window.navigate("home")
    assert window.pages["home"].hello.text().endswith(", Other name") and not window.pages["home"].question.isVisible()
    window.navigate("settings")
    field.setText("")
    field.editingFinished.emit()
    window.navigate("home")
    assert "," not in window.pages["home"].hello.text()


def test_the_line_changes(window, app, monkeypatch):  # noqa: F811
    page = window.pages["home"]
    monkeypatch.setattr(greeting, "late_lines", lambda _h: [])
    page._have_facts(["one", "two"])
    first = page.line.text()
    page._next_line()
    assert {first, page.line.text()} == {"one", "two"}
    page._have_facts([])
    assert page.line.text() == ""


def test_tiles_open_their_sections_and_placeholders_do_nothing(window, app):  # noqa: F811
    tiles = {t.section.title: t for t in window.pages["home"].tiles}
    assert list(tiles) == ["Variables & Transits", "Tonight", "Sky events", "Deep Sky", "Planetary", "Solar", "Lunar", "Radio"]
    for title, t in tiles.items():
        assert t.section.icon in icons.names() and t.section.ready == t.isEnabled()
        if not t.section.ready:
            assert "(placeholder)" in t.accessibleName() and t.focusPolicy() == Qt.FocusPolicy.NoFocus
            QTest.mouseClick(t, Qt.MouseButton.LeftButton)
            assert window.current_key == "home", title
    tiles["Sky events"].setFocus()
    QTest.keyClick(tiles["Sky events"], Qt.Key.Key_Return)
    assert window.current_key == "events"
    window._nav_buttons["home"].click()
    assert window.current_key == "home"
    tiles["Variables & Transits"].click()
    assert window.current_key == "dashboard"


def test_one_switch_hides_all_placeholders_and_a_page_makes_one_real(monkeypatch):
    monkeypatch.setattr(sections, "SHOW_PLACEHOLDERS", False)
    assert [s.title for s in sections.shown()] == ["Variables & Transits", "Tonight", "Sky events", "Deep Sky", "Planetary", "Solar", "Lunar", "Radio"]
    monkeypatch.setattr(sections, "SECTIONS", (*sections.SECTIONS, sections.Section("New", "Test", "sun", "viewer")))
    assert sections.shown()[-1].title == "New"


@pytest.mark.parametrize(("width", "columns"), [(860, 3), (1920, 4)])
def test_more_columns_when_there_is_room(window, app, width, columns):  # noqa: F811
    window.resize(width, 700)
    settle(app)
    grid = window.pages["home"].grid
    assert grid.columns == columns
    last = grid.tiles[-1].geometry()
    assert last.right() <= grid.width() and last.bottom() <= grid.height()


@pytest.mark.parametrize("size", [(860, 480), (1920, 1080)])
def test_the_home_button_is_always_there(window, app, size):  # noqa: F811
    window.resize(*size)
    for e in registry.PAGES:
        window.navigate(e.key)
        settle(app)
        b = window._nav_buttons["home"]
        assert b.isVisible() and window.nav.rect().contains(b.geometry()) and min(x.height() for x in window._nav_buttons.values()) >= 25  # 19 buttons share 480 pixels


def test_the_navigation_never_makes_a_low_window_taller(window, app):  # noqa: F811
    window.resize(1200, 560)
    settle(app)
    assert (window.width(), window.height()) == (1200, 560) and not window._nav_wide
    window.resize(1200, 700)
    settle(app)
    assert window._nav_wide


def test_numbers_of_the_other_pages_stay_the_same():
    keys = {e.key: k for e, k in MainWindow._shortcuts()}
    assert keys["events"] == "Ctrl+9" and keys["tonight"] == "Ctrl+T" and keys["analysis"] == "Ctrl+5" and keys["home"] == "Alt+Home" and keys["deepsky"] == "Ctrl+G" and keys["planetary"] == "Ctrl+P" and keys["solar"] == "Ctrl+U" and keys["lunar"] == "Ctrl+L" and keys["dashboard"] == "Ctrl+1" and keys["settings"] == "Ctrl+0"


def test_a_new_theme_keeps_the_name(window, app):  # noqa: F811
    window.pages["home"].name.setText("Test")
    window.pages["home"].save.click()
    window.set_theme("light")
    settle(app)
    assert theme.current.key == "light" and window.pages["home"].hello.text().endswith(", Test")
    window.set_theme("midnight")


# ---- pages made ready ahead of the first click -----------------------------------------------------
def test_pages_are_made_ready_in_quiet_moments(window, app, monkeypatch):  # noqa: F811
    from jbvbs.solar import online
    from jbvbs.ui import warm

    monkeypatch.setattr(warm, "QUIET", 0.0)
    monkeypatch.setattr(warm, "AFTER_OPENING", 0.0)
    asked = []
    monkeypatch.setattr(online, "fetch", lambda *_a, **_k: asked.append(1) or {})
    window.navigate("home")
    window.warm_up()
    settle(app, lambda: set(window.pages) == {e.key for e in registry.PAGES}, 60)
    assert window.current_key == "home" and window.stack.currentWidget() is window.pages["home"] and not asked
    ready = window.pages["planetary"]
    window.navigate("planetary")
    assert window.pages["planetary"] is ready and ready.isVisible()


def test_nothing_is_made_ready_while_the_mouse_moves(window, app, monkeypatch):  # noqa: F811
    from jbvbs.ui import warm

    w = warm.Warmer(window)
    w.todo = warm.order()
    assert w.todo[0] == "dashboard" and registry.HOME not in w.todo
    before = set(window.pages)
    w._since = 0.0
    window.opened_at = 0.0
    w._mouse = w._mouse + type(w._mouse)(5, 5)
    w._step()
    assert set(window.pages) == before and not w.loaded


def test_what_a_worker_loads_ahead_does_not_use_qt():
    import subprocess
    import sys

    from jbvbs.ui.warm import LIBRARIES

    code = f"import sys, importlib; [importlib.import_module(n) for n in {LIBRARIES!r}]; print([m for m in sys.modules if 'PySide' in m])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True).stdout.strip() == "[]"


def test_the_clouds(window, app):  # noqa: F811
    """One switch in Settings brings them; clicks go through them, and they go away again."""
    from jbvbs.ui import clouds

    window.navigate("settings", view="application")
    page = window.pages["settings"]
    assert not page.cloudy.isChecked() and clouds.over(window) is None
    page.cloudy.setChecked(True)
    sky = clouds.over(window)
    assert len(sky.clouds) == clouds.MANY
    app.processEvents()
    for c, _ in sky.clouds:
        assert window.childAt(c.geometry().center()) is not c  # what lies below is clicked
    for panel in sky.panels:
        assert panel.isVisible() and window.rect().contains(panel.geometry())
        assert window.childAt(panel.geometry().center()) is not panel
    assert all("minstfarlig" in panel.title for panel in (sky.guiding, sky.tilt))  # never to be taken for real
    assert sky.crash.clip.isValid() and sky.crash.clip.frameCount() == 54 and not sky.crash.geometry().intersects(sky.guiding.geometry())
    before = [c.x() for c, _ in sky.clouds]
    window.isActiveWindow = lambda: True
    sky.drift()
    assert [c.x() for c, _ in sky.clouds] != before
    assert sky.crash.clip.state() == sky.crash.clip.MovieState.Running
    panels = sky.panels
    page.cloudy.setChecked(False)
    assert not any(p.isVisible() for p in panels)
    assert clouds.over(window) is None
