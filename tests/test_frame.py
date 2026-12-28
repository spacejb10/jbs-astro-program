# ruff: noqa: F811  (pytest fixtures are imported by name)
"""The window around the pages: themes, remembered state, dialogs and start-up. No observational data involved."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton
from test_ui import app, modules, settle, window  # noqa: F401  (fixtures)

from jbvbs.core import paths, settings
from jbvbs.core.store import Store
from jbvbs.ui import app as start
from jbvbs.ui import kit, palettes, registry, theme, widgets


@pytest.fixture(autouse=True)
def default_theme():
    yield
    theme.use(palettes.DEFAULT)
    if QApplication.instance():
        theme.apply(QApplication.instance())


def test_a_theme_reaches_every_page_and_is_remembered(window, app):
    window.navigate("settings")
    page = window.pages["settings"]
    page.theme_cards["light"].click()
    settle(app, lambda: theme.current.key == "light")
    assert settings.load().theme == "light" and window.current_key == "settings"
    assert window.pages["settings"] is not page  # built again, so nothing keeps an old colour
    for entry in registry.PAGES:
        window.navigate(entry.key)
        settle(app)
        assert window.stack.currentWidget() is window.pages[entry.key], entry.key
    assert QApplication.instance().palette().window().color().name().upper() == palettes.LIGHT.BG


def test_window_state_is_remembered(window, app):
    window.navigate("reports")
    kit.remember("test.choice", 7)
    window._save_state()
    s = settings.load()
    assert s.window and s.ui["test.choice"] == 7


def test_settings_does_not_show_the_dataset_chooser():
    assert not registry.uses_dataset("settings") and registry.uses_dataset("viewer")


@pytest.mark.parametrize("danger", [True, False])
def test_enter_never_confirms_something_dangerous(app, danger):
    d = widgets.Dialog(None, "Remove it?", "Test", "Remove", danger=danger)

    focused = []

    def press():
        focused.append(d.focusWidget())
        QTest.keyClick(d.focusWidget() or d, Qt.Key.Key_Return)

    QTimer.singleShot(50, press)
    QTimer.singleShot(3000, d.reject)  # a test must not wait for ever
    assert bool(d.exec()) is not danger
    assert (focused[0] is d.ok) is not danger


def test_choose_gives_the_key_of_the_button(app, monkeypatch):
    def press():
        dialog = QApplication.activeModalWidget()
        next(b for b in dialog.findChildren(QPushButton) if b.text() == "Second").click()

    QTimer.singleShot(50, press)
    assert widgets.choose(None, "Test", "Test", ("a", "First"), ("b", "Second"), ("c", "Third")) == "b"


def test_a_missing_database_is_never_replaced_silently(app, app_home, monkeypatch):
    assert paths.lost_database() is None  # a new installation
    Store().close()
    assert paths.lost_database() is None
    backup = app_home / "backups" / "investigations 1.sqlite3"
    backup.parent.mkdir(exist_ok=True)
    backup.write_bytes(paths.database().read_bytes())
    paths.database().unlink()
    assert paths.lost_database() == [backup]

    asked = []

    def answer(key):
        def choose(_parent, title, _text, *options):
            asked.append([k for k, _ in options])
            return key

        monkeypatch.setattr(start, "choose", choose)

    answer(None)
    assert not start.database_agreed() and not paths.database().exists()
    answer("restore")
    assert start.database_agreed() and paths.database().read_bytes() == backup.read_bytes()
    assert asked[-1][0] == "restore"
    paths.database().unlink()
    backup.write_bytes(b"not a database")
    answer("new")
    assert start.database_agreed() and asked[-1] == ["open", "new", "quit"]


def test_panel_replaces_the_page_where_both_do_not_fit(app):
    panel = kit.SidePanel()
    panel.add("one", "One", widgets.label("x"))
    main = widgets.label("main")
    host = kit.PanelHost(main, panel, replace_below=700)
    host.resize(1000, 400)
    host.show()
    panel.open("one")
    app.processEvents()
    assert main.isVisible() and panel.width() == theme.PANEL_W
    host.resize(600, 400)
    app.processEvents()
    assert not main.isVisible() and panel.width() == 600
    panel.close_panel()
    assert main.isVisible() and not panel.isVisible()
