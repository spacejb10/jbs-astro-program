"""Looking for a new version. GitHub's answers are written here; nothing goes over the network and no installer is started."""

import hashlib
import json
from types import SimpleNamespace

import pytest
from test_ui import app, modules, settle, window  # noqa: F401  (fixtures)

from jbvbs import __version__
from jbvbs.core import settings, updates

FILE = b"not a real installer " * 5000
NEW = "99.0.1"


def answer(version=NEW, data=FILE, **changes):
    asset = {
        "name": f"JBAP.Setup.{version}.exe", "state": "uploaded", "size": len(data), "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
        "browser_download_url": f"{updates.PROJECT}/releases/download/v{version}/JBAP.Setup.{version}.exe", **changes,
    }  # fmt: skip
    return json.dumps({"tag_name": f"v{version}", "draft": False, "prerelease": False, "assets": [asset]})


def sends(data):
    return lambda _url: (data[i : i + 1000] for i in range(0, len(data), 1000))


@pytest.mark.parametrize(("theirs", "mine", "result"), [
    ("1.9.2", "1.9.1", True), ("1.10.0", "1.9.9", True), ("1.9.1", "1.9.1", False), ("1.9.0", "1.9.1", False), ("nonsense", "1.9.1", False),
])  # fmt: skip
def test_which_version_is_newer(theirs, mine, result):
    assert updates.newer(updates.Release(theirs), mine) is result


def test_the_answer_is_read():
    r = updates.read(answer())
    assert (r.version, r.size) == (NEW, len(FILE)) and r.url and r.page.endswith("/releases/tag/v" + NEW)


@pytest.mark.parametrize("changes", [
    {"digest": None}, {"digest": "md5:123"}, {"name": "other.exe"}, {"state": "new"}, {"size": 0}, {"size": 10**10},
    {"browser_download_url": "https://github.com/someone-else/jbs-astro-program/releases/download/x.exe"},
    {"browser_download_url": updates.PROJECT.replace("https", "http") + "/releases/download/x.exe"},
])  # fmt: skip
def test_an_installer_that_cannot_be_checked_is_not_offered(changes):
    r = updates.read(answer(**changes))
    assert r.version == NEW and r.url == ""
    with pytest.raises(updates.UpdateError):
        updates.download(r, get=sends(FILE))


@pytest.mark.parametrize("text", ["", "<html>", "[]", "{}", '{"tag_name": "latest"}', '{"tag_name": "v9.9.9", "prerelease": true}', '{"tag_name": 5}'])
def test_nonsense_is_an_error(text):
    with pytest.raises(updates.UpdateError):
        updates.latest(sends(text.encode()))


def test_only_github_may_send_the_file():
    ok = updates._allowed
    assert ok(updates.QUESTION) and ok("https://release-assets.githubusercontent.com/x")
    for url in ("http://github.com/x", "https://github.com.evil.invalid/x", "https://evilgithubusercontent.com/x", "https://user@evil.invalid/github.com", "file:///x"):
        assert not ok(url), url


def test_the_question_tells_nothing_about_the_user():
    asked = []
    updates.latest(lambda url: asked.append(url) or iter([answer().encode()]))
    assert asked == [updates.QUESTION] and "?" not in updates.QUESTION
    assert __version__ not in updates.USER_AGENT and "JB" not in updates.USER_AGENT


def test_download_is_checked_and_used_again(app_home):
    r, seen = updates.read(answer()), []
    path = updates.download(r, seen.append, get=sends(FILE))
    assert path.read_bytes() == FILE and path.is_relative_to(app_home) and seen[-1] == 1.0
    assert updates.download(r, get=lambda _url: pytest.fail("fetched twice")) == path
    path.write_bytes(FILE[:-1] + b"X")  # damaged since: fetched again
    assert updates.download(r, get=sends(FILE)).read_bytes() == FILE


@pytest.mark.parametrize("data", [FILE[:-1] + b"X", FILE[:-5], FILE + b"more", b""])
def test_a_wrong_download_is_deleted(data):
    with pytest.raises(updates.UpdateError, match="damaged"):
        updates.download(updates.read(answer()), get=sends(data))
    assert list(updates.folder().iterdir()) == []


def test_stop_and_full_disk_leave_nothing(monkeypatch):
    r = updates.read(answer())
    with pytest.raises(updates.Stopped):
        updates.download(r, stop=lambda: True, get=sends(FILE))
    monkeypatch.setattr(updates.shutil, "disk_usage", lambda _p: type("U", (), {"free": len(FILE)}))
    with pytest.raises(updates.UpdateError, match="room"):
        updates.download(r, get=sends(FILE))
    assert list(updates.folder().iterdir()) == []


def test_a_changed_installer_is_never_started(monkeypatch):
    started = []
    monkeypatch.setattr("os.startfile", lambda *a, **k: started.append(a), raising=False)
    r = updates.read(answer())
    path = updates.download(r, get=sends(FILE))
    updates.start(path, r)
    assert started == [(path,)]
    path.write_bytes(b"X" * len(FILE))
    with pytest.raises(updates.UpdateError):
        updates.start(path, r)
    assert len(started) == 1 and not path.exists()


def test_old_installers_are_tidied_away():
    updates.tidy()  # nothing there yet
    updates.folder().mkdir()
    for name in (f"JBAP Setup {__version__}.exe", "JBAP Setup 1.0.0.exe", f"JBAP Setup {NEW}.part", f"JBAP Setup {NEW}.exe", "mine.txt"):
        (updates.folder() / name).write_text("x")
    updates.tidy()
    assert {p.name for p in updates.folder().iterdir()} == {f"JBAP Setup {NEW}.exe", "mine.txt"}


# ---- in the window -----------------------------------------------------------------------------------------------
@pytest.fixture
def github(monkeypatch):
    asked = []
    monkeypatch.setattr(updates, "latest", lambda: asked.append(1) or updates.read(answer()))
    return asked


def test_it_asks_once_and_does_nothing_before_the_answer(app, window, github):  # noqa: F811
    u, cfg = window.ctx.updates, window.ctx.settings
    cfg.name_asked = False
    u.begin()
    assert u._message is None  # Home is still asking for the name
    cfg.name_asked = True
    u.begin()
    settle(app)
    assert not github and "Shall this program look" in u._banner.text.text()
    u.allow(False)
    u.begin()
    settle(app)
    assert not github and u._message is None and settings.load().update_asked and not settings.load().update_checks


def test_from_notice_to_installer(app, window, github, monkeypatch):  # noqa: F811
    u = window.ctx.updates
    monkeypatch.setattr(updates, "is_installed", lambda: True)
    real = updates.download
    monkeypatch.setattr(updates, "download", lambda r, p, s: real(r, p, s, sends(FILE)))
    started, closed = [], []
    monkeypatch.setattr(updates, "start", lambda path, r: started.append(path))
    u.close_wanted.disconnect()
    u.close_wanted.connect(lambda: closed.append(1))
    u.allow(True)
    settle(app, lambda: u.release is not None)
    assert NEW in u._banner.text.text() and not started
    window.set_theme("light")  # the message survives a new look
    assert NEW in u._banner.text.text()
    window.set_theme("dark")
    u.update()
    settle(app, lambda: not u.busy)
    assert "is ready" in u._banner.text.text() and not started
    monkeypatch.setattr(window.ctx.jobs, "current", SimpleNamespace(label="Test job"))
    u._message[2][0][1]()
    assert not started and "still running" in u._banner.text.text()
    monkeypatch.setattr(window.ctx.jobs, "current", None)
    u._message[2][0][1]()
    assert len(started) == 1 and closed == [1]


def test_a_copy_without_installer_gets_the_page(app, window, github):  # noqa: F811
    u = window.ctx.updates
    u.check()
    settle(app, lambda: u.release is not None)
    assert [title for title, _ in u._message[2]] == ["Open the download page"]


def test_being_offline_is_only_said_in_settings(app, window, monkeypatch):  # noqa: F811
    def broken():
        raise updates.UpdateError("GitHub could not be reached.")

    monkeypatch.setattr(updates, "latest", broken)
    u = window.ctx.updates
    window.navigate("settings", view="application")
    u.check()
    settle(app, lambda: not u.busy)
    page = window.pages["settings"]
    assert u._message is None and page.update_state.text() == "GitHub could not be reached." and page.look.isEnabled()


def test_the_switch_in_settings_answers_the_question(app, window, github):  # noqa: F811
    window.ctx.settings.name_asked = True
    window.ctx.updates.begin()
    window.navigate("settings", view="application")
    window.pages["settings"].update_checks.setChecked(True)
    assert window.ctx.updates._message is None
    assert settings.load().update_checks and settings.load().update_asked
