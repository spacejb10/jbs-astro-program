"""Renaming and clearing datasets. The exposures are bookkeeping rows without images."""

from __future__ import annotations

import pytest
from test_ui import app, modules, rows, settle, window  # noqa: F401

from jbvbs.core import forget, paths
from jbvbs.ui import dataset_manager as dm


def made(store, name, n=2):
    ds = store.create_dataset(name)
    store.add_exposures(ds, rows(n))
    return ds


def with_run(store, ds):
    run = store.start_run(ds, "satellite", "1", {})
    folder = paths.runs_dir() / f"run{run:06d}"
    folder.mkdir(parents=True)
    (folder / "x.txt").write_text("x")
    return folder


def test_removing_takes_the_leftovers_along_and_nothing_else(store):
    a, b = made(store, "A"), made(store, "B")
    gone, stays = with_run(store, a), with_run(store, b)
    cached = paths.cache_dir() / "measured.bin"
    cached.write_text("x")
    assert forget.datasets(store, [a]) == []
    assert [d.name for d in store.datasets()] == ["B"] and len(store.exposures(b)) == 2
    assert not gone.exists() and stays.exists() and cached.exists()
    forget.datasets(store, [b])
    assert store.datasets() == [] and not stays.exists() and not cached.exists()


def test_a_new_dataset_does_not_inherit_an_old_log(store):
    a = made(store, "A")
    assert store.history(a, limit=10)
    forget.datasets(store, [a])
    again = store.create_dataset("New")
    assert again == a  # the number is given out again
    assert [h.action for h in store.history(again, limit=10)] == ["dataset created"]


def test_all_or_nothing(store, monkeypatch):
    a, b = made(store, "A"), made(store, "B")

    def ids():
        yield a
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        store.delete_datasets(ids())
    assert {d.id for d in store.datasets()} == {a, b}


@pytest.fixture
def two(window, app):  # noqa: F811
    store = window.ctx.store
    ids = made(store, "Trial & error"), made(store, "Keep")
    window.ctx.data_changed.emit()
    window.ctx.set_dataset(ids[0])
    settle(app)
    return ids


def test_rename_and_remove_in_the_list(window, app, two, monkeypatch):  # noqa: F811
    store, asked = window.ctx.store, []
    monkeypatch.setattr(dm, "ask_text", lambda *a, submit, **k: submit("Better name") or "Better name")
    monkeypatch.setattr(dm, "confirm", lambda *a, **k: asked.append(a[1]) or True)
    d = dm.DatasetManager(window, window.ctx)
    assert not d.remove.isEnabled() and d.boxes[two[0]].text() == "Trial && error"
    d.renames[two[0]].click()
    assert store.dataset(two[0]).name == "Better name" == d.boxes[two[0]].text()
    d.boxes[two[0]].click()
    assert d.remove.text() == "Remove 1 selected" and not d.all.isChecked()
    d.remove.click()
    settle(app, lambda: two[0] not in d.boxes)
    assert asked == ["Remove “Better name”?"] and list(d.boxes) == [two[1]]
    assert window.ctx.dataset_id == two[1]  # the open one was removed, so the other one is shown
    d.all.click()
    d.remove.click()
    settle(app, lambda: not d.boxes)
    assert store.datasets() == [] and window.ctx.dataset_id is None and not d.remove.isEnabled()


def test_clear_all_in_settings(window, app, two, monkeypatch):  # noqa: F811
    window.navigate("settings", view="storage")
    page = window.pages["settings"]
    answers = [False, True]
    monkeypatch.setattr(dm, "confirm", lambda *a, **k: answers.pop(0))
    page.clear_all.click()
    settle(app)
    assert len(window.ctx.store.datasets()) == 2
    page.clear_all.click()
    settle(app, lambda: not window.ctx.store.datasets())
    settle(app)
    assert window.ctx.store.datasets() == [] and not page.clear_all.isEnabled() and not page.manage.isEnabled()


def test_a_dataset_in_use_is_not_removed(window, two, monkeypatch):  # noqa: F811
    said = []
    monkeypatch.setattr(window.ctx.jobs, "active", lambda *a, **k: ["job"])
    monkeypatch.setattr(dm, "inform", lambda *a: said.append(a[1]))
    assert not dm.remove(window, window.ctx, window.ctx.store.datasets())
    assert said == ["One of these datasets is in use"] and len(window.ctx.store.datasets()) == 2
