"""What somebody new runs into first: importing nothing, a name for the data, results that no longer fit, and the search."""

from types import SimpleNamespace as N

from test_ui import app, modules, window  # noqa: F401

from jbvbs.core.models import Run
from jbvbs.ui import datasets, features, run_facts


def test_a_folder_without_exposures_changes_nothing(window, tmp_path, monkeypatch):  # noqa: F811
    said = []
    monkeypatch.setattr(datasets, "inform", lambda *a: said.append(a[1]))
    (tmp_path / "notes.txt").write_text("x")
    before = len(window.ctx.store.datasets())
    window.navigate("datasets")
    window.pages["datasets"].import_paths([str(tmp_path)])
    assert said == ["There is nothing to import here"] and len(window.ctx.store.datasets()) == before
    (tmp_path / "deep").mkdir()
    (tmp_path / "deep" / "a.fits").write_bytes(b"")
    assert not datasets.nothing_usable([str(tmp_path)])


def test_the_dataset_is_named_after_the_target(tmp_path):
    folder = tmp_path / "Crab night" / "Lights"
    folder.mkdir(parents=True)
    assert datasets.name_for([str(folder)]) == "Crab night"
    (folder / "Light_M 13_60.0s_0001.fit").write_bytes(b"")
    assert datasets.name_for([str(folder)]) == "M 13"
    (folder / "Light_M 42_60.0s_0001.fit").write_bytes(b"")
    assert datasets.name_for([str(folder)]) == "Crab night"  # two targets


def test_results_go_out_of_date():
    runs = [Run(1, 1, run_facts.COMBINED, "1", "completed", "2027-01-02T10:00:00")]
    a, b = N(path="a.fit", excluded=True), N(path="b.fit", excluded=False)

    def log(when, action, detail):
        return N(when=f"2027-01-02T{when}:00", action=f"exposure {action}", detail=detail)

    assert run_facts.changed_since([a, b], [log("09:00", "excluded", "a.fit")], runs) == (0, 0)  # the analysis knew
    assert run_facts.changed_since([a, b], [log("11:00", "excluded", "a.fit Clouds")], runs) == (1, 0)
    newest_first = [log("11:05", "restored", "b.fit"), log("11:00", "excluded", "b.fit")]
    assert run_facts.changed_since([a, b], newest_first, runs) == (0, 0)  # back as it was
    assert run_facts.changed_since([a, b], [log("11:00", "restored", "b.fit")], runs) == (0, 1)
    assert run_facts.changed_since([a, b], [log("11:00", "excluded", "a.fit")], []) == (0, 0)


def test_the_search_knows_objects_and_forgives():
    assert features.search("orion")[0].title.startswith("M 42") and features.search("pleiades")[0].title.startswith("M 45")
    assert features.search("m31")[0].args == {"view": "targets", "find": "M 31"}
    assert features.search("color")[0].title == "Change the colours"
    assert "Moon" in features.search("mooon")[0].title and features.search("jupiter")[0].page == "planetary"
    assert features.search("galaxy")[0].args.get("find") is None


def test_a_bad_recording_is_not_blamed_on_the_lookups(window):  # noqa: F811
    from jbvbs.core.errors import JbvbsError

    window.navigate("radio", view="mine")
    view = window.pages["radio"].mine
    assert not window.ctx.settings.online_enabled
    view.say(JbvbsError("This is not a recording."))
    assert view.message.text.text() == "This is not a recording."


def test_buttons_lead_to_the_right_settings(window):  # noqa: F811
    for page in ("lunar", "planetary", "solar", "radio"):
        window.navigate("settings", view="appearance")
        window.navigate(page)
        window.pages[page].edit_place()
        s = window.pages["settings"]
        assert window.current_key == "settings" and s.CATEGORIES[s.stack.currentIndex()][0] == "analysis"
