"""The analysis finds sky positions and looks moving objects up by itself, but only if that is wanted and allowed."""

from types import SimpleNamespace

import pytest

from jbvbs.catalogues import crossmatch
from jbvbs.core.errors import Cancelled, JbvbsError
from jbvbs.core.models import Candidate, Category, Exposure, Sighting
from jbvbs.core.settings import Settings
from jbvbs.core.store import Store
from jbvbs.ui.jobs import JobInfo, outcome_text
from jbvbs.worker import main as worker
from jbvbs.worker.jobs import AnalysisJob

REP = SimpleNamespace(progress=lambda *a: None, cancelled=lambda: False)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def looked_up(store, monkeypatch, cfg, asteroids):
    ds = store.create_dataset("d")
    run = store.start_run(ds, "moving_object", "1", {})
    kinds = (Category.MOVING_OBJECT, Category.COSMIC_RAY)
    ids = store.save_candidates(ds, run, "moving_object", [
        Candidate(k, "t", "m", "medium", [], [Sighting(1, jd_utc_mid=2461400.5)], str(k), ra_deg=10.0, dec_deg=20.0) for k in kinds
    ])  # fmt: skip
    asked = []
    monkeypatch.setattr(crossmatch, "crossmatch_candidates", lambda s, which, *a: asked.extend(which) or {"checked": len(which)})
    worker._identify(store, ds, [run, None], REP, cfg, asteroids)
    return asked, ids


def test_moving_objects_are_looked_up_after_the_analysis(store, monkeypatch):
    asked, ids = looked_up(store, monkeypatch, Settings(online_enabled=True), True)
    assert asked == ids[:1]  # nothing knows cosmic rays


@pytest.mark.parametrize("cfg, asteroids", [
    (Settings(online_enabled=False), True), (Settings(online_enabled=True, auto_identify=False), True), (Settings(online_enabled=True), False),
])  # fmt: skip
def test_nothing_is_sent_unless_it_is_allowed(store, monkeypatch, cfg, asteroids):
    assert looked_up(store, monkeypatch, cfg, asteroids)[0] == []


def test_it_can_be_switched_off_and_belongs_to_moving_objects():
    cfg = Settings()
    assert worker._names_asteroids(AnalysisJob(1, ["moving_object"]), cfg)
    assert not worker._names_asteroids(AnalysisJob(1, ["variable_star"]), cfg)
    assert not worker._names_asteroids(AnalysisJob(1, ["moving_object"], params={"moving_object": {"identify": False}}), cfg)


def exposures(n=5):
    return [Exposure(path=f"C:/x/{i}.fit", content_id=f"c{i}", width=100, height=100, image_type="light") for i in range(n)]


def test_failing_to_find_positions_does_not_stop_the_analysis(monkeypatch):
    def fails(*a, **k):
        raise JbvbsError("No stars.")

    monkeypatch.setattr(worker, "_solve", fails)
    sky = worker._find_sky(AnalysisJob(1, ["moving_object"]), exposures(), REP, Settings())
    assert sky == {"solved": 0, "missing": 5, "why": "No stars."}
    done = JobInfo(1, AnalysisJob(1, ["moving_object"]), "Analysis", outcome="done", payload={"sky": sky})
    assert outcome_text(done) == "Finished. 5 exposures still without a sky position. No stars."


@pytest.mark.parametrize("auto", [True, False])
def test_stars_are_fetched_unasked_only_if_that_is_allowed(monkeypatch, auto):
    given = []
    monkeypatch.setattr(worker, "_solve", lambda _id, _rep, cfg, *a, **k: given.append(cfg) or {"solved": 5, "failed": []})
    cfg = Settings(online_enabled=True, auto_identify=auto)
    assert worker._find_sky(AnalysisJob(1, ["moving_object"]), exposures(), REP, cfg)["missing"] == 0
    assert given[0].online_enabled is auto and cfg.online_enabled


def test_cancelling_while_positions_are_sought_cancels(monkeypatch):
    def stopped(*a, **k):
        raise Cancelled

    monkeypatch.setattr(worker, "_solve", stopped)
    with pytest.raises(Cancelled):
        worker._find_sky(AnalysisJob(1, ["moving_object"]), exposures(), REP, Settings())
