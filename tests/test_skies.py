"""Positions carried from one exposure to the others. Plain geometry with invented numbers; no images and no stars."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from jbvbs.catalogues import skies
from jbvbs.core.models import Exposure
from jbvbs.core.settings import Settings
from jbvbs.imaging import platematch as pm
from jbvbs.ingest import platesolve as ps

W, H, SCALE = 3000, 2000, 2.0


def cards(ra=103.2, dec=40.4, turn=10.0):
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    return pm.Solution(ra, dec, SCALE / 3600 * np.array([[-c, s], [s, c]]), 0, 0, 0.0, 0.0).cards(W, H)


def turned(angle, dx, dy):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, -s, dx], [s, c, dy], [0, 0, 1.0]])


def solution(**kw):
    return {"cards": cards(**kw), "source": "own", "error_arcsec": 3.0}


@pytest.mark.parametrize("T", [np.eye(3), turned(0.3, 40, -25), turned(180, W - 1, H - 1)])  # the last one: a meridian flip
def test_a_pixel_keeps_its_place_in_the_sky(T):
    wcs = ps.build_wcs(cards(), W, H)
    got, worst = skies.carry(wcs, T, W, H)
    mine = ps.build_wcs(got, W, H)
    x, y = 120.0, 1700.0
    there = T @ [x, y, 1]
    a = pm.vector(*wcs.all_pix2world([there[0]], [there[1]], 0))
    b = pm.vector(*mine.all_pix2world([x], [y], 0))
    assert np.degrees(np.linalg.norm(a - b)) * 3600 < 0.05 and worst < 0.05


class Products:
    """Alignment as an analysis would give it."""

    def __init__(self, transforms):
        self.transforms = transforms

    def groups(self, exposures):
        return [SimpleNamespace(exposures=list(exposures), reference_id=None)]

    def register(self, g, progress):
        g.reference_id = g.exposures[2].id
        return {e.id: SimpleNamespace(transform=self.transforms.get(e.name, np.eye(3)), scale=1, reg_rms_px=0.1) for e in g.exposures}


def run(store, monkeypatch, answers, transforms=None, n=6, quick=False):
    monkeypatch.setattr(ps, "find_astap", lambda s: None)
    ds = store.create_dataset("Carried")
    store.add_exposures(ds, [
        Exposure(path=f"C:/x/{i}.fit", content_id=f"c{i}", width=W, height=H, image_type="light", jd_utc_mid=2460000.5 + i / 100) for i in range(n)
    ])  # fmt: skip
    asked = []

    def own(e, _at):
        asked.append(e.name)
        found = answers(e.name)
        return (found, "") if found else (None, "no match")

    out = skies.solve_dataset(store, ds, Settings(), Products(transforms or {}), lambda *a: None, lambda: False, own, quick=quick)
    return out, asked, {e.name: e for e in store.exposures(ds)}


def test_two_are_solved_and_the_rest_carried(store, monkeypatch):
    out, asked, after = run(store, monkeypatch, lambda name: solution())
    assert sorted(asked) == ["2.fit", "5.fit"]  # the reference and the one furthest from it in time
    assert (out["solved"], out["carried"], out["already"], out["failed"]) == (6, 4, 0, [])
    carried = after["0.fit"].solution
    assert carried["source"] == "own" + skies.CARRIED and carried["error_arcsec"] > 3.0 and carried["from"] in ("2.fit", "5.fit")


def test_contradicting_solutions_are_not_carried(store, monkeypatch):
    out, asked, after = run(store, monkeypatch, lambda name: solution(dec=41.0) if name == "5.fit" else solution())
    assert sorted(asked) == [f"{i}.fit" for i in range(6)] and out["carried"] == 0 and out["solved"] == 6


def test_one_that_cannot_be_lined_up_is_solved_by_itself(store, monkeypatch):
    out, asked, after = run(store, monkeypatch, lambda name: solution(), {"0.fit": None})
    assert sorted(asked) == ["0.fit", "2.fit", "5.fit"] and out["solved"] == 6
    assert after["0.fit"].solution["source"] == "own"


def test_a_failed_one_gets_its_place_from_the_others(store, monkeypatch):
    out, asked, after = run(store, monkeypatch, lambda name: None if name == "2.fit" else solution())
    assert sorted(asked) == ["2.fit", "5.fit"] and out["failed"] == [] and out["solved"] == 6 and out["carried"] == 5


def test_nothing_is_carried_when_nothing_is_solved(store, monkeypatch):
    out, asked, after = run(store, monkeypatch, lambda name: None)
    assert out["solved"] == 0 and len(out["failed"]) == 6 and len(asked) == 6 and ps.ASTAP_KNOWS_MORE in out["messages"]


def test_few_exposures_are_simply_solved(store, monkeypatch):
    out, asked, _ = run(store, monkeypatch, lambda name: solution(), n=3)
    assert len(asked) == 3 and out["carried"] == 0


def test_a_quick_search_gives_up_after_two(store, monkeypatch):
    out, asked, after = run(store, monkeypatch, lambda name: None, quick=True)
    assert len(asked) == 2 and out["solved"] == 0 and len(out["failed"]) == 2
