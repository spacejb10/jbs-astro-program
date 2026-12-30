"""The built-in star matching. Geometry is checked with plain number patterns, clearly no sky; the star list is the real one."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from jbvbs.catalogues import solver, starmap
from jbvbs.core.models import Exposure
from jbvbs.core.settings import Settings
from jbvbs.imaging import platematch as pm
from jbvbs.ingest import platesolve as ps

W, H, SCALE = 3000, 2000, 2.0


def pattern(seed=3, n=4000):
    """Points spread by a random number generator over a few degrees. Not stars."""
    rng = np.random.default_rng(seed)
    return pm.Known(pm.vector(rng.uniform(100, 106, n), rng.uniform(37, 43, n)), np.sort(rng.uniform(5, 12, n)))


def seen(known, ra, dec, turn, mirrored):
    """The points inside a frame, as pixels."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    m = SCALE / 3600 * np.array([[c, -s], [s, c]]) @ np.diag([-1 if mirrored else 1, 1])
    xy = pm.project(known.place, pm.vector(ra, dec)) @ np.linalg.inv(m).T + [(W - 1) / 2, (H - 1) / 2]
    return xy[(xy[:, 0] > 0) & (xy[:, 0] < W) & (xy[:, 1] > 0) & (xy[:, 1] < H)]


@pytest.mark.parametrize(("turn", "mirrored"), [(0, True), (137, False), (-60, True)])
def test_a_pattern_is_found_again(turn, mirrored):
    known = pattern()
    xy = seen(known, 103.2, 40.4, turn, mirrored)
    found = pm.solve(xy, W, H, known, (SCALE * 0.85, SCALE * 1.15))
    assert found is not None and found.scale == pytest.approx(SCALE, rel=1e-4)
    w = ps.build_wcs(found.cards(W, H), W, H)
    assert w is not None
    ra, dec = w.all_pix2world((W - 1) / 2, (H - 1) / 2, 0)
    assert (float(ra), float(dec)) == (pytest.approx(103.2, abs=1e-4), pytest.approx(40.4, abs=1e-4))


def test_a_different_pattern_is_refused():
    xy = seen(pattern(3), 103.2, 40.4, 20, True)
    assert pm.solve(xy, W, H, pattern(4), (SCALE * 0.85, SCALE * 1.15)) is None
    assert pm.solve(xy[:5], W, H, pattern(3), (SCALE * 0.85, SCALE * 1.15)) is None


def test_steps_cover_the_whole_range():
    steps = sorted(pm.steps(0.3, 30.0))
    assert steps[0][0] <= 0.3 and steps[-1][1] >= 30.0
    assert all(a[1] > b[0] for a, b in zip(steps, steps[1:], strict=False)) and pm.steps(1.7, 2.3) == [(1.7, 2.3)]


def test_the_star_list_holds_known_stars():
    """Alcyone lies at 56.8712, +24.1051 (SIMBAD, J2000), and 3.4 degrees from there reaches many cells."""
    near = starmap.near(56.8712, 24.1051, 3.4)
    assert len(near.mag) > 1000 and (np.diff(near.mag) >= 0).all()
    best = near.near(pm.vector(56.8712, 24.1051), 0.003)
    assert len(best.mag) and best.mag[0] < 3.5
    for ra, dec in ((0.0, 89.9), (359.99, 0.0), (120.0, -89.9)):  # poles and the seam
        assert len(starmap.near(ra, dec, 1.0).mag) > 50


def exposure(**kw):
    return Exposure(**{"path": "C:/x/1.fit", "id": 1, "content_id": "c1", "width": W, "height": H, "image_type": "light", **kw})


def test_no_place_and_no_stars_are_explained(monkeypatch, tmp_path):
    assert solver.solve(exposure(), None) == (None, solver.NO_PLACE)
    monkeypatch.setattr(solver, "stars_of", lambda e: np.zeros((3, 2)))
    assert "Only 3 stars" in solver.solve(exposure(), (10.0, 10.0))[1]


def test_binning_is_tried_both_ways():
    e = exposure(focal_length_mm=1000.0, pixel_size_um=4.0, xbinning=2)
    middles = [math.sqrt(a * b) for a, b in solver.scales(e)]
    one = 206.265 * 4 / 1000 * math.sqrt(0.85 * 1.15)
    assert middles == [pytest.approx(one), pytest.approx(2 * one), pytest.approx(one / 2)]
    assert solver.scales(exposure()) == [solver.ANY_SCALE]


def test_the_size_is_remembered_for_the_next_picture(monkeypatch):
    known, asked = pattern(), []
    monkeypatch.setattr(starmap, "near", lambda *a: known)
    monkeypatch.setattr(solver, "stars_of", lambda e: seen(known, 103.2, 40.4, 20, True))
    real = pm.solve
    monkeypatch.setattr(pm, "solve", lambda xy, w, h, k, band, check: asked.append(band) or real(xy, w, h, k, band, check))
    memory = solver.Memory()
    first, _ = solver.solve(exposure(), (103.2, 40.4), memory=memory)
    n = len(asked)
    second, _ = solver.solve(exposure(), (103.2, 40.4), memory=memory)
    assert first and second and len(asked) == n + 1 and asked[-1][1] / asked[-1][0] < 1.1
    assert first["source"] == solver.SOURCE and first["error_arcsec"] >= 3 * SCALE - 0.01


@pytest.fixture
def dataset(store):
    return store.create_dataset("Star matching")


# ---- which way comes first ------------------------------------------------------------------------------
CARDS = {"CRVAL1": 10.0, "CRVAL2": 20.0}


@pytest.mark.parametrize(
    ("choice", "installed", "own_finds", "order"),
    [
        ("own", True, True, ["own"]), ("own", True, False, ["own", "astap"]), ("astap", True, True, ["astap"]),
        ("own", False, True, ["own"]), ("astap", False, True, ["own"]),
    ],
)  # fmt: skip
def test_the_chosen_way_is_first_and_the_other_the_backup(store, dataset, monkeypatch, choice, installed, own_finds, order):
    asked = []

    def way(name, finds):
        def run(e, *_):
            asked.append(name)
            return ({"cards": CARDS, "source": name, "error_arcsec": 2.0}, "") if finds else (None, f"{name} no")

        return run

    monkeypatch.setattr(ps, "find_astap", lambda s: Path("astap_cli.exe") if installed else None)
    monkeypatch.setattr(ps, "find_database", lambda e: None)
    monkeypatch.setattr(ps, "solve_exposure", way("astap", True))
    store.add_exposures(dataset, [exposure(ra_deg=10.0, dec_deg=20.0)])
    out = ps.solve_dataset(store, dataset, Settings(solver=choice), lambda *a: None, lambda: False, way("own", own_finds))
    assert asked == order and out["solved"] == 1


def test_a_failure_without_astap_names_it(store, dataset, monkeypatch):
    monkeypatch.setattr(ps, "find_astap", lambda s: None)
    store.add_exposures(dataset, [exposure(ra_deg=10.0, dec_deg=20.0)])
    out = ps.solve_dataset(store, dataset, Settings(), lambda *a: None, lambda: False, lambda e, at: (None, "no match"))
    assert out["failed"] == [["1.fit", "no match"]] and out["messages"] == [ps.ASTAP_KNOWS_MORE]


# ---- a position from elsewhere ---------------------------------------------------------------------------------
def real_field(ra, dec, scale=5.0, w=1200, h=800):
    """Places of the real built-in stars in a frame, as pixels, and the matrix that made them. No picture is made up."""
    m = scale / 3600 * np.array([[-1.0, 0.0], [0.0, 1.0]])
    known = starmap.near(ra, dec, 1.5)
    xy = pm.project(known.place, pm.vector(ra, dec)) @ np.linalg.inv(m).T + [(w - 1) / 2, (h - 1) / 2]
    return xy[(xy[:, 0] > 0) & (xy[:, 0] < w) & (xy[:, 1] > 0) & (xy[:, 1] < h)], m


def test_a_position_is_compared_with_the_stars():
    xy, m = real_field(194.95, 27.98)
    assert solver.agrees(xy, 1200, 800, (194.95, 27.98), m) is True
    assert solver.agrees(xy, 1200, 800, (19.89, 58.29), m) is False
    assert solver.agrees(xy, 1200, 800, (194.95, 28.2), m) is False
    assert solver.agrees(xy, 1200, 800, (194.95, 27.98), m @ np.diag([1, -1])) is False  # upside down
    assert solver.agrees(xy[:10], 1200, 800, (19.89, 58.29), m) is None  # too few to say anything
    assert solver.agrees(xy, 1200, 800, (194.95, 27.98), m / 20) is None  # so small a picture needs fainter stars


def test_a_wrong_position_is_replaced(monkeypatch):
    xy, m = real_field(194.95, 27.98)
    monkeypatch.setattr(solver, "stars_of", lambda e: xy)
    said = []
    e = exposure(width=1200, height=800)
    fits, found = solver.correct(e, (199.0, 35.0), m, None, lambda: None, lambda: said.append(1))
    assert fits is False and said == [1] and found["stars"] > 60
    assert (found["cards"]["CRVAL1"], found["cards"]["CRVAL2"]) == (pytest.approx(194.95, abs=0.01), pytest.approx(27.98, abs=0.01))
    assert solver.correct(e, (194.95, 27.98), m, None, lambda: None, lambda: said.append(1)) == (True, None) and said == [1]


def test_the_whole_sky_is_covered(monkeypatch):
    places = []
    monkeypatch.setattr(solver.starmap, "near", lambda ra, dec, r: places.append((ra, dec, r)))
    monkeypatch.setattr(solver.pm, "solve", lambda *a: None)
    monkeypatch.setattr(solver.pm, "BRIGHTEST", (60,))
    assert solver.anywhere(np.zeros((50, 2)), 1000, 1000, (1.0, 1.2), (10.0, 20.0), lambda: None) is None
    ra, dec, reach = np.array(places).T
    rng = np.random.default_rng(1)
    v = rng.normal(size=(20000, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    away = np.degrees(np.arccos(np.clip((v @ pm.vector(ra, dec).T).max(axis=1), -1, 1)))
    assert away.max() + 0.6 * 1414 / 3600 < reach[0]  # wherever a picture lies, all of it is in one piece
