"""Deep Sky page. The catalogue rows are real answers of VizieR for the fields of M 1, M 51 and the Horsehead (27 Dec 2026), shortened.

The integer arrays only check how files are opened and where things are drawn; nothing is detected in them. The complete way
runs on a real exposure: set JBVBS_TEST_SUBS to a folder with solved FITS exposures. It is skipped otherwise.
"""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from PySide6.QtGui import QImage
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.catalogues import deepsky as ds
from jbvbs.catalogues import distance as dist
from jbvbs.catalogues.answers import Answers
from jbvbs.catalogues.client import Client, Reply
from jbvbs.core.errors import FitsReadError, InsufficientData, JbvbsError
from jbvbs.core.models import Exposure
from jbvbs.core.settings import Settings
from jbvbs.imaging import visible
from jbvbs.imaging.types import FrameGroup
from jbvbs.ingest import pictures, platesolve
from jbvbs.ui import deep_sky, deep_sky_state, deep_sky_wall, place
from jbvbs.ui.deep_sky_scene import place_labels

DATA = Path(__file__).parent / "data"
# A made-up framing in round numbers around the catalogue position of M 1, for a small picture.
CARDS = {
    "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 192.5, "CRPIX2": 108.5, "CRVAL1": 83.63, "CRVAL2": 22.02,
    "CD1_1": -1.53e-3, "CD1_2": -6.5e-4, "CD2_1": 6.5e-4, "CD2_2": -1.53e-3,
}  # fmt: skip


def rows(field):
    return json.loads((DATA / f"deepsky_{field}.json").read_text(encoding="utf-8"))


def named(things, name):
    return next(t for t in things if name in (t.name, *t.names))


def array(shape=(216, 384), kind=np.uint16):
    return (np.arange(math.prod(shape)).reshape(shape) % 251).astype(kind)


def picture_file(folder, name="stack.fits", data=None, **cards):
    path = folder / name
    fits.PrimaryHDU(array() if data is None else data, fits.Header({**CARDS, "OBJECT": "M 1", "STACKCNT": 60} | cards)).writeto(path)
    return path


def answers_for(path, field="m1", leave_out=()):
    """Store the real answers as if this picture had been looked up before."""
    store = Answers()
    place = ds.rounded_field(*pictures.open_picture(path).field())
    kept = rows(field)
    for s in (*ds.FIRST, *ds.SECOND):
        if s.key not in leave_out:
            store.cache_put(s.service.key, json.dumps(ds._params(s, *place), sort_keys=True, separators=(",", ":")), kept.get(s.key, []))
    for s, query in zip((ds.SDSS, ds.SDSS_COLOURS), ds.sdss_questions(*place), strict=True):
        if s.key not in leave_out:
            store.cache_put(s.key, json.dumps({"cmd": query, "format": "json"}, sort_keys=True, separators=(",", ":")), [])
    return store


# ---- distances ---------------------------------------------------------------------------------
def test_light_travel_time_and_ruler_agree_with_astropy():
    from astropy.cosmology import FlatLambdaCDM

    c = FlatLambdaCDM(H0=dist.H0, Om0=dist.OMEGA_M, Tcmb0=0)
    for z in (0.02, 0.126, 1.0, 3.0):
        d = dist.from_redshift(z)
        assert d.far and d.years == pytest.approx(c.lookback_time(z).to_value("yr"), rel=2e-3)
        assert d.ruler == pytest.approx(c.angular_diameter_distance(z).to_value("lyr"), rel=2e-3)


def test_a_distance_that_says_little_is_not_shown():
    assert dist.from_redshift(0.0005) is None and dist.from_redshift(None) is None and dist.from_redshift(-0.001) is None
    assert dist.from_parsecs(3370, 2400, 7410, "test") is None
    assert dist.distance_text(None) == dist.left_text(None) == dist.size_text(None) == "Not known"


def test_every_distance_says_how_and_far_ones_state_the_assumptions():
    for t in ds.merge(rows("m51")) + ds.merge(rows("m1")):
        said = deep_sky.explained(t)
        assert said if t.kind == ds.GALAXY else True
        if t.distance is not None and t.distance.far:
            assert dist.ASSUMPTIONS in said and "light travel time" in dict(deep_sky.details(t))["Distance"]


# ---- catalogues --------------------------------------------------------------------------------
def test_the_catalogues_are_put_together():
    things = ds.merge(rows("m51"))
    m51, companion = named(things, "NGC 5194"), named(things, "NGC 5195")
    assert m51.name == "M 51" and m51 is not companion and {"HyperLEDA", "GLADE+"} <= set(m51.sources)
    assert 20e6 < m51.distance.years < 35e6 and m51.distance.kind == dist.MEASURED and not m51.distance.far
    names = [t.name for t in things]
    assert len(names) == len(set(names))
    crab = named(ds.merge(rows("m1")), "NGC 1952")
    assert crab.kind == ds.NEBULA and crab.name == "M 1"
    assert 6150 < crab.distance.years < 6250 and "Lin" in crab.distance.how  # the one in the list of remnants is too uncertain


def test_known_distances_are_plausible_and_have_a_source():
    for name, (pc, low, high, how) in ds._KNOWN.items():
        assert low < pc < high and (high - low) / 2 / pc < 0.15 and "20" in how, name


def test_nebulae_of_every_kind_are_found_once():
    things = {t.name: t for t in ds.merge(rows("orion"))}
    assert things["Barnard 33"].what == ds.DARK_NEBULA and things["IC 434"].what != ds.DARK_NEBULA  # the Horsehead and the glow behind it
    assert "vdB 52" in things["NGC 2023"].names and "vdB 57" in things["IC 435"].names and "vdB 52" not in things
    assert "LBN 913" in things["IC 423"].names and things["LDN 1636"].size < 5
    assert things["IC 434"].names == [] and things["NGC 2024"].size == 30  # neighbours in the same catalogue stay apart
    assert not things["Barnard 33"].hides and things["NGC 2023"].hides and not things["LBN 918"].hides


def test_a_nebula_with_many_names_is_listed_once():
    lbn = {"Seq": "833", "_RAJ2000": "083.7524", "_DEJ2000": "+22.0321", "Diam1": "8", "Diam2": "4", "Name": "NGC 1952"}
    nebulae = [t for t in ds.merge(rows("m1") | {"lbn": [lbn]}) if t.kind == ds.NEBULA]
    assert [t.name for t in nebulae] == ["M 1"] and "LBN 833" in nebulae[0].names


def test_filters_split_the_targets_without_losing_any():
    things = ds.merge(rows("m51")) + ds.merge(rows("orion"))
    count = {key: len(deep_sky_wall.pick(things, key)) for key, _ in deep_sky_wall.FILTERS}
    assert count["all"] == sum(count[k] for k in (ds.GALAXY, ds.NEBULA, ds.CLUSTER, ds.QUASAR)) > 0 < count[ds.NEBULA]
    assert count["all"] + count[ds.STAR] == len(things) and count["seen"] == 0


def test_missing_values_are_called_not_known():
    t = named(ds.merge(rows("m1")), "2MASX J05341454+2205431")
    assert t.mag is None and t.distance is None
    name, far, _, mag = deep_sky_wall.caption(t)
    assert name == t.name and "Not known" in far and "Not known" in mag


@pytest.mark.parametrize("by", ["distance", "size", "brightness"])
@pytest.mark.parametrize("reverse", [False, True])
def test_unknown_values_come_last_in_every_order(by, reverse):
    value = {"distance": lambda t: t.distance and t.distance.years, "size": lambda t: t.size, "brightness": lambda t: t.mag}[by]
    got = [value(t) for t in deep_sky_wall.sort_targets(deep_sky_wall.pick(ds.merge(rows("m51")), ds.GALAXY), by, reverse)]
    known = [v for v in got if v is not None]
    assert 0 < len(known) < len(got) and got[len(known) :] == [None] * (len(got) - len(known))
    assert known == sorted(known, reverse=(by != "brightness") != reverse)


def test_furthest_counts_only_what_was_seen():
    things = [t for t in ds.merge(rows("m51")) if t.kind == ds.GALAXY]
    assert ds.furthest_seen(things, visible.SEEN) is None
    named(things, "M 51").seen = named(things, "IC 4263").seen = visible.SEEN
    assert ds.furthest_seen(things, visible.SEEN).name == "IC 4263"


def test_one_silent_service_does_not_stop_the_rest_and_answers_work_offline():
    kept, asked = rows("m1"), []

    def reply(url, params):
        asked.append(params)
        source = next((s for s in (*ds.FIRST, *ds.SECOND, ds.REMNANT_DISTANCES) if s.table == params.get("-source")), None)
        if source is None:
            return Reply(404, "")
        found = kept.get(source.key, [])
        if not found:
            return Reply(200, "#Table\n")
        cols = list(found[0])
        lines = ["\t".join(cols), "\t".join("x" for _ in cols), "\t".join("-" * 5 for _ in cols)]
        return Reply(200, "#Table\n" + "\n".join(lines + ["\t".join(str(r[c] if r[c] is not None else "") for c in cols) for r in found]) + "\n")

    def ask(online):
        client = Client(Answers(), Settings(online_enabled=online), transport=reply, sleep=lambda _s: None)
        parts = []
        return ds.Survey(client, 83.86, 22.05, 0.36).ask(lambda *_: None, lambda f: parts.append(len(f.things))), parts

    first, parts = ask(True)
    assert list(first.problems) == ["SDSS DR16", "SDSS DR16 (colours)", "SIMBAD"] and first.galaxies_known and len(parts) == 2
    sent = json.dumps(asked)
    assert "83.86 +22.05" in sent and all(set(p) <= {"-source", "-c", "-c.rd", "-out", "-out.max", "-sort", "Gmag", "REQUEST", "LANG", "FORMAT", "QUERY", "cmd", "format"} for p in asked)
    asked.clear()
    again, _ = ask(False)
    assert not asked and [t.name for t in again.things] == [t.name for t in first.things]


def test_nothing_is_asked_while_lookups_are_off():
    def refuse(*_):
        raise AssertionError("asked the internet")

    f = ds.Survey(Client(Answers(), Settings(online_enabled=False), transport=refuse), 10, 10, 0.3).ask(lambda *_: None, lambda _f: None)
    assert not f.galaxies_known and not f.things and len(f.problems) == 19


# ---- opening -----------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["a.fits", "a.tif", "a.png", "a.jpg"])
def test_every_kind_of_file_opens_and_stays_as_it_was(tmp_path, name):
    path, grey = tmp_path / name, array()
    if name.endswith("fits"):
        picture_file(tmp_path, name)
    elif name.endswith("tif"):
        import tifffile

        tifffile.imwrite(path, np.stack([grey] * 3, -1), photometric="rgb")
    else:
        small = np.ascontiguousarray(np.stack([grey.astype(np.uint8)] * 3, -1))
        assert QImage(small.data, 384, 216, 384 * 3, QImage.Format.Format_RGB888).save(str(path))
    before = hashlib.sha256(path.read_bytes()).digest(), path.stat().st_mtime_ns
    p = pictures.open_picture(path)
    assert p.shape == (216, 384) and p.is_stack and (p.wcs is not None) == name.endswith("fits")
    if name.endswith("png"):  # row 0 is the top one, and 8 bits are spread over 16
        assert np.array_equal(p.raw[0], grey * 257) and p.white == 65535 and pictures.PHOTO_POSITION == p.note
        assert np.array_equal(deep_sky_state.shown(p).data[..., 0], grey)  # shown as its maker left it
    assert (hashlib.sha256(path.read_bytes()).digest(), path.stat().st_mtime_ns) == before


def test_a_mirrored_picture_is_turned_over(tmp_path):
    p = pictures.open_picture(picture_file(tmp_path))
    q = pictures.open_picture(picture_file(tmp_path, "m.fits", array()[::-1], CD1_2=-CARDS["CD1_2"], CD2_2=-CARDS["CD2_2"], CRPIX2=108.5))
    assert p.flipped != q.flipped and np.array_equal(p.raw, q.raw)
    for a, b in zip(p.to_sky(30, 40), q.to_sky(30, 40), strict=True):
        assert a == pytest.approx(b, abs=1e-6)
    x, y = q.to_pixels(*q.to_sky(30, 40))
    assert (x[0], y[0]) == pytest.approx((30, 40), abs=1e-3)
    assert np.isnan(p.to_pixels(263.6, -22.0)[0][0])  # the other side of the sky


def test_a_finished_picture_is_not_brightened_twice():
    dark, bright = array(kind=np.uint16) % 40 + 900, array(kind=np.uint16) * 60 + 5000
    assert pictures.finished_white(dark) is None and pictures.finished_white(bright) == 65535
    assert pictures.finished_white((bright / 65535).astype(np.float32)) == 1.0 and pictures.finished_white(array(kind=np.uint8)) == 255


def test_other_files_are_refused_in_plain_words(tmp_path):
    for name in ("a.txt", "a.png", "a.tif"):
        (tmp_path / name).write_bytes(b"not a picture")
        with pytest.raises(FitsReadError):
            pictures.open_picture(tmp_path / name)
    with pytest.raises(FitsReadError, match="no longer"):
        pictures.open_picture(tmp_path / "gone.png")


def test_solving_without_astap_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(platesolve, "find_astap", lambda _s: None)
    p = pictures.open_picture(picture_file(tmp_path, CTYPE1="", CTYPE2=""))
    assert p.wcs is None
    with pytest.raises(JbvbsError, match="ASTAP"):
        pictures.solve(p, Settings())


def test_a_solution_is_remembered_and_the_file_is_not_touched(tmp_path, monkeypatch):
    path = tmp_path / "a.png"
    grey = np.ascontiguousarray(array(kind=np.uint8))
    QImage(grey.data, 384, 216, 384, QImage.Format.Format_Grayscale8).save(str(path))
    before = path.read_bytes()
    monkeypatch.setattr(platesolve, "find_astap", lambda _s: Path("astap.exe"))
    monkeypatch.setattr(platesolve, "find_database", lambda _e: None)

    def solved(e, *_):
        assert e.path != str(path) and Path(e.path).exists()
        return {"cards": dict(CARDS), "source": "ASTAP", "width": 384, "height": 216}, ""

    monkeypatch.setattr(platesolve, "solve_exposure", solved)
    p = pictures.solve(pictures.open_picture(path), Settings())
    assert p.wcs is not None and pictures.open_picture(path).wcs is not None and path.read_bytes() == before


def test_the_built_in_way_can_read_the_copy_it_gets(tmp_path, monkeypatch):
    """The copy is another file than the picture, with another size, one plane and no calibration."""
    from jbvbs.ingest.reader import read_plane

    monkeypatch.setattr(platesolve, "find_astap", lambda _s: None)

    def own(e, _at):
        assert read_plane(e).data.shape == (e.height, e.width)
        return {"cards": dict(CARDS), "source": "own", "error_arcsec": 2.0}, ""

    p = pictures.solve(pictures.open_picture(picture_file(tmp_path, CTYPE1="", CTYPE2="")), Settings(), own=own)
    assert p.wcs is not None


# ---- stacks stay out of brightness measurements ------------------------------------------------
def test_stacks_are_never_measured():
    from jbvbs.photometry.measure import build_photometry

    group = FrameGroup.__new__(FrameGroup)
    group.exposures = [Exposure(path="C:/none/test bookkeeping row.fit", content_id="r", is_stack=True)]
    with pytest.raises(InsufficientData, match="never used to measure"):
        build_photometry(group, None, None, None)


def test_opened_pictures_never_reach_a_dataset(window, app, tmp_path):  # noqa: F811
    opened(window, app, picture_file(tmp_path))
    assert window.ctx.store.datasets() == []


# ---- seen or not -------------------------------------------------------------------------------
def test_seen_needs_something_there_that_is_no_star():
    lights = visible.Lights(np.array([50.0, 100.0, 150.0, 200.0]), np.full(4, 50.0), np.array([3.0, 3.0, 9.0, 3.0]), 3.0)
    P = visible.Place
    places = [P(50, 50), P(100, 50), P(150, 50), P(200, 50), P(300, 50)]
    got = visible.judge(lights, places, 1.0, [P(100, 50, star=True), P(150, 50)], [P(200, 50, 40)])
    assert got == [visible.SEEN, visible.UNSURE, visible.SEEN, visible.UNSURE, visible.NOT_SEEN]


# ---- names -------------------------------------------------------------------------------------
def test_names_never_overlap_and_stay_inside():
    p = [((37 * i) % 400, (91 * i) % 300, 9.0) for i in range(120)]
    sizes = [(60.0 + i % 50, 16.0) for i in range(120)]
    spots = [(*s, *z) for s, z in zip(place_labels(p, sizes, (400, 300)), sizes, strict=True) if s is not None for s in [s]]
    assert 5 < len(spots) < 120
    for i, (x, y, w, h) in enumerate(spots):
        assert x >= 0 and y >= 0 and x + w <= 400 and y + h <= 300
        for a, b, c, d in spots[:i]:
            assert x >= a + c or a >= x + w or y >= b + d or b >= y + h


# ---- page --------------------------------------------------------------------------------------
def opened(window, app, path):  # noqa: F811
    window.navigate("deepsky")
    settle(app)
    page = window.pages["deepsky"]
    page.open(str(path))
    settle(app, lambda: not page.state.busy, 30)
    return page


def test_lookups_off_is_explained_and_can_be_turned_on(window, app, tmp_path, monkeypatch):  # noqa: F811
    page = opened(window, app, picture_file(tmp_path))
    assert "switched off" in page.message.text.text() and not page.targets
    asked = []
    monkeypatch.setattr(place, "confirm", lambda *a: asked.append(a[2]) or False)
    page._turn_on()
    assert "never sent" in asked[0] and not window.ctx.settings.online_enabled
    monkeypatch.setattr(place, "confirm", lambda *a: True)
    monkeypatch.setattr(page.state, "look_up", lambda: asked.append("looked up"))
    page._turn_on()
    assert window.ctx.settings.online_enabled and asked[-1] == "looked up"


def test_a_picture_without_position_says_what_to_do(window, app, tmp_path, monkeypatch):  # noqa: F811
    path = picture_file(tmp_path, CTYPE1="", CTYPE2="")
    monkeypatch.setattr(platesolve, "find_astap", lambda _s: None)
    page = opened(window, app, path)
    assert "ASTAP" in page.message.text.text() and "What you can do" in page.message.text.text() and not page.export.isEnabled()
    monkeypatch.setattr(platesolve, "find_astap", lambda _s: Path("astap.exe"))
    page._say()
    assert "The file is not changed" in page.message.text.text()


def test_a_wrong_position_in_the_file_is_replaced_and_said(window, app, tmp_path, monkeypatch):  # noqa: F811
    from jbvbs.catalogues import solver

    path = picture_file(tmp_path)
    before = path.read_bytes()
    right = {"cards": {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg", "RADESYS": "ICRS", "CRVAL1": 150.0, "CRVAL2": 40.0,
                       "CRPIX1": 20.0, "CRPIX2": 20.0, "CD1_1": -0.001, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 0.001}, "source": solver.SOURCE}  # fmt: skip
    monkeypatch.setattr(solver, "correct", lambda e, at, m, client, check, say: (say(), (False, right))[1])
    page = opened(window, app, path)
    p = page.state.now.picture
    assert p.moved > 10 and "was wrong by" in page.message.text.text() and p.solved_by == solver.SOURCE
    x, y = p.to_pixels(150.0, 40.0)
    assert (x[0], p._turn(y[0])) == (pytest.approx(19), pytest.approx(19)) and path.read_bytes() == before
    again = pictures.open_picture(path)
    assert again.moved == pytest.approx(p.moved) and again.to_pixels(150.0, 40.0)[0] == pytest.approx(19)
    monkeypatch.setattr(solver, "correct", lambda *a: (False, None))
    page = opened(window, app, picture_file(tmp_path, "other.fits", OBJECT="other"))
    assert page.state.now.picture.doubtful and "probably wrong" in page.message.text.text()


def test_the_wall_works_offline_and_jumps(window, app, tmp_path):  # noqa: F811
    path = picture_file(tmp_path)
    answers_for(path)
    page = opened(window, app, path)
    assert len(page.targets) >= 5 and page.wall.isVisible() and page.furthest is None and page.badge_frame.isHidden()
    page.filter._chips[ds.GALAXY].click()
    first = page.targets[0]
    page.wall.picked.emit(first)
    settle(app)
    c = page.scene.box.viewRect().center()
    assert (c.x(), c.y()) == pytest.approx((first.x, first.y), abs=1) and page.panel.open_key == "object"
    assert page.name.text() == first.name and page.state.chosen is first
    page.sort_buttons.buttons["brightness"].click()
    assert page.targets[0].mag == min(t.mag for t in page.targets if t.mag is not None)
    first.seen = visible.SEEN
    page._changed()
    assert page.furthest is first and first.name in page.badge.text() and page.badge_frame.isVisible()


def test_every_kind_of_target_can_be_picked(window, app, tmp_path):  # noqa: F811
    path = picture_file(tmp_path)
    answers_for(path)
    page = opened(window, app, path)
    chips = page.filter._chips
    assert {t.kind for t in page.targets} >= {ds.GALAXY, ds.NEBULA} and ds.STAR in chips and ds.QUASAR not in chips
    for key in list(chips):
        chips[key].click()
        assert page.targets == deep_sky_wall.sort_targets(deep_sky_wall.pick(page.state.now.found.things, key), page.sort.key)
        page.wall.grab()
    for width, wide in ((860, False), (1920, True)):
        window.resize(width, 700)
        settle(app)
        assert page.filter.isVisible() == wide and page.filter_menu.isVisible() != wide
    page._fill_filter_menu()
    assert [a.text() for a in page.filter_menu.menu().actions()] == [b.text() for b in page.filter._chips.values()]
    chips["seen"].click()
    assert not page.targets and page.none.isVisible() and "None of the catalogued galaxies" in page.none.text()
    page.state.changed.emit()
    assert page.filter.key == "seen"  # an answer that arrives does not change what was picked


def test_click_and_labels(window, app, tmp_path):  # noqa: F811
    path = picture_file(tmp_path)
    answers_for(path)
    page = opened(window, app, path)
    crab = named(page.state.now.found.things, "M 1")
    page.scene.clicked.emit(crab.x, crab.y)
    settle(app)
    facts = dict(deep_sky.details(crab))
    assert {"What it is", "Distance", "Real size", "Its light left"} <= set(facts) and page.name.text() in ("M 1", page.state.chosen.name)
    page.scene.grab()
    page.kind_actions[ds.GALAXY].setChecked(False)
    assert not any(t.kind == ds.GALAXY for t in page.scene.visible_things())
    page.kind_actions[ds.STAR].setChecked(True)
    assert any(t.kind == ds.STAR for t in page.scene.visible_things())
    page.scene.grab()
    r = page.scene.label_places
    assert r and not any(a.intersects(b) for i, a in enumerate(r) for b in r[:i])


def test_the_page_is_saved_as_a_picture(window, app, tmp_path):  # noqa: F811
    path = picture_file(tmp_path)
    answers_for(path)
    page = opened(window, app, path)
    out = tmp_path / "wall.png"
    page.save_png(out)
    settle(app, lambda: out.exists(), 60)
    image = QImage(str(out))
    assert image.width() == deep_sky_wall.WIDTH and image.height() > 1500 and not out.with_name("wall.png.part").exists()


@pytest.mark.parametrize("size", [(860, 480), (1920, 1080)])
def test_the_page_fits(window, app, tmp_path, size):  # noqa: F811
    path = picture_file(tmp_path)
    answers_for(path)
    page = opened(window, app, path)
    window.resize(*size)
    page.choose(page.targets[0])
    settle(app)
    assert (window.width(), window.height()) == size


def test_a_new_theme_keeps_the_picture(window, app, tmp_path):  # noqa: F811
    path = picture_file(tmp_path)
    answers_for(path)
    n = len(opened(window, app, path).targets)
    window.set_theme("light")
    settle(app)
    window.navigate("deepsky")
    settle(app)
    assert n and len(window.pages["deepsky"].targets) == n
    window.set_theme("midnight")
    settle(app)


# ---- a real exposure ---------------------------------------------------------------------------
SUBS = os.environ.get("JBVBS_TEST_SUBS", "")


@pytest.mark.skipif(not SUBS, reason="no real exposures given")
def test_a_real_exposure_of_m1(window, app, tmp_path):  # noqa: F811
    path = sorted(Path(SUBS).glob("*.fit*"))[0]
    before = hashlib.sha256(path.read_bytes()).digest()
    answers_for(path)
    page = opened(window, app, path)
    stars = [t for t in page.state.now.found.things if t.kind == ds.STAR]
    lights = page.state.now.lights
    # The brightest stars of Gaia lie on something that was detected: place, scale and direction are all right.
    gaps = [float(np.hypot(lights.x - t.x, lights.y - t.y).min()) for t in stars[:100]]
    assert len(gaps) > 50 and np.median(gaps) < 3
    assert named(page.state.now.found.things, "M 1").kind == ds.NEBULA and not page.state.now.picture.is_stack
    assert hashlib.sha256(path.read_bytes()).digest() == before
