"""Fly through: distances, the picture without its stars, the way, and the video. Number patterns only, no made-up sky."""

import math
import sys

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage, QPainter
from test_deep_sky import opened, picture_file
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.catalogues import deepsky as ds
from jbvbs.core.errors import Cancelled, JbvbsError
from jbvbs.imaging import flight
from jbvbs.reporting import mp4
from jbvbs.ui import flight as ui

W, H = 320, 180
SPOTS = [(40, 30, 500.0), (250, 140, 1000.0), (160, 60, math.inf), (280, 40, 4000.0)]


def ramp():
    y, x = np.mgrid[:H, :W]
    return np.stack([20 + x // 16, 20 + y // 16, np.full((H, W), 30)], 2).astype(np.uint8)


def pattern():
    """A ramp of numbers with four small squares on it."""
    a = ramp()
    for x, y, _ in SPOTS:
        a[y - 1 : y + 2, x - 1 : x + 2] = 200
        a[y, x] = 230
    return a


def apart():
    return flight.take_apart(pattern(), np.array([(x, y) for x, y, _ in SPOTS], float), np.array([d for *_, d in SPOTS]), np.arange(4.0), 2.5)


def drawn(scene, w, h, gone=0.0, look=None):
    im = QImage(w, h, QImage.Format.Format_RGB32)
    p = QPainter(im)
    scene.draw(p, w, h, gone, look)
    p.end()
    return np.frombuffer(im.constBits(), np.uint8).reshape(h, w, 4)[..., 2::-1].astype(int)


def test_only_sure_parallaxes_give_a_distance():
    got = flight.years_of(np.array([1.0, 1.0, -2.0, np.nan, 0.0]), np.array([0.1, 0.3, 0.1, 0.1, 0.1]))
    assert got[0] == pytest.approx(3261.56) and np.isinf(got[1:]).all()


def test_rows_without_a_place_or_brightness_are_left_out():
    row = {"RA_ICRS": "10", "DE_ICRS": "20", "Gmag": "12", "Plx": "2", "e_Plx": "0.1"}
    ra, _, far, mag = flight.rows_to_arrays([row, row | {"Gmag": ""}, row | {"Plx": None}, {"RA_ICRS": "x"}])
    assert len(ra) == 2 and far[0] == pytest.approx(1630.78) and math.isinf(far[1]) and (mag == 12).all()


def test_the_stars_come_off_and_the_rest_stays():
    layers = apart()
    assert {(s.x, s.y, s.years) for s in layers.stars} == set(SPOTS) and len(layers.known) == 3
    assert np.abs(layers.flat.astype(int) - ramp()).max() <= 4


def test_a_place_without_a_star_takes_nothing():
    layers = flight.take_apart(ramp(), np.array([(100.0, 100.0), (-5.0, 3.0), (900.0, 3.0)]), np.full(3, 100.0), np.zeros(3), 2.5)
    assert not layers.stars and (layers.flat == ramp()).all()


def test_a_faint_star_takes_no_wisp_along():
    """Fifty equal squares, then two entries for faint stars: one on a broad patch, one on a knot that is too bright for it."""
    a = np.full((H, W, 3), 20, np.uint8)
    at = [(20 + 30 * (i % 10), 20 + 25 * (i // 10)) for i in range(50)]
    for x, y in at:
        a[y - 1 : y + 2, x - 1 : x + 2] = 90
        a[y, x] = 100
    yy, xx = np.mgrid[:H, :W]
    a[np.hypot(xx - 60, yy - 155) < 11] = 80
    a[155, 60] = 95
    a[154:157, 199:202] = 240
    a[155, 200] = 250
    places = np.array([*at, (60, 155), (200, 155)], float)
    layers = flight.take_apart(a, places, np.full(52, 900.0), np.arange(52.0), 2.5)
    assert len(layers.stars) == 51 and max(s.patch.shape[0] for s in layers.stars) <= 13
    assert (layers.flat[150:161, 198:203] == a[150:161, 198:203]).all()


def test_the_start_is_the_picture():
    layers = apart()
    scene = ui.Scene(layers, flight.route(layers, (200, 100), 30, 6000))
    assert np.abs(drawn(scene, W, H) - pattern()).max() <= 6


def test_near_stars_move_most_and_passed_ones_are_gone():
    layers = apart()
    scene = ui.Scene(layers, flight.Route(160, 90, math.inf, 600))
    seen = drawn(scene, W, H, 200).sum(2) > 400
    _, x = np.nonzero(seen)
    # at 1000 light years: 250.5 is 90.5 from the middle, after a fifth of the way 90.5 / 0.8
    assert abs(x[(x > 255) & (x < 278)].mean() - (160 + 90.5 / 0.8 - 0.5)) < 1.5
    assert seen[59:62, 159:162].all()  # no distance: it does not move
    nothing = drawn(scene, W, H, 600).sum(2) > 400
    assert not nothing[:, :100].any()  # the one at 500 is behind us


def test_the_way_ends_at_the_object_or_behind_the_stars():
    layers = apart()
    near = flight.route(layers, (100, 90), 60, 3000)
    assert near.end < 3000 and near.growth(near.end) == pytest.approx(180 / 57, rel=0.01)
    far = flight.route(layers, (100, 90), 60, 2.5e6)
    assert far.stars_end < 4000 and far.gone(0.5) == pytest.approx(far.stars_end) and far.gone(1) == pytest.approx(far.end) and far.growth(far.end) > 3
    for way in (near, far):
        at = [way.gone(s) for s in np.linspace(0, 1, 101)]
        assert at[0] == 0 and (np.diff(at) > 0).all()
    assert near.growth(near.gone(0.5)) == pytest.approx(near.growth(near.end) ** 0.5)  # it grows steadily from the start
    unknown = flight.route(layers, (100, 90), 60, None)
    assert unknown.growth(unknown.end) == 1 and unknown.end == far.stars_end


def test_the_view_never_leaves_the_picture():
    layers = apart()
    scene = ui.Scene(layers, flight.route(layers, (5, 5), 30, 3000))
    for w, h in ((W, H), (90, 160), (400, 100)):
        for share in (0, 0.5, 1):
            for look in (QPointF(), QPointF(9999, 9999), QPointF(-9999, -9999)):
                assert drawn(scene, w, h, scene.way.end * share, look).sum(2).min() > 30  # nowhere black


def test_it_starts_and_stops_gently():
    at = [flight.eased(t) for t in np.linspace(-0.1, 1.1, 200)]
    assert at[0] == 0 and at[-1] == pytest.approx(1) and (np.diff(at) >= 0).all() and flight.eased(0.5) == pytest.approx(0.5)


def test_distances_in_words():
    assert [ui.years(v) for v in (0, 7.4, 1234, 6523, 2_540_000)] == ["0", "7", "1,230", "6,520", "2.54 million"]


@pytest.mark.skipif(sys.platform != "win32", reason="the encoder of Windows")
def test_a_video_is_written_whole_or_not_at_all(tmp_path):
    frame = np.zeros((180, 320, 4), np.uint8)
    out = tmp_path / "a.mp4"
    assert mp4.write_mp4((frame + i for i in range(20)), out, 320, 180) == 20
    assert out.read_bytes()[4:8] == b"ftyp" and [f.name for f in tmp_path.iterdir()] == ["a.mp4"]

    def stopped():
        yield frame
        raise Cancelled

    before = out.read_bytes()
    with pytest.raises(Cancelled):
        mp4.write_mp4(stopped(), out, 320, 180)
    assert out.read_bytes() == before and [f.name for f in tmp_path.iterdir()] == ["a.mp4"]
    with pytest.raises(JbvbsError):
        mp4.write_mp4([frame], tmp_path / "b.mp4", 321, 180)


def test_every_kind_of_clip_has_its_size(app, monkeypatch):  # noqa: F811
    layers = apart()
    scene = ui.Scene(layers, flight.route(layers, (100, 90), 60, 3000))
    told = []
    monkeypatch.setattr(ui, "SECONDS", 0.2)
    monkeypatch.setattr(ui, "HOLD", (0.1, 0.1))
    for kind, (w, h, _) in ui.SIZES.items():
        made = list(ui.frames(scene, "M 1", kind, lambda: None, told.append))
        assert len(made) == ui.count(kind) and made[0].shape == (h, w, 4)
    assert told[-1] == 100


# ---- the window --------------------------------------------------------------------------------
def dialog(window, app, tmp_path, monkeypatch, layers, thing=None):  # noqa: F811
    page = opened(window, app, picture_file(tmp_path))
    page.state.now.found.things = [thing] if thing else []
    page.state.chosen = None
    monkeypatch.setattr(ui, "prepare", lambda *a: layers)
    monkeypatch.setattr(ui, "LEAST_STARS", 3)
    d = ui.FlightDialog(page, page.state, lambda: None)
    d.show()
    return d


def nebula():
    return ds.Thing(ds.NEBULA, "M 1", 83.63, 22.01, size=1.0, x=50.0, y=50.0)


def test_fly_and_type_the_distance(window, app, tmp_path, monkeypatch):  # noqa: F811
    d = dialog(window, app, tmp_path, monkeypatch, apart(), nebula())
    settle(app, lambda: d.layers is not None, 20)
    assert d.ask.isVisibleTo(d) and math.isinf(d.view.scene.way.object_years) and "not known" in d.about.text()
    d.typed.setValue(6500)
    assert d.view.scene.way.object_years == 6500 and "as you typed" in d.about.text()
    d.view.moved.emit(0.5)
    assert d.way.value() == 500 and d.view.gone == pytest.approx(d.view.scene.way.gone(0.5))
    d.toggle()
    assert d._timer.isActive()
    d.view.moved.emit(-0.1)  # steering by hand stops it
    assert not d._timer.isActive()
    assert not d.grab().isNull()
    d.done(0)
    again = ui.FlightDialog(d.parent(), d.state, lambda: None)
    settle(app, lambda: again.layers is not None, 20)
    assert again.distance() == 6500  # remembered
    for x in (again, d):
        x.done(0)
        x.deleteLater()


@pytest.mark.skipif(sys.platform != "win32", reason="the encoder of Windows")
def test_save_from_the_window(window, app, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ui, "SECONDS", 0.5)
    monkeypatch.setattr(ui, "HOLD", (0.1, 0.1))
    d = dialog(window, app, tmp_path, monkeypatch, apart(), nebula())
    settle(app, lambda: d.layers is not None, 20)
    for kind, name, start in ((ui.UPRIGHT, "a.mp4", b"ftyp"), (ui.GIF, "a.gif", b"GIF8")):
        out = tmp_path / name
        monkeypatch.setattr(ui.exports, "ask_path", lambda *a, out=out: out)
        d._save(kind)
        settle(app, d.save.isEnabled, 40)
        assert start in out.read_bytes()[:8] and "Saved" in d.saved.text.text()
    out = tmp_path / "given up.mp4"
    monkeypatch.setattr(ui, "SECONDS", 60.0)
    monkeypatch.setattr(ui.exports, "ask_path", lambda *a: out)
    d._save(ui.WIDE)
    d.done(0)
    settle(app, d.save.isEnabled, 40)
    assert not out.exists() and not list(tmp_path.glob("*.part*"))
    d.deleteLater()


def test_too_few_stars_are_said(window, app, tmp_path, monkeypatch):  # noqa: F811
    empty = flight.Layers(ramp(), [])
    d = dialog(window, app, tmp_path, monkeypatch, empty)
    settle(app, lambda: d.message.isVisibleTo(d), 20)
    assert "too few" in d.message.text.text() and not d.view.isVisibleTo(d)
    d.done(0)
    d.deleteLater()


def test_the_object_to_fly_to(window, app, tmp_path):  # noqa: F811
    o = opened(window, app, picture_file(tmp_path)).state.now
    small, large = nebula(), nebula()
    large.size, huge = 1.5, nebula()
    huge.size = 5000.0  # wider than the picture
    galaxy = ds.Thing(ds.GALAXY, "G", 83.6, 22.0, size=2.0, x=9.0, y=9.0)
    o.found.things = [small, galaxy, huge, large]
    assert ui.main_object(o, None) is large and ui.main_object(o, galaxy) is galaxy
    o.found.things = []
    assert ui.main_object(o, None) is None
