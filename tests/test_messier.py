"""The Messier collection. The pictures are integer arrays: they only check where things are cut out and stored."""

import json
import math
from datetime import date
from pathlib import Path

import pytest
from PySide6.QtGui import QImage
from test_deep_sky import answers_for, opened, picture_file
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.catalogues import starmap
from jbvbs.core import paths
from jbvbs.ingest import collection, pictures
from jbvbs.planning import messier as ms
from jbvbs.planning import tonight as tn
from jbvbs.ui import messier

LONDON, SYDNEY = (51.5, -0.1), (-33.9, 151.2)


def test_all_110_are_there_once():
    found = ms.objects()
    assert [ms.number(t) for t in found] == list(range(1, 111))
    assert all(t.size and t.mag and 0 <= t.ra < 360 and -90 <= t.dec <= 90 for t in found)
    assert found[101].other == "NGC 5866" and all(n in ms.NOTES for n in (24, 40, 73, 102))
    assert not {t.name for t in tn.targets()} & {t.name for t in ms.ODD}


@pytest.mark.parametrize(("number", "stars", "within"), [(40, 2, 1.0), (73, 4, 2.0)])
def test_the_added_places_hold_the_stars_they_are_about(number, stars, within):
    """Against the star list that comes with the application."""
    t = ms.objects()[number - 1]
    near = starmap.near(t.ra, t.dec, within / 60)
    assert len(near.mag) >= stars and max(near.mag[:stars]) < 12.5


def test_the_best_months():
    s = ms.seasons(LONDON, 2027)
    assert set(s[42].months) >= {12, 1} and not set(s[42].months) & {5, 6, 7, 8}
    assert s[7].months == () and "Low at your place" in ms.season_text(s[7])
    south = ms.seasons(SYDNEY, 2027)
    assert set(south[7].months) >= {6, 7} and "Never rises" in ms.season_text(south[82])


@pytest.mark.parametrize(
    ("months", "text"),
    [((1, 2, 11, 12), "November to February"), ((3,), "March"), (tuple(range(1, 13)), "All year"), ((5, 7, 8, 9, 10), "May to October"),
     ((2, 3, 4, 5, 8, 9), "February to September"), ((1, 2, 7, 8), "January to February, July to August")],
)  # fmt: skip
def test_months_in_words(months, text):
    assert ms.months_text(months) == text


def test_what_lies_in_a_picture(tmp_path):
    p = pictures.open_picture(picture_file(tmp_path))
    found = ms.inside(p)
    assert [t.name for t, _, _ in found] == ["M 1"]
    _, x, y = found[0]
    assert 0 <= x < p.shape[1] and 0 <= y < p.shape[0]


# ---- what is stored ------------------------------------------------------------------------------
@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("JBVBS_HOME", str(tmp_path / "home"))
    return tmp_path


def test_a_better_picture_takes_the_place_of_the_old_one(home):
    first = collection.put(42, b"one", "a.fits", date(2026, 12, 1))
    second = collection.put(42, b"two", "b.fits", None)
    collection.put(31, b"three", "c.fits", None)
    assert list(collection.load()) == [31, 42] and collection.load()[42] == second
    assert second.path.read_bytes() == b"two" and not first.path.exists()
    collection.set_date(42, date(2026, 11, 2))
    assert collection.load()[42].taken == "2026-11-02" and collection.load()[42].source == "b.fits"
    collection.remove(42)
    assert list(collection.load()) == [31] and not second.path.exists()


def test_a_damaged_list_loses_no_picture(home):
    collection.put(13, b"x", "a.fits", date(2026, 5, 1))
    (paths.collection_dir() / "collection.json").write_text("{ broken", "utf-8")
    assert list(collection.load()) == [13] and collection.load()[13].path.read_bytes() == b"x"
    collection.put(57, b"y", "b.fits", None)
    assert list(collection.load()) == [13, 57]


# ---- the page --------------------------------------------------------------------------------------
def view_of(window):  # noqa: F811
    window.navigate("deepsky", view="messier")
    return window.pages["deepsky"].messier


def test_a_picture_offers_its_objects(window, app, tmp_path):  # noqa: F811
    path = picture_file(tmp_path, **{"DATE-OBS": "2026-12-20T22:00:00"})
    before = path.read_bytes()
    answers_for(path)
    page = opened(window, app, path)
    assert page.offer.isVisible() and [f[0].name for f in page.messier_inside()] == ["M 1"]
    page._add(page.messier_inside())
    settle(app, lambda: 1 in page.messier.have)
    settle(app)
    e = page.messier.have[1]
    assert e.taken == "2026-12-20" and e.source == path.name and path.read_bytes() == before
    image = QImage(str(e.path))
    assert not image.isNull() and max(image.width(), image.height()) <= messier.KEPT
    page._changed()
    assert not page.offer.isVisible()  # not offered a second time
    d = messier.AddDialog(page, page.messier_inside(), page.messier.have)
    assert d.chosen() == [] and "replaces" in d.boxes[0][0].text()
    view = view_of(window)
    assert view.isVisible() and not page.host.isVisible() and view.head.text() == "1 of 110 collected"


def test_the_grid_filters_and_a_picture_can_be_added_by_hand(window, app, tmp_path):  # noqa: F811
    view = view_of(window)
    settle(app)
    assert len(view.grid.cards.shown) == 110 and view.hint.isVisible()
    m31 = ms.objects()[30]
    view.grid.picked.emit(m31)
    assert view.panel.open_key == "object" and view.name.text() == "M 31, Andromeda Galaxy" and not view.drop.isVisible()
    photo = QImage(1600, 1000, QImage.Format.Format_RGB32)
    photo.fill(0x406080)
    photo.save(str(tmp_path / "phone.png"))
    view.add_file(tmp_path / "phone.png")
    settle(app, lambda: 31 in view.have)
    settle(app)
    kept = QImage(str(view.have[31].path))
    assert max(kept.width(), kept.height()) == messier.KEPT and math.isclose(kept.width() / kept.height(), 1.6, abs_tol=0.01)
    assert view.have[31].taken == "" and view.photo.isVisible() and view.drop.isVisible() and not view.hint.isVisible()
    view.filter.go_to(messier.HAVE)
    assert [t.name for t in view.grid.cards.shown] == ["M 31"]
    view.filter.go_to(messier.MISSING)
    assert len(view.grid.cards.shown) == 109 and m31 not in view.grid.cards.shown
    view.filter.go_to(messier.NEXT)
    settle(app, lambda: view.no_place)
    assert view.place.isVisible() and not view.grid.isVisible()  # asks for the place


def test_a_file_that_is_no_picture_changes_nothing(window, app, tmp_path, monkeypatch):  # noqa: F811
    said = []
    monkeypatch.setattr(messier, "inform", lambda _p, title, *_: said.append(title))
    view = view_of(window)
    view.choose(ms.objects()[0])
    (tmp_path / "bad.png").write_bytes(b"no")
    view.add_file(tmp_path / "bad.png")
    settle(app, lambda: bool(said))
    assert view.have == {} and view.add.isEnabled()


def test_before_dawn_the_next_night_counts():
    for hours in (0.0, 0.1, 0.5):  # 2 January 2027, 05:59 UTC and later: the last minutes of the night, then twilight
        night = messier.next_night(2461407.75 + hours / 24, LONDON)
        assert night.begin > 2461408 and len(night.found) > 40
    assert messier.next_night(2461407.5, LONDON).begin < 2461408


def test_what_to_get_next(window, app, monkeypatch):  # noqa: F811
    monkeypatch.setattr(messier, "now_jd", lambda: 2461408.2)
    s = window.ctx.settings
    s.site_lat_deg, s.site_lon_deg = LONDON
    view = view_of(window)
    settle(app, lambda: view.night is not None, 30)
    view.filter.go_to(messier.NEXT)
    shown = view.grid.cards.shown
    assert shown and len(shown) < 110 and view.seasons
    points = [f.pick.points for f in view.tonight().values()]
    assert points == sorted(points, reverse=True) and " to " in view.grid.cards.line(shown[0])


def test_all_of_it_as_one_picture(window, app, tmp_path):  # noqa: F811
    photo = QImage(300, 200, QImage.Format.Format_RGB32)
    photo.fill(0xFF0000)
    collection.put(1, messier.jpeg(photo), "secret name.png", None)
    view = view_of(window)
    view.reload()
    out = tmp_path / "all.png"
    view.save_png(out)
    settle(app, out.exists, 60)
    settle(app)
    image = QImage(str(out))
    c = image.pixelColor(messier.MARGIN + 60, messier.MARGIN + 130 + 60)
    assert image.width() == messier.WIDTH and c.red() > 200 and c.green() < 40 and not Path(f"{out}.part").exists()
    assert json.loads((paths.collection_dir() / "collection.json").read_text("utf-8"))["1"]["source"] == "secret name.png"
