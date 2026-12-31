"""Names and heights on the user's own Moon photo, tried on NASA's photos from the Space Station (tests/data, docs/CREDITS.md)."""

import math
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from jbvbs.lunar import photo, places, relief
from jbvbs.ui.moon_mine import julian, stamp_of

DATA = Path(__file__).parent / "data"
MAY = DATA / "moon_2024-05-16.jpg"  # a half Moon
JUNE = DATA / "moon_2021-06-21.jpg"  # more than half


def picture(path):
    return photo.grey(np.asarray(Image.open(path)))


@pytest.fixture(scope="module")
def ground():
    return relief.load(1)


@pytest.fixture(scope="module")
def may(ground):
    return photo.find(picture(MAY), ground)


@pytest.fixture(scope="module")
def june(ground):
    return photo.find(picture(JUNE), ground)


def test_the_day_can_be_told_from_the_picture(may, june):
    """Nothing but the ground and the shadows is used, so a match on the right day shows that both are read rightly."""
    for fit, day in ((may, date(2024, 5, 16)), (june, date(2021, 6, 21))):
        assert fit.sun_sure and not fit.mirrored and fit.miss < 0.5
        jd = julian(day)
        assert photo.moment(fit, jd - 0.1, jd + 1.1).fits
        assert -0.5 < photo.moment(fit, jd - 14, jd + 14).jd - jd < 1.5
        assert not photo.moment(fit, jd - 4, jd - 3).fits


def test_seas_are_dark_where_their_names_are(june):
    a = picture(JUNE)

    def light(name):
        p = places.named(name)
        x, y, z = june.to_picture(p.lat, p.lon)
        assert z > 0.2
        return float(a[int(y) - 1 : int(y) + 2, int(x) - 1 : int(x) + 2].mean())

    bright = min(light(n) for n in ("Tycho", "Proclus"))
    for sea in ("Mare Crisium", "Mare Serenitatis", "Mare Tranquillitatis", "Mare Imbrium"):
        assert light(sea) < 0.85 * bright


def test_a_mirrored_and_turned_photo_gives_the_same_places(june, ground):
    a = picture(JUNE)
    h, w = a.shape
    other = photo.find(np.rot90(a[:, ::-1]), ground)  # first left and right change places, then a quarter turn to the left
    assert other.mirrored
    for name in ("Tycho", "Copernicus", "Mare Crisium"):
        p = places.named(name)
        x, y, _ = june.to_picture(p.lat, p.lon)
        u, v, _ = other.to_picture(p.lat, p.lon)
        assert math.hypot(u - y, v - x) < 1.5  # what was at x stands now at w - 1 - x, and after the turn that far from the lower edge


def test_back_and_forth(june):
    for lat, lon in ((0, 0), (40, -30), (-50, 20)):
        x, y, _ = june.to_picture(lat, lon)
        assert june.to_moon(x, y) == pytest.approx((lat, lon), abs=1e-6)
        v = np.array([math.cos(math.radians(lat)) * math.cos(math.radians(lon)), math.cos(math.radians(lat)) * math.sin(math.radians(lon)), math.sin(math.radians(lat))])
        assert june.seen(v) == pytest.approx((x, y))


def test_other_things_are_not_taken_for_the_moon(ground):
    with pytest.raises(photo.NoMoon):
        photo.find(picture(DATA / "sun_20240509.jpg"), ground)
    with pytest.raises(photo.NoMoon):
        photo.find(np.zeros((300, 300)), ground)


def test_height_from_a_shadow():
    # by hand: 10 km of shadow under a Sun 10 degrees high. On flat ground 10 km x tan 10 = 1763 m; the ball bends away by d x d / 2 R = 29 m
    assert photo.height_from(10 / 1737.4, math.radians(10)) == pytest.approx(1763 + 29, abs=6)
    assert photo.height_from(0, math.radians(10)) == 0


def test_no_heights_without_shadows(june, ground):
    assert photo.shadows(picture(JUNE), photo.replace(june, sun_sure=False), ground) == []


def test_when_the_file_says_it_was_taken():
    s = stamp_of("2024-05-09-1012_3-Moon.png", None, None, False)
    assert s.words == "9 May 2024, 10:12" and not s.guess and (s.low + s.high) / 2 == pytest.approx(julian(date(2024, 5, 9)) + (10 + 12 / 60) / 24)
    s = stamp_of("2024-05-09-1012_3-Moon.png", "2024-05-10T21:30:05", None, False)
    assert s.words == "10 May 2024, 21:30"
    s = stamp_of("moon.png", None, date(2024, 5, 9), True)
    assert s.guess and s.words == "9 May 2024" and s.high - s.low > 2
    assert stamp_of("moon.png", None, None, True) is None


# ---- the page ------------------------------------------------------------------------------------------------
@pytest.fixture
def view(app_home, monkeypatch):
    import time

    from PySide6.QtWidgets import QApplication

    from jbvbs.core.settings import Settings
    from jbvbs.core.store import Store
    from jbvbs.ui import background, theme
    from jbvbs.ui.context import AppContext
    from jbvbs.ui.moon_mine import MyMoon

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    store = Store()
    w = MyMoon(AppContext(store, Settings()))
    w.resize(1000, 760)
    w.show()

    def opened(path):
        w.open(str(path))
        end = time.monotonic() + 90
        while not w.open_button.isEnabled():
            assert time.monotonic() < end
            app.processEvents()
            time.sleep(0.01)
        return w

    yield opened
    w.close()
    background.pool().waitForDone(20000)
    app.processEvents()
    store.close()


def test_names_and_the_wrong_clock(view, tmp_path):
    shutil.copy(JUNE, tmp_path / "2021-06-17-2130_0-Moon.jpg")  # four days before it was taken
    w = view(tmp_path / "2021-06-17-2130_0-Moon.jpg")
    assert w.mine is not None
    w.picture.repaint()
    named = {p.name for p, _ in w.picture.shown}
    assert "Mare Tranquillitatis" in named and len(named) >= 8
    words = w.date_words()
    assert "17 June 2021, 21:30" in words and any(d in words for d in ("20 Jun 2021", "21 Jun 2021", "22 Jun 2021"))
    # a click on a crater says what it is, and the view stays in the photo
    tycho = places.named("Tycho")
    w.picture.choose(tycho, close=True)
    w.picture.repaint()
    at, z = w.picture.screen(tycho)
    assert z > 0 and w.picture.place_at(at) == tycho
    w._picked(tycho)
    assert w.about_place.text().startswith("Tycho, crater, ")
    assert not w.labelled().isNull()
    w.picture.whole()
    assert w.picture.zoom == 1.0


def test_the_right_date_says_nothing(view, tmp_path):
    shutil.copy(JUNE, tmp_path / "2021-06-21.jpg")
    w = view(tmp_path / "2021-06-21.jpg")
    assert w.mine.claimed.fits and w.date_words() is None and not w.message.isVisible()


def test_a_file_without_a_moon(view):
    w = view(DATA / "sun_20240509.jpg")
    assert w.mine is None and "Open a photo of the Moon" in w.picture.wait
