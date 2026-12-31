"""Sunspots in a picture. The picture is a real one: 9 May 2024, 10:00 UTC, courtesy of NASA/SDO and the HMI science team, made smaller.
The lists are the real ones of May 2024 (solarcyclescience.com) and NOAA's report of 9 May 2024."""

from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from jbvbs.catalogues.client import Client, OfflineMiss, Reply
from jbvbs.core.settings import Settings
from jbvbs.solar import archive, spots

DATA = Path(__file__).parent / "data"
PICTURE = DATA / "sun_20240509.jpg"
LIST = (DATA / "sunspot_groups_202405.txt").read_text(encoding="utf-8")
DAY = date(2024, 5, 9)
LARGEST = "AR 13664"  # the group behind the aurora of 10 May 2024


@lru_cache
def sun():
    return np.asarray(Image.open(PICTURE).convert("L")).astype(np.float32)


def measured(a):
    return spots.find(a, spots.disc(a))


def names(a, day=DAY, lists=None):
    best = spots.identify(measured(a), lists or archive.read(LIST), archive.day_number(day))
    return best[0], [best[1][j].name for _, j in best[0].pairs]


def test_the_edge_of_the_sun():
    d = spots.disc(sun())
    assert abs(d.x - 255.5) < 1 and abs(d.y - 255.5) < 1 and abs(d.radius - 236) < 2


def test_groups_get_their_names():
    f, found = names(sun())
    assert f.sure and f.unique and not f.mirrored and min(f.turn, 360 - f.turn) < 3
    assert found[0] == LARGEST and len(found) >= 5


@pytest.mark.parametrize("mirrored", [False, True])
def test_a_turned_or_mirrored_picture_is_understood(mirrored):
    turned = ndimage.rotate(sun(), 40, reshape=False, order=1)  # anticlockwise
    f, found = names(turned[:, ::-1] if mirrored else turned)
    assert f.sure and f.mirrored is mirrored and found[0] == LARGEST
    assert abs(f.turn - (320 if mirrored else 40)) < 3


def test_no_names_with_a_wrong_date():
    f, _ = names(sun(), date(2024, 5, 18))
    assert not f.sure


def test_the_date_is_found_from_the_spots():
    lists = archive.read(LIST)
    days = [(jd + h, k) for jd, k in lists.items() for h in (0.0, 0.25, 0.5, 0.75)]
    best = spots.dates(measured(sun()), days)
    assert abs(best[0].jd - archive.day_number(DAY) - 10 / 24) <= 0.3 and spots.sure(best, measured(sun()))
    assert not spots.sure(best, measured(sun())[:2])  # two groups are too few to tell


def test_pictures_without_a_whole_sun_are_refused():
    a = sun()
    for wrong in (a[:, :300], np.zeros((400, 400)), a[230:260, 230:260]):
        with pytest.raises(spots.NoSun):
            spots.disc(wrong)


def test_old_and_new_lists_are_read():
    old = archive.read("1947 121.439   1479402 0   17   93   12   66 0.701 136.4 324.9 -34.9 -36.1\n")
    ((jd, (g,)),) = old.items()
    assert jd == archive.day_number(date(1947, 1, 21)) + 0.439 and (g.name, g.lat, g.west, g.area) == ("Greenwich 14794", -34.9, -36.1, 66)
    ((_, (g,)),) = archive.read("1977 9 3.500     88200 0    0  130    0  120 0.900 290.0 122.9  24.0 -72.0\n").items()
    assert g.name == "AR 882"  # these years add two digits for the parts of a group
    daily = archive.read_daily((DATA / "sunspot_report_20240509.txt").read_text(encoding="utf-8"))
    ((jd, groups),) = daily.items()
    assert jd == archive.day_number(DAY) and LARGEST in [g.name for g in groups]
    f, found = names(sun(), lists=daily)
    assert f.sure and found[0] == LARGEST
    for wrong in ("", "<html>Page unavailable</html>"):
        with pytest.raises(ValueError):
            archive.read(wrong)
        with pytest.raises(ValueError):
            archive.read_daily(wrong)


def test_a_list_is_fetched_once_and_only_the_year_is_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("JBVBS_HOME", str(tmp_path))
    asked = []

    def answer(url, params):
        asked.append((url, params))
        return Reply(200, LIST)

    client = Client(None, Settings(online_enabled=True), transport=answer, sleep=lambda s: None)
    today = date(2026, 12, 31)
    for _ in range(2):
        assert archive.day_number(DAY) in archive.around(client, DAY, today)
    assert asked == [("https://solarcyclescience.com/AR_Database/g2024.txt", {})]
    offline = Client(None, Settings(online_enabled=False), transport=answer)
    assert archive.year(offline, 2024, today)  # the saved copy
    with pytest.raises(OfflineMiss):
        archive.year(offline, 2023, today)


def test_dates_in_file_names():
    from jbvbs.ui.sun_mine import date_in_name

    assert date_in_name("2024-05-09-1012_3-Sun.png") == DAY and date_in_name("Sun_20240509_101203.tif") == DAY
    assert date_in_name("IMG_20245099.jpg") is None and date_in_name("sun.png") is None and date_in_name("2999-01-01.png") is None


def test_the_page(app_home, monkeypatch):
    import time

    from PySide6.QtWidgets import QApplication

    from jbvbs.core.store import Store
    from jbvbs.ui import background, kit, theme
    from jbvbs.ui.context import AppContext
    from jbvbs.ui.sun_mine import MySun

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    background.pool()

    def until(ready):
        end = time.monotonic() + 30
        while not ready():
            assert time.monotonic() < end
            app.processEvents()
            time.sleep(0.01)

    monkeypatch.setattr(archive, "around", lambda client, d, today: archive.read(LIST))
    monkeypatch.setattr(archive, "year", lambda client, y, today: archive.read(LIST) if y == 2024 else {})
    monkeypatch.setattr(kit, "recall", lambda key, default=None: default)
    monkeypatch.setattr(kit, "remember", lambda key, value: None)
    store = Store()
    w = MySun(AppContext(store, Settings()))
    w.resize(1000, 700)
    w.show()
    w.open(str(PICTURE))
    until(lambda: w.named is not None)
    assert w.mine.taken == DAY and w.model.rowCount() >= 6 and "named" in w.result.text()  # the date is in the name of the file
    assert any(r.name == LARGEST for r in w.spot_rows())
    w.choose_date(date(2024, 5, 18))
    until(lambda: w.named is not None)
    assert "Is the date right?" in w.result.text() and not any(r.known for r in w.spot_rows())
    w.search()
    until(lambda: w.days.isVisible())
    w.days.layout().itemAt(0).widget().click()
    until(lambda: w.named is not None)
    assert w.mine.taken == DAY and any(r.name == LARGEST for r in w.spot_rows())
    w.open(str(DATA / "solar_published.json"))
    until(lambda: w.open_button.isEnabled())
    assert w.mine is None and "whole Sun" in w.picture.note
    w.close()
    background.pool().waitForDone()
    store.close()
