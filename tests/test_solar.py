"""The Sun against published values (tests/data/solar_published.json), real NOAA answers of 27 December 2026, and the Solar page."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from jbvbs.catalogues.client import Client, OfflineMiss, Reply
from jbvbs.core.settings import Settings
from jbvbs.planetary import theory as th
from jbvbs.planetary import tonight, views
from jbvbs.solar import eclipses as ec
from jbvbs.solar import online, station, sun, weather

DATA = Path(__file__).parent / "data"
PUBLISHED = json.loads((DATA / "solar_published.json").read_text(encoding="utf-8"))
NOAA = json.loads((DATA / "solar_noaa.json").read_text(encoding="utf-8"))
TAKEN = 2461402.0 + 5.75 / 24  # the picture of 27 December 2026, 17:45 UTC
NOW = 2461402.0 + 6.4 / 24
LONDON, SYDNEY, TROMSO, QUITO = (51.5, -0.1), (-33.9, 151.2), (69.6, 18.9), (0.0, -78.5)
ORBIT = station.Orbit(*PUBLISHED["station"]["orbit"])
KIND = {"T": ec.TOTAL, "A": ec.ANNULAR, "H": ec.HYBRID, "P": ec.PARTIAL}
SECOND = 1 / 86400


@lru_cache
def aurora_text():
    d = np.load(DATA / "solar_aurora.npz")
    grid = d["grid"].tolist()
    points = [[a, b - 90, grid[a][b]] for a in range(360) for b in range(181)]
    return json.dumps({"Observation Time": str(d["at"]), "Forecast Time": str(d["until"]), "coordinates": points})


# ---- how the Sun stands ----------------------------------------------------------------------------
def test_tilt_and_rotation_agree_with_jpl():
    for jd, lon, tilt, axis in PUBLISHED["stand"]:
        s = sun.stand(jd)
        assert abs((s.lon - lon + 180) % 360 - 180) < 0.001 and abs(s.tilt - tilt) < 0.001 and abs((s.axis - axis + 180) % 360 - 180) < 0.005


def test_day_works_anywhere():
    for site in (LONDON, SYDNEY, TROMSO, QUITO, (89.9, 0.0), (-89.9, 179.9), (0.0, -179.9), (0.0, 180.0)):
        for jd in np.arange(2461041.5, 2461406.5, 45.3):
            d = sun.day_of(jd, site)
            assert d.jd[0] <= jd <= d.jd[-1] and (abs(site[0]) > 80 or abs(d.noon - d.jd[0] - 0.5) < 0.02)  # at the poles it hardly rises or falls
            if d.rise and d.set:
                assert d.rise < d.noon < d.set
            assert d.best is None or (d.highest >= 5 and d.best[0] < d.best[1] <= d.noon + 0.05)
    assert sun.day_of(2461402, TROMSO).never_up and sun.day_of(2461213, TROMSO).never_down


def test_straight_up_seen_at_the_sun():
    """At noon the zenith is north of the Sun in London and south of it in Sydney; in the morning in London it is to the west."""
    noon = sun.day_of(NOW, LONDON).noon
    assert abs(sun.zenith_angle(noon, LONDON)) < 1 and abs(abs(sun.zenith_angle(sun.day_of(NOW, SYDNEY).noon, SYDNEY)) - 180) < 3
    assert sun.zenith_angle(noon - 0.1, LONDON) < -10 and sun.zenith_angle(noon + 0.1, LONDON) > 10


def test_groups_turn_with_the_sun():
    a, b = (weather.read_regions(json.dumps([r for r in NOAA["regions"] if r["observed_date"] == d])) for d in ("2026-12-26", "2026-12-27"))
    later = {g["region"]: g for g in b["groups"]}
    for g in a["groups"]:
        lead = sun.lead(g["latitude"], g["carrington_longitude"], a["valid"], b["valid"])
        seen = sun.lead(later[g["region"]]["latitude"], later[g["region"]]["carrington_longitude"], b["valid"], b["valid"])
        assert abs(lead - seen) < 2.5  # NOAA gives whole degrees, and spots move by themselves too
        gone = sun.gone(g["latitude"], g["carrington_longitude"], a["valid"], a["valid"])
        assert abs(sun.lead(g["latitude"], g["carrington_longitude"], a["valid"], gone) - 90) < 0.01 and 5 < gone - a["valid"] < 14


# ---- eclipses --------------------------------------------------------------------------------------
def test_every_eclipse_of_forty_years_agrees_with_nasa():
    mine = ec.eclipses(2459215.5, 40 * 365.25)
    published = PUBLISHED["catalogue"]
    assert len(mine) == len(published) == 89
    off = []
    for (tt, _, kind, gamma, magnitude), e in zip(published, mine, strict=True):
        off.append((e.greatest + th.TT_MINUS_UTC - tt) / SECOND)
        assert e.kind == KIND[kind[0]] and abs(e.gamma - gamma) < 0.0015 and abs(e.magnitude - magnitude) < 0.002, (tt, e)
    off = np.abs(off)
    print(f"greatest eclipse: median {np.median(off):.1f} s, worst {off.max():.1f} s")
    assert np.median(off) < 6 and off.max() < 20


@pytest.mark.parametrize("day", PUBLISHED["paths"])
def test_the_middle_of_the_path(day):
    """On NASA's central line it is total, or a ring, for as long as NASA says and at the time it says."""
    rows = PUBLISHED["paths"][day]
    (e,) = ec.eclipses(rows[0][0] - 1, 3)
    delta_t = PUBLISHED["paths_delta_t"][day]
    times, lengths = [], []
    for jd, lat, lon, seconds in rows:
        # the Earth turns under the shadow: with another Delta T the same path lies a little further east or west
        shift = (delta_t - 69.184) * 15.041 / 3600
        h = ec.local(e, (lat, lon + shift))
        assert h.kind in (ec.TOTAL, ec.ANNULAR) and h.inner
        times.append((h.best - jd) / SECOND + 69.184 - delta_t)
        lengths.append((h.inner[1] - h.inner[0]) / SECOND - seconds)
    print(day, f"time {np.abs(times).max():.1f} s, length {np.abs(lengths).max():.1f} s")
    assert np.abs(times).max() < 20 and np.abs(lengths).max() < 3


def test_what_places_see_agrees_with_the_naval_observatory():
    names = {"Eclipse Begins": lambda h: h.begin, "Eclipse Ends": lambda h: h.end, "Maximum Eclipse": lambda h: h.best, "Totality Begins": lambda h: h.inner[0],
             "Totality Ends": lambda h: h.inner[1], "Annularity Begins": lambda h: h.inner[0], "Annularity Ends": lambda h: h.inner[1]}  # fmt: skip
    off = []
    for p in PUBLISHED["places"]:
        when = p["times"]["Maximum Eclipse"]
        (e,) = ec.eclipses(when - 1, 2)
        h = ec.local(e, (p["lat"], p["lon"]), p["metres"])
        assert abs(h.covered * 100 - p["covered"]) < 0.15
        assert h.kind == ec.TOTAL or abs(h.magnitude - p["magnitude"]) < 0.002 or h.kind == ec.ANNULAR
        off += [(names[n](h) - t) / SECOND for n, t in p["times"].items()]
    print(f"{len(off)} times: worst {np.abs(off).max():.1f} s, on average {np.abs(off).mean():.1f} s")
    assert len(off) >= 20 and np.abs(off).max() < 15


def test_eclipses_where_the_sun_rises_or_sets_and_where_nothing_is_seen():
    (e,) = ec.eclipses(2461264.5, 3)  # 12 August 2026
    spain = ec.local(e, (39.57, 2.65))  # Palma: total just before sunset
    assert spain.kind == ec.TOTAL and spain.sets and not spain.rises and 0 < spain.height < 5
    assert ec.local(e, SYDNEY) is None
    assert ec.covered(np.array([0.0, 0.6, 0.27]), np.array([0.27] * 3), np.array([0.28, 0.27, 0.27]))[:2].tolist() == [1.0, 0.0]


# ---- the space station ------------------------------------------------------------------------------
def test_station_against_nasas_own_orbit():
    """NASA's file was nine days old by then, so the two differ along the orbit by seconds, but hardly across it."""
    t, *v = np.array(PUBLISHED["station"]["places"]).T
    matrix, turn = tonight.to_date(t)
    nasa = station._turned(np.einsum("nij,nj->ni", matrix, np.stack(v, axis=1)), turn)
    assert np.linalg.norm(ORBIT.places(t) - nasa, axis=1).max() < 45  # km, of an orbit that is 6800 km wide
    assert np.abs(np.linalg.norm(ORBIT.places(t), axis=1) - np.linalg.norm(nasa, axis=1)).max() < 1.0


@pytest.mark.parametrize("site", [LONDON, SYDNEY, QUITO])
def test_transits_agree_with_astropy(site):
    """The same station, Sun and Moon by another library: at the given spot and time the two stand on one line."""
    import astropy.units as u
    from astropy.coordinates import (
        ITRS,
        TEME,
        CartesianRepresentation,
        EarthLocation,
        get_body,
    )
    from astropy.time import Time
    from astropy.utils import iers
    from sgp4.api import Satrec

    found = station.transits(ORBIT, site, NOW, 100)
    assert found
    with iers.conf.set_temp("auto_download", False):
        for x in found:
            t = Time(x.jd, format="jd", scale="utc")
            _, place, _ = Satrec.twoline2rv(ORBIT.line1, ORBIT.line2).sgp4(t.jd1, t.jd2)
            here = EarthLocation(lat=x.lat, lon=x.lon)
            to_station = TEME(CartesianRepresentation(place * u.km), obstime=t).transform_to(ITRS(obstime=t)).cartesian.xyz - here.get_itrs(t).cartesian.xyz
            to_body = get_body(x.body, t, here).transform_to(ITRS(obstime=t)).cartesian.xyz - here.get_itrs(t).cartesian.xyz
            apart = views.separation(to_station.to_value(u.km), to_body.to_value(u.km))
            assert apart < 0.02, x  # a disc is half a degree wide
            fine = x.jd + np.linspace(-2, 2, 4001) * SECOND
            inside = fine[station.apart(ORBIT, x.body, fine, x.lat, x.lon) < 0.26]
            assert abs((inside[-1] - inside[0]) / SECOND - x.seconds) < 0.1
            assert station.apart(ORBIT, x.body, fine, *site).min() > 0.2 or x.here


def test_an_old_orbit_is_not_used():
    assert station.transits(ORBIT, LONDON, ORBIT.epoch + station.TRUSTED_DAYS + 0.1, 5000) == []
    assert all(x.age <= station.TRUSTED_DAYS for x in station.transits(ORBIT, QUITO, NOW, 300))
    assert station.seconds_off(0) < station.seconds_off(2) < station.seconds_off(5)
    damaged = PUBLISHED["station"]["orbit"][0].replace("26360", "26361") + "\n" + PUBLISHED["station"]["orbit"][1]
    for text in ("", "<html>Error</html>", damaged):
        with pytest.raises(ValueError):
            station.read(text)


# ---- NOAA ------------------------------------------------------------------------------------------
def test_reading_noaa():
    r = weather.read_regions(json.dumps(NOAA["regions"]))
    assert r["day"] == "2026-12-27" and [g["region"] for g in r["groups"]] == [4598, 4599, 4600, 4597]
    assert weather.earths_words(90) == "2.1 times the Earth" and weather.earths(1000) == pytest.approx(23.9, abs=0.1)
    assert weather.risk({"c_flare_probability": 99, "m_flare_probability": 45, "x_flare_probability": 5})[0] == "High"
    x = weather.read_xrays(json.dumps(NOAA["xrays"]))
    assert weather.flare_class(x[-1][1]) == "B4.1" and weather.flare_class(1e-4) == "X1.0" and weather.flare_class(9.96e-6) == "C9.9"
    f = weather.read_flares(json.dumps(NOAA["flares"]))
    assert f[0]["size"] == "B6.8" and f[0]["peak"] > f[-1]["peak"] and weather.read_flares("[]") == []
    assert weather.read_wind(json.dumps(NOAA["wind"]))["speed"] == 398 and weather.read_field(json.dumps(NOAA["field"]))["total"] == 4
    assert any(k[2] for k in weather.read_kp(json.dumps(NOAA["kp"])))
    for read in (weather.read_regions, weather.read_xrays, weather.read_flares, weather.read_wind, weather.read_field, weather.read_kp, weather.read_aurora):
        for text in ("<html>", "{}", '[{"a": 1}]'):
            with pytest.raises((ValueError, KeyError, TypeError)):  # all of them count as not understood
                read(text)


def test_aurora_in_both_hemispheres():
    grid = weather.read_aurora(aurora_text())["grid"]
    assert weather.aurora_at(grid, TROMSO).overhead > 5 and "north" in weather.aurora_at(grid, TROMSO).words
    assert weather.aurora_at(grid, QUITO) == weather.Chance(0, 0, "Practically none")
    for site in ((90, 180), (-90, -180), (-70.0, 359.9)):
        assert 0 <= weather.aurora_at(grid, site).nearby <= 100


# ---- saved copies and privacy ------------------------------------------------------------------------
class Net:
    """Stands for the internet with the real answers, and writes down everything that is asked."""

    def __init__(self):
        self.asked, self.down = [], False

    def __call__(self, url, params):
        self.asked.append((url, dict(params)))
        if self.down:
            return Reply(404, "", None, b"")
        name = url.rsplit("/", 1)[-1]
        if "sdo" in url:
            view = params.get("P", "").removeprefix("*_1024_").removesuffix(".jpg")
            body = (DATA / "sun_visible.jpg").read_bytes() if name else NOAA["listing"].replace("HMIIC", view).encode()
            return Reply(200, "", None, body)
        key = {"solar_regions.json": "regions", "xrays-3-day.json": "xrays", "xray-flares-7-day.json": "flares", "solar-wind-speed.json": "wind",
               "solar-wind-mag-field.json": "field", "noaa-planetary-k-index-forecast.json": "kp"}.get(name)  # fmt: skip
        text = json.dumps(NOAA[key]) if key else aurora_text() if "ovation" in name else "ISS\n" + "\n".join(PUBLISHED["station"]["orbit"])
        return Reply(200, text, None, text.encode())


@pytest.fixture
def net(monkeypatch):
    from jbvbs.catalogues import client

    n = Net()
    monkeypatch.setattr(client, "http_transport", lambda *_: n)
    monkeypatch.setattr(client, "MIN_INTERVAL_S", 0)
    monkeypatch.setattr(online.time, "time", lambda: (NOW - 2440587.5) * 86400)
    return n


def test_saved_copies_keep_their_age(app_home, net):
    cfg = Settings()
    keys = (*online.PICTURE, *online.SOURCES)
    problems = online.fetch(Client(None, cfg), keys)
    assert set(problems) == set(keys) and not net.asked  # switched off: nothing leaves the computer
    cfg.online_enabled = True
    assert online.fetch(Client(None, cfg), keys) == {}
    s = online.load("visible")
    assert s.seen == pytest.approx(TAKEN, abs=1e-6) and s.fresh(NOW) and not s.fresh(NOW + 1) and s.data.startswith(b"\xff\xd8")
    assert online.load("station").seen == pytest.approx(ORBIT.epoch) and online.load("xrays").seen < NOW
    asked = len(net.asked)
    assert online.fetch(Client(None, cfg), keys) == {} and len(net.asked) == asked  # not again so soon
    online.fetch(Client(None, cfg), ("station",), pressed=True)
    assert len(net.asked) == asked  # CelesTrak's rule holds even when Update is pressed
    net.down = True
    problems = online.fetch(Client(None, cfg), ("visible", "xrays"), pressed=True)
    assert set(problems) == {"visible", "xrays"} and online.load("visible").seen == s.seen
    (online.folder() / "wind.json").write_text("{", encoding="utf-8")
    assert online.load("wind") is None
    assert [online.ago(d) for d in (0, 0.02, 0.5, 9)] == ["just now", "29 minutes ago", "12 hours ago", "9 days ago"]
    with pytest.raises(OfflineMiss):
        Client(None, Settings()).download(online.Service("x", "x", ("https://x",)), {}, str)


def test_after_midnight_the_picture_comes_from_the_day_before(app_home, net, monkeypatch):
    cfg = Settings()
    cfg.online_enabled = True
    whole = net.__call__

    def early(url, params):
        return Reply(404, "", None, b"") if url.endswith("/2026/12/28/") else whole(url, params)

    monkeypatch.setattr(online.time, "time", lambda: (2461402.503 - 2440587.5) * 86400)
    assert online.fetch(Client(None, cfg, transport=early), ("visible",)) == {} and online.load("visible").seen == pytest.approx(TAKEN, abs=1e-6)


# ---- the page --------------------------------------------------------------------------------------
@pytest.fixture
def page(app_home, net, monkeypatch):
    import time

    from PySide6.QtWidgets import QApplication

    from jbvbs.core.store import Store
    from jbvbs.ui import background, planetary, registry, solar, theme
    from jbvbs.ui.context import AppContext

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    clock = [NOW]
    for m in (planetary, solar):
        monkeypatch.setattr(m, "now_jd", lambda: clock[0])
    monkeypatch.setattr(online.time, "time", lambda: (clock[0] - 2440587.5) * 86400)
    store = Store()
    p = solar.SolarPage(AppContext(store, Settings()), registry.entry("solar"))
    p.resize(1200, 760)
    p.show()

    def settle(until=lambda: True, seconds=40):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            if until():
                return
            time.sleep(0.01)
        raise AssertionError("took too long")

    p.settle, p.at = settle, clock
    p.refresh()
    settle(lambda: p._made > 0)
    yield p
    p.close()
    background.pool().waitForDone(20000)
    app.processEvents()
    store.close()


def go(page, key):
    page.chips._chips[key].click()


def shown(facts):
    return [facts._grid.itemAt(i).widget().text() for i in range(facts._grid.count())]


def live(page, site=LONDON):
    page.ctx.settings.online_enabled = True
    page.ctx.settings.site_lat_deg, page.ctx.settings.site_lon_deg = site
    page.ctx.settings_changed.emit()
    page.settle(lambda: page.site == site)


def test_the_tile_opens_the_page():
    from jbvbs.ui import registry
    from jbvbs.ui.sections import SECTIONS

    (tile,) = (s for s in SECTIONS if s.title == "Solar")
    assert tile.ready and registry.load(registry.entry("solar")).__name__ == "SolarPage"


def test_the_warning_is_always_there(page):
    from jbvbs.ui.solar import CHIPS, SAFETY

    assert "never look at the sun" in SAFETY.lower() and "filter on the front" in SAFETY
    for site in (None, LONDON):
        if site:
            live(page)
        for key, _ in CHIPS:
            go(page, key)
            assert page.safety.isVisible() and page.safety.text.text() == SAFETY and not page.safety._close.isVisible()


def test_offline_it_says_so_and_asks_nothing(page, net):
    assert "switched off" in page.message.text.text() and page.message.isVisible() and page.update_button.isHidden()
    assert page.picture.picture is None and "Nothing is saved" in page.picture.empty
    for key in ("activity", "today", "eclipses", "station"):
        go(page, key)
        assert page.isVisible()
    assert not net.asked and page.stack.currentWidget() is page.place_page


def test_the_place_is_never_sent(page, net):
    from jbvbs.ui.solar import CHIPS

    live(page, (48.8765, 12.3456))
    for key, _ in CHIPS:
        go(page, key)
        page.settle(lambda: not page._busy)
    for kind in online.PICTURE:
        page.chips._pick("now")
        page.kind.pick(kind)
        page.settle(lambda: not page._busy)
    page.settle(lambda: all(online.load(k) for k in (*online.PICTURE, *online.SOURCES)))
    allowed = {s.url for s in online.SOURCES.values()}
    for url, params in net.asked:
        assert url in allowed or re.fullmatch(re.escape(online.SDO) + r"\d{4}/\d\d/\d\d/(\d{8}_\d{6}_1024_\w+\.jpg)?", url), url
        assert params in ({}, online.PARAMS["station"]) or re.fullmatch(r"\*_1024_\w+\.jpg", params["P"])
        assert not any(x in url + str(params) for x in ("48.8", "12.3", "48,8"))


def test_the_names_lie_on_the_spots(page):
    """In the real picture the dark spots of the larger groups are inside or close to their circles."""
    from PIL import Image

    live(page)
    page.settle(lambda: page.picture.picture is not None and len(page.picture.groups) == 4)
    page.picture.grab()
    assert {n.text for n, _ in page.picture.names} == {"AR 4597", "AR 4598", "AR 4599", "AR 4600"}
    with Image.open(DATA / "sun_visible.jpg") as im:
        a = np.asarray(im.convert("L"), float)
    r = sun.stand(TAKEN).size / 2 / (0.504 * 4096) * len(a)
    row = np.flatnonzero(a[len(a) // 2] > 60)
    assert abs((row[-1] - row[0]) / 2 - r) < 2  # the disc is as large as calculated
    for g in page.picture.groups:
        if g.name in ("AR 4597", "AR 4600"):
            x, y = int(len(a) / 2 + g.west * r), int(len(a) / 2 - g.north * r)
            box = a[y - 9 : y + 10, x - 9 : x + 10]
            assert box.min() < 0.75 * np.median(box), g


def test_old_data_are_never_shown_as_new(page):
    live(page)
    page.settle(lambda: page.picture.picture is not None)
    assert page.now_age.text().startswith("Latest picture") and not page.picture.old
    go(page, "activity")
    page.settle(lambda: "aurora" in page.saved)
    texts = lambda: " | ".join(shown(page.activity_facts))  # noqa: E731
    page._fill()
    assert "right now" in texts() and "Old data" not in texts()
    go(page, "station")
    page.settle(lambda: not page._waiting and bool(page.passes))
    page.near.pick(100)
    assert page.pass_model.rows and "26 hours ago" in page.station_age.text() and "±" in shown(page.pass_facts)[1]

    page.ctx.settings.online_enabled = False
    page.at[0] = NOW + 9
    page._minute()
    assert page.pass_model.rows == [] and page.pass_table.isHidden() and "too old to trust" in page.station_none.text()
    go(page, "now")
    assert page.now_age.text().startswith("Saved picture, not the Sun as it is now") and "9 days ago" in page.now_age.text() and page.picture.old
    go(page, "activity")
    assert "right now" not in texts() and texts().count("Old data, 9 days ago") >= 4 and "Not known" in texts() and "Old data" in page.graph_age.text()
    go(page, "spots")
    assert all(page._risk(r) == "Not known" for r in page.spot_model.rows)
    assert "Old list" in page.spots_age.text() and any("turned out of view" in page._gone_text(r) for r in page.spot_model.rows)


@pytest.mark.parametrize("site", [LONDON, SYDNEY, TROMSO])
def test_eclipses_and_today_in_both_hemispheres(page, site):
    from jbvbs.ui import planet_view as pv
    from jbvbs.ui import sun_view as sv

    live(page, site)
    go(page, "today")
    assert page.time.isVisible() and page.guide.sy == (-1 if site[0] < 0 else 1)
    for up, _ in sv.UPS:
        page.up.pick(up)
        for view, _ in pv.VIEWS:
            page.view.pick(view)
            assert not page.guide.grab().isNull()
    page.view.pick(pv.BINOCULARS)
    page.up.pick(sv.UPWARDS)
    assert page.guide.sy == 1  # straight up is up everywhere
    go(page, "eclipses")
    page.settle(lambda: page.eclipses is not None)
    assert page.eclipse_model.rows and all(r.here for r in page.eclipse_model.rows) and page.chosen.here
    page.only.setChecked(False)
    assert 40 <= len(page.eclipse_model.rows) <= 50
    assert page.time.jd == pytest.approx(page.chosen.here.best)
    best = page.eclipse.word
    page.time.show_moment(page.chosen.here.begin + 5 * SECOND)
    assert page.eclipse.word != best and not page.eclipse.grab().isNull()
    page._choose(next(r for r in page.eclipses if not r.here))
    assert page.time.isHidden() and "not visible" in page.eclipse_title.text()


def test_switching_views_while_something_is_fetched(page):
    from jbvbs.ui.solar import CHIPS

    live(page)
    for _ in range(2):
        for key, _ in CHIPS:
            go(page, key)
    go(page, "activity")
    page.settle(lambda: not page._busy and set(online.ACTIVITY) <= set(page.saved))
    assert page.update_button.isEnabled() and page.update_button.text() == "Update"


def test_a_failed_update_keeps_the_saved_copy(page, net):
    live(page)
    page.settle(lambda: page.picture.picture is not None and not page._busy)
    net.down = True
    page.update_button.click()
    page.settle(lambda: not page._busy)
    assert "could not be fetched" in page.message.text.text() and page.picture.picture is not None


def test_credits_name_every_source():
    credits = (Path(__file__).parents[1] / "docs" / "CREDITS.md").read_text(encoding="utf-8")
    for word in ("Courtesy of NASA/SDO and the AIA, EVE, and HMI science teams", "Space Weather Prediction Center", "CelesTrak", "sgp4", "MIT"):
        assert word in credits


def test_every_part_of_the_page_opens(page):
    from jbvbs.ui.solar import CHIPS

    for key, _ in CHIPS:
        page.activate(view=key)
        page.settle()
        assert page.chips.key == key
    page.activate(view="mine")
    assert page.stack.currentWidget() is page.pages["mine"] and not page.time.isVisible()
