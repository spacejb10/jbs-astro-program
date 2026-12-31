"""The Moon against published values (tests/data/lunar_published.json), the drawing with NASA's real maps, and the Lunar page."""

import json
import socket
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from jbvbs.core.settings import Settings
from jbvbs.lunar import best, coming, dark, eclipses, hidden, moon, places, relief
from jbvbs.lunar import drawing as mg
from jbvbs.planetary import theory as th
from jbvbs.planetary import tonight

DATA = Path(__file__).parent / "data"
PUBLISHED = json.loads((DATA / "lunar_published.json").read_text(encoding="utf-8"))
NOW = 2461402.3
LONDON, SYDNEY, TROMSO, QUITO = (51.5, -0.1), (-33.9, 151.2), (69.6, 18.9), (0.0, -78.5)
MINUTE = 1 / 1440


# ---- against published values ------------------------------------------------------------------------
def test_phases_agree_with_the_naval_observatory():
    mine = moon.phases(2461041.5, 1096)
    assert len(mine) == len(PUBLISHED["phases"])
    for (name, at), (word, when) in zip(mine, PUBLISHED["phases"], strict=True):
        assert name == word and abs(at - when) < MINUTE


def test_rising_and_setting_agree_with_the_naval_observatory():
    n = 0
    for lat, lon, day, rises, sets in PUBLISHED["days"]:
        found = moon.passes(day, 1.0, (lat, lon))
        for mine, theirs in (([p.rise for p in found], rises), ([p.set for p in found], sets)):
            mine = [t for t in mine if t is not None]
            for t in theirs:
                assert min(abs(m - t) for m in mine) < 0.6 * MINUTE  # they round to the minute
                n += 1
            inside = [t for t in mine if day + MINUTE < t < day + 1 - MINUTE]
            assert len(inside) == len(theirs)
    assert n == 68


def test_what_faces_us_agrees_with_jpl():
    """From the middle of the Earth, London and Sydney: share lit, size, libration, and where the Sun stands."""
    for site, jd, lit, size, lon, lat, sun_lon, sun_lat, far in PUBLISHED["seen"]:
        s = moon.stand(jd, tuple(site) if site else None)
        turn = lambda a, b: abs((float(a[0]) - b + 180) % 360 - 180)  # noqa: E731
        assert turn(s.lon, lon) < 0.01 and turn(s.lat, lat) < 0.01 and turn(s.sun_lon, sun_lon) < 0.01 and turn(s.sun_lat, sun_lat) < 0.01
        assert abs(float(s.lit[0]) * 100 - lit) < 0.01 and abs(float(s.size[0]) * 60 - size) < 0.5 and abs(float(s.distance[0]) / th.AU_KM - far) * th.AU_KM < 60


def test_lunar_eclipses_agree_with_nasa():
    pub = PUBLISHED["eclipses"]
    mine = eclipses.eclipses(2461041.5, 15 * 365.25)
    assert len(mine) == len(pub)
    for e, (tt, kind, depth, *lengths) in zip(mine, pub, strict=True):
        assert abs(e.greatest + th.TT_MINUS_UTC - tt) * 86400 < 20
        assert e.kind == {"T": eclipses.TOTAL, "P": eclipses.PARTIAL, "N": eclipses.PENUMBRAL}[kind] and abs(e.depth - depth) < 0.003
        for span, minutes in zip(((e.begin, e.end), e.partial, e.total), lengths, strict=True):
            assert (span is None) == (minutes is None) and (span is None or abs((span[1] - span[0]) * 1440 - minutes) < 2)


def test_hidden_stars_and_planets_agree_with_rasc_and_iota():
    off = []
    for site, events in PUBLISHED["hidden"][:2]:
        for when, end, edge in events:
            k = 0 if end == "D" else 1
            found = hidden.hidden(when - 0.3, 0.6, tuple(site), lambda: True)
            h = min(found, key=lambda h: abs((h.begin, h.end)[k] - when))
            off.append(abs((h.begin, h.end)[k] - when) * 86400)
            assert off[-1] < 45, (site, when)
            assert h.close or h.in_dark[k] == (edge == "D")
    assert len(off) > 20 and np.median(off) < 8


def test_lunar_x_lies_near_the_published_times():
    """Published lists differ from one another by hours, so more cannot be asked."""
    mine = coming.letters(2461041.5, 365, None)
    for when in PUBLISHED["x"]:
        e = min(mine, key=lambda e: abs(e.jd - when))
        assert abs(e.jd - when) < 2 / 24 and e.begin < e.jd < e.end and e.note


# ---- how it stands in the sky, dark hours ------------------------------------------------------------
def test_lean_is_the_direction_of_the_north_pole():
    """By heights alone: a point a little north of the Moon's middle is higher by the cosine of the lean."""
    for site in (LONDON, SYDNEY, QUITO):
        for jd in NOW + np.arange(0, 30, 2.3):
            t = np.array([jd])
            v, pole = moon.from_place(t, site), moon.axes(t + th.TT_MINUS_UTC)[:, 2]
            a = float(moon.height(t, site)[0])
            if 0 < a < 80:
                u = v / np.linalg.norm(v)
                flat = pole - (pole * u).sum() * u
                step = 1e-4 * flat / np.linalg.norm(flat) * np.linalg.norm(v)
                b = float(tonight.height_of((moon.apparent("moon", t) + step) / th.AU_KM, t, site)[0])
                assert abs(np.radians(b - a) / 1e-4 - np.cos(np.radians(moon.lean(jd, site)))) < 0.01


def test_dark_hours_anywhere():
    for site in (LONDON, SYDNEY, QUITO, TROMSO, (90.0, 0.0), (-90.0, 0.0), (0.0, 180.0)):
        for n in dark.nights(NOW, 31, site):
            assert 0 <= n.hours <= n.dark + 0.01 <= 24.02 and 0 <= n.lit <= 1
            for a, b in n.free:
                t = np.linspace(a, b, 7)[1:-1]
                assert (tonight.height("sun", t, site) < -17.9).all() and (moon.height(t, site) < 0).all()
    june = 2461206.5
    assert all(n.dark == 0 and n.hours == 0 for n in dark.nights(june, 20, TROMSO))  # the midnight Sun


def test_everything_works_offline_and_anywhere(monkeypatch):
    def no(*_a, **_k):
        raise AssertionError("asked the internet")

    monkeypatch.setattr(socket.socket, "connect", no)
    for site in (TROMSO, (90.0, 0.0), (-90.0, 0.0), (0.0, 180.0), (-17.0, -179.9)):
        events = coming.coming(NOW, 20, site)
        assert events and [e.jd for e in events] == sorted(e.jd for e in events)
        for e in events:
            assert e.best is None or (e.best[1] > -1 and tonight.height("sun", np.array([e.best[0]]), site)[0] < 0)
        assert moon.passes(NOW, 2, site) is not None


# ---- places ------------------------------------------------------------------------------------------
def test_names_sizes_and_landing_sites():
    c = places.named("Copernicus")
    assert (c.kind, round(c.size)) == (places.CRATER, 96) and 3500 < c.tall < 4300
    assert places.search("schroteri")[0].name == "Vallis Schröteri" and places.search("tycho")[0].name == "Tycho" and not places.search("zzz")
    assert places.at(c.lat, c.lon, 5, 5) == c
    apollo = [p for p in places.places() if p.kind == places.APOLLO]
    assert [p.name for p in apollo] == [f"Apollo {n}" for n in (11, 12, 14, 15, 16, 17)]
    assert not places.named("Tsiolkovskiy").reachable and all(p.reachable for p in apollo)


def test_best_things_lie_in_low_light():
    for day in range(3, 28):
        for p in best.picks(2461041.5 + 18 + day):
            s = moon.stand(2461041.5 + 18 + day)
            assert 1 <= p.sun <= 20 and abs(float(s.sun_on(p.place.lat, p.place.lon)[0]) - p.sun) < 0.01
            assert p.why and p.needs in (best.BINOCULARS, best.SMALL, best.LARGE)
    quarter = next(at for q, at in moon.phases(NOW, 30) if q == moon.FIRST)
    found = best.picks(quarter)
    assert 5 <= len(found) <= 10 and [p.score for p in found] == sorted((p.score for p in found), reverse=True) and all(p.rising for p in found)


# ---- the drawing -------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ground():
    yield relief.get()
    relief.forget()


def light_at(jd, site=None):
    from jbvbs.ui.lunar import light_of

    return light_of(jd, site)


def test_the_lit_share_of_the_drawing_is_the_real_one(ground):
    for jd in NOW + np.arange(2, 28, 3.7):
        a = mg.render(ground, light_at(jd), mg.View(radius=150), 310, 310, True)
        on = a[..., 3] > 250
        share = (a[..., 1][on] > 28).mean()
        assert abs(share - float(moon.stand(jd).lit[0])) < 0.06


def test_heights_give_shadows_on_the_right_side(ground):
    """In the evening light of the waning Moon the western inner wall of Copernicus is dark; in the morning light the eastern one."""
    c = places.named("Copernicus")
    for rising in (True, False):
        t = np.arange(NOW, NOW + 30, 0.02)
        s = moon.stand(t)
        sun = s.sun_on(c.lat, c.lon)
        up = np.gradient(sun) > 0
        jd = float(t[np.flatnonzero((np.abs(sun - 9) < 0.3) & (up == rising))[0]])
        light = light_at(jd)
        x, y, _ = mg.on_disc(c.lat, c.lon, light)
        a = mg.render(ground, light, mg.View(x, y, 1400), 100, 100)[..., 1].astype(float)
        west, east = a[40:60, 18:38].mean(), a[40:60, 62:82].mean()
        assert (west > 1.5 * east) if rising else (east > 1.5 * west)


def test_the_quick_and_the_finer_heights_show_the_same_ground(ground):
    whole, quick = ground, relief.load(relief.FIRST)
    assert quick.finest == relief.FIRST and [a.shape for a in quick.height[2:]] == [a.shape for a in whole.height[2:]]
    # its points stand at every fourth of the full map, not at the mean of each four: a third of a point aside
    assert np.abs(quick.height[2].astype(float) - whole.height[0][::4, ::4]).mean() < 60
    area = relief.area_of(5, 14, -28, -12)
    p = relief.patch(area)
    assert relief.ready_patch(area) is p
    mine = p.height.astype(float).reshape(p.height.shape[0] // 2, 2, -1, 2).mean((1, 3))
    theirs = whole.height[0][p.top // 2 :, p.left // 2 :][: mine.shape[0], : mine.shape[1]]
    assert np.abs(mine - theirs).mean() < 10  # metres, over Copernicus
    assert relief.area_of(-90, 90, -100, 100) is None  # too much at once


def test_the_finer_heights_change_only_the_detail(ground):
    c = places.named("Copernicus")
    light = light_at(2461423.3, LONDON)
    x, y, _ = mg.on_disc(c.lat, c.lon, light)
    v = mg.View(x, y, 2000)
    a = mg.render(ground, light, v, 400, 300)
    p = relief.patch(relief.area_of(*mg.in_view(light, v, 400, 300)))
    b = mg.render(ground, light, v, 400, 300, patch=p)
    a, b = a[..., 1].astype(float), b[..., 1].astype(float)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.85 and abs(a.mean() - b.mean()) < 4
    assert np.abs(np.diff(b)).mean() > np.abs(np.diff(a)).mean()


def test_screen_and_moon_go_back_and_forth():
    light = light_at(NOW, SYDNEY)
    for sx, sy in ((1, 1), (-1, -1), (-1, 1)):
        v = mg.View(0.2, -0.3, 900, 37, sx, sy)
        for p in ("Tycho", "Plato", "Copernicus"):
            q = places.named(p)
            x, y, _ = mg.on_disc(q.lat, q.lon, light)
            back = mg.on_moon(*v.to_disc(*v.to_screen(x, y, 800, 500), 800, 500), light)
            assert abs(back[0] - q.lat) < 1e-6 and abs(back[1] - q.lon) < 1e-6


# ---- the page ----------------------------------------------------------------------------------------
@pytest.fixture
def page(app_home, monkeypatch):
    import time

    from PySide6.QtWidgets import QApplication

    from jbvbs.core.store import Store
    from jbvbs.ui import background, dark_calendar, lunar, planetary, registry, sky_lists, theme
    from jbvbs.ui.context import AppContext

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    for m in (planetary, lunar, dark_calendar, sky_lists):
        monkeypatch.setattr(m, "now_jd", lambda: NOW, raising=False)
    store = Store()
    p = lunar.LunarPage(AppContext(store, Settings()), registry.entry("lunar"))
    p.resize(1200, 760)
    p.show()

    def settle(until=lambda: True, seconds=60):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            if until():
                return
            time.sleep(0.01)
        raise AssertionError("took too long")

    p.settle = settle
    p.refresh()
    settle(lambda: p._known)
    yield p
    p.close()
    background.pool().waitForDone(20000)
    app.processEvents()
    store.close()


def go(page, key):
    page.chips._chips[key].click()


def at(page, site):
    page.ctx.settings.site_lat_deg, page.ctx.settings.site_lon_deg = site
    page.ctx.settings_changed.emit()
    page.settle(lambda: page.site == site)


def shown(facts):
    return [facts._grid.itemAt(i).widget().text() for i in range(facts._grid.count())]


def test_the_tile_opens_the_page():
    from jbvbs.ui import registry
    from jbvbs.ui.sections import SECTIONS

    (tile,) = (s for s in SECTIONS if s.title == "Lunar")
    assert tile.ready and tile.about == "Best craters tonight, eclipses and dark hours"
    assert registry.load(registry.entry("lunar")).__name__ == "LunarPage"


def test_it_asks_for_a_place(page):
    for key in ("tonight", "moon", "coming", "dark"):
        go(page, key)
        assert page.stack.currentWidget() is page.place_page
    go(page, "mine")  # a photo needs no place
    assert page.stack.currentWidget() is page.pages["mine"]


@pytest.mark.parametrize("site", [LONDON, SYDNEY, TROMSO])
def test_every_part_opens(page, site):
    at(page, site)
    go(page, "tonight")
    text = shown(page.facts)
    assert "Phase" in text and "UTC" in text[text.index("Rises") + 1]
    go(page, "coming")
    page.settle(lambda: page.events is not None)
    assert all(e.best for e in page.model.rows)
    seen = len(page.model.rows)
    page.only.setChecked(False)
    assert len(page.model.rows) > seen
    assert any("UTC" in t for t in shown(page.event_facts))
    page.kind.pick("letters")
    assert {e.kind for e in page.model.rows} == {"letters"} and any("Observers differ" in t for t in shown(page.event_facts))
    page._show_event()
    assert page.chips.key == "moon" and abs(page.time.jd - page.chosen.jd) < MINUTE
    go(page, "dark")
    page.settle(lambda: bool(page.calendar.sheet.nights))
    assert page.calendar.name.text() == "December 2026" and len(page.calendar.sheet.nights) == 31
    page.calendar.show_month(date(2028, 2, 1))
    page.settle(lambda: len(page.calendar.sheet.nights) == 29)


def test_names_never_overlap(page, ground):
    at(page, LONDON)
    go(page, "moon")
    v = page.big
    page.settle(lambda: v._relief is not None)
    for size in ((1200, 600), (420, 260)):
        v.setFixedSize(*size)
        for day in (0, 9, 19):
            page.time.show_moment(NOW + day)
            for zoom in (1.0, 3.0, 9.0):
                v.whole()
                v.scale_by(zoom)
                for up in ("north", "horizon"):
                    page.up.pick(up)
                    assert not v.grab().isNull()
                    boxes = [r for _, r in v.shown]
                    assert all(not a.intersects(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
                    assert all(v.rect().contains(r.toRect()) for r in boxes)


def test_find_click_and_flip(page, ground):
    from jbvbs.ui.planet_view import BINOCULARS, MIRRORED, UPSIDE_DOWN

    at(page, LONDON)
    go(page, "moon")
    v = page.big
    page.settle(lambda: v._relief is not None)
    page._found("tycho")
    assert v.chosen.name == "Tycho" and v.zoom > 1.5 and page.card.isVisible() and "deep" in page.card.kind.text()
    page.settle(lambda: "Next well lit" in page.card.when.text())
    assert v.place_at(v.middle()).name == "Tycho"
    page._found("Tsiolkovskiy")
    assert "far side" in page.card.when.text()
    page._found("qqqq")
    assert "Nothing found" in page.card.name.text()
    for view, signs in ((BINOCULARS, (1, 1)), (UPSIDE_DOWN, (-1, -1)), (MIRRORED, (-1, 1))):
        page.view.pick(view)
        assert (v.sx, v.sy) == signs
    page.view.pick(BINOCULARS)
    at(page, SYDNEY)
    assert (v.sx, v.sy) == (-1, -1)  # from the south it stands on its head
    page.up.pick("horizon")
    assert (v.sx, v.sy) == (1, 1) and v.up == pytest.approx(moon.lean(page.time.jd, SYDNEY))


def test_playing_draws_and_then_rests(page, ground):
    at(page, LONDON)
    go(page, "moon")
    v = page.big
    page.settle(lambda: v._fine)
    before = page.time.jd
    page.time.toggle()
    page.settle(lambda: page.time.jd > before + 0.3)
    page.time.toggle()
    page.settle(lambda: v._fine and v._of == v._key())


def test_dark_hours_from_deep_sky(page):
    from jbvbs.ui.dark_calendar import DarkDialog

    page.ctx.settings.site_lat_deg, page.ctx.settings.site_lon_deg = SYDNEY
    d = DarkDialog(page, page.ctx)
    page.settle(lambda: bool(d.calendar.sheet.nights))
    assert d.calendar.words.text().startswith("Night of")
    d.reject()


def test_credits_name_every_source():
    text = (Path(__file__).parents[1] / "docs/CREDITS.md").read_text(encoding="utf-8")
    for word in ("svs.gsfc.nasa.gov/4720", "planetarynames.wr.usgs.gov", "Bright Star Catalogue", "Wagner", "LOLA", "US Naval Observatory", "Horizons", "Espenak", "RASC"):
        assert word in text
    size = sum(f.stat().st_size for f in relief.FOLDER.iterdir())
    assert size < 40e6
    assert "src/jbvbs/lunar/data" in (Path(__file__).parents[1] / "packaging/jbvbs.spec").read_text(encoding="utf-8")
