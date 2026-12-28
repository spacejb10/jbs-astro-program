"""The planets against published times and positions (tests/data/planets_published.json), and the Planetary page."""

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from jbvbs.core.errors import InsufficientData
from jbvbs.planetary import jupiter, redspot, tonight, upcoming, views
from jbvbs.planetary import theory as th

PUBLISHED = json.loads((Path(__file__).parent / "data/planets_published.json").read_text(encoding="utf-8"))
SITES = {k: tuple(v) for k, v in PUBLISHED["sites"].items()}
WINTER = 2461402.25  # 27 December 2026, 18:00 UTC


def towards(ra, dec):
    a, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], axis=-1)


# ---- against JPL ---------------------------------------------------------------------------------
@pytest.mark.parametrize("name", th.PLANETS)
def test_planets_stand_where_jpl_puts_them(name):
    jd, ra, dec, lit, size, latitude, away = np.array(PUBLISHED["looks"][name]).T
    look = views.appearance(name, jd)
    assert (views.separation(views.look(name, jd).from_earth, towards(ra, dec)) * 3600 < 2.5).all()
    assert np.abs(look.size - size).max() < 0.01 and np.abs(look.lit * 100 - lit).max() < 0.05
    assert np.abs(look.elongation - away).max() < 0.01
    flat = views.BODIES[name][1]
    assert np.abs(np.degrees(np.arctan(np.tan(np.radians(look.tilt)) / flat**2)) - latitude).max() < 0.4


def test_the_right_side_of_mars_faces_us():
    jd, lon = np.array(PUBLISHED["mars_side"]).T
    east = views.appearance("mars", jd).lon_east
    assert min(np.abs((sign * east - lon + 180) % 360 - 180).max() for sign in (1, -1)) < 0.05


@pytest.mark.parametrize("name", th.SATURN_MOONS)
def test_saturns_moons(name):
    jd, east, north = np.array(PUBLISHED["saturn_moons"][name]).T
    seen, _, _ = views.moon_and_shadow("saturn", th.SATURN_MOONS[name], jd)
    look = views.appearance("saturn", jd)
    a, half = np.radians(look.axis), look.size / 2
    assert np.abs((-seen.west * np.cos(a) + seen.north * np.sin(a)) * half - east).max() < 1.5
    assert np.abs((seen.west * np.sin(a) + seen.north * np.cos(a)) * half - north).max() < 1.5


def test_moon_transits_agree_with_jpl():
    """JPL marks a transit from the first to the last touch, so the middles are compared."""
    found = [e for e in jupiter.moon_events(2461415.5, 2461432.5) if e.kind == jupiter.TRANSIT]
    assert len(PUBLISHED["jupiter_transits_jpl"]) >= 15
    for moon, first, last in PUBLISHED["jupiter_transits_jpl"]:
        off = min(abs(e.middle - (first + last) / 2) for e in found if e.moon == moon)
        assert off * 1440 < 0.7


def test_rising_setting_and_height_in_both_hemispheres():
    for site, name, kind, jd, height in PUBLISHED["rise_set"]:
        t = jd + np.arange(-20, 21) / 1440
        alt = tonight.height(name, t, SITES[site])
        if kind == "t":
            assert abs(alt[20] + tonight.lift(alt[20:21])[0] - height) < 0.01
        elif kind in "rs":
            level = tonight.SUNSET if name == "sun" else tonight.HORIZON
            ((at, up),) = tonight.crossings(t, alt, level)
            assert up == (kind == "r") and abs(at - jd) * 1440 < 1.5


def test_close_pairings():
    for a, b, site, jd, degrees in PUBLISHED["pairs"]:
        found = upcoming.moon_pairs(jd - 1, 2, tuple(site)) if a == "moon" else upcoming.pairs(jd - 1, 2)
        (c,) = (c for c in found if c.names == (a, b))
        slow = {a, b} <= {"jupiter", "saturn", "uranus", "neptune"}  # they pass each other over weeks: the closest moment is hard to tell
        assert abs(c.jd - jd) * 1440 < (10 if slow else 3) and abs(c.degrees - degrees) < 0.01, (a, b)


# ---- against other published tables ----------------------------------------------------------------
def test_every_published_jupiter_event_is_found_and_no_other():
    table = PUBLISHED["jupiter_events"]
    first, last = table[0][3], table[-1][3]
    mine = []
    for e in jupiter.moon_events(first, last):
        mine += [(e.moon, e.kind, "start", e.begin)] * (not e.hidden_begin) + [(e.moon, e.kind, "end", e.end)] * (not e.hidden_end)
    off = [min((abs(m[3] - at) for m in mine if m[:3] == (moon, kind, edge)), default=9) * 1440 for moon, kind, edge, at in table]
    assert len(off) > 180 and max(off) < 3 and np.median(off) < 1
    inside = [m for m in mine if first + 0.01 < m[3] < last - 0.01]
    assert all(any((moon, kind, edge) == m[:3] and abs(at - m[3]) < 0.01 for moon, kind, edge, at in table) for m in inside)


def test_red_spot_times_for_the_same_position():
    """Their table starts from the longitude of 1 January 2026: 79 degrees on 1 December 2025, 16 degrees a year."""
    spot = redspot.Spot(79 + 16 * 31 / 365.25, "2026-01-01", 0, "")
    table = PUBLISHED["red_spot"]
    mine = np.array([e.middle for e in jupiter.spot_events(table[0] - 0.1, table[-1] + 0.1, spot)])
    assert len(mine) == len(table) > 20 and np.abs(mine - table).max() * 1440 < 2


def test_oppositions_and_conjunctions():
    names = {"Opposition": "opposition", "Conjunction": "conjunction", "Inferior Conjunction": "inferior", "Superior Conjunction": "superior"}
    found = upcoming.with_sun(2461041.0, 732)
    assert len(found) == len(PUBLISHED["sun_events"]) == 48
    for planet, kind, jd, given_to in PUBLISHED["sun_events"]:
        off = min(abs(c.jd - jd) for c in found if c.names[0] == planet and c.kind == names.get(kind, "elongation")) * 1440
        assert off < (2 if given_to == "minute" else 40), (planet, kind, off)
        if "Elongation" in kind:
            assert min(found, key=lambda c: abs(c.jd - jd) + (c.names[0] != planet)).evening == kind.endswith("East")


# ---- tonight ---------------------------------------------------------------------------------------
def test_the_night_is_the_one_going_on_or_the_next():
    london = SITES["greenwich"]
    evening, small_hours, noon = (tonight.night_of(WINTER + x, london) for x in (0, 0.4, 0.7))
    assert evening.sunset == small_hours.sunset
    assert noon.sunset > evening.sunrise
    assert evening.sunset < evening.sunrise < evening.sunset + 0.8


@pytest.mark.parametrize("jd, dark", [(2461402.25, True), (2461577.0, False)])
def test_far_north_without_day_or_without_night(jd, dark):
    night, planets = tonight.tonight(jd, SITES["tromso"])
    assert night.sunset is night.sunrise is None and night.dark_all_day == dark and night.light_all_night != dark
    if dark:
        assert any(p.verdict == tonight.YES for p in planets)
    else:
        assert all(p.verdict == tonight.NO and "does not set" in p.reason and not p.up for p in planets)


def test_the_same_planet_from_both_hemispheres():
    north, south = ({p.name: p for p in tonight.tonight(WINTER, SITES[s])[1]} for s in ("greenwich", "sydney"))
    assert abs(north["jupiter"].best_altitude - south["jupiter"].best_altitude) > 3
    for p in (*north.values(), *south.values()):
        assert p.reason and p.verdict in (tonight.YES, tonight.MAYBE, tonight.NO)
        assert (p.verdict == tonight.NO) or p.visible
        assert all(a < b for a, b in p.up)


def test_best_night_is_at_least_as_good_as_tonight():
    site = SITES["quito"]
    best, now = tonight.best_nights(WINTER, site, 7), tonight.tonight(WINTER, site)[1]
    assert [p.name for p in best] == list(th.PLANETS)
    assert all(b.best_altitude >= n.best_altitude - 3 for b, n in zip(best, now, strict=True) if b.verdict == n.verdict)


# ---- the Red Spot ----------------------------------------------------------------------------------
def test_red_spot_drifts_and_gets_old(app_home):
    s = redspot.Spot(91, "2026-06-01", 21, "test")
    start = 2461192.5
    assert s.age(start) == 0 and s.at(start + 365.25) == pytest.approx(112)
    assert not s.old(start + 179) and s.old(start + 181) and s.minutes_off(start + 700) > s.minutes_off(start)
    assert redspot.load() == redspot.DEFAULT
    app_home.mkdir(parents=True, exist_ok=True)
    newer = redspot.checked("104,5", "2026-12-20", date(2026, 12, 27))
    redspot.save(newer)
    assert redspot.load() == newer and newer.longitude == 104.5
    redspot.save(redspot.Spot(79, "2025-12-01", 16, "older"))
    assert redspot.load() == redspot.DEFAULT
    redspot.file().write_text("{broken", encoding="utf-8")
    assert redspot.load() == redspot.DEFAULT


@pytest.mark.parametrize("lon, on", [("x", "2026-12-20"), ("361", "2026-12-20"), ("nan", "2026-12-20"), ("90", "20 December"), ("90", "2027-01-01"), ("90", "2010-01-01")])
def test_wrong_positions_are_refused(lon, on):
    with pytest.raises(InsufficientData):
        redspot.checked(lon, on, date(2026, 12, 27))


def test_reading_the_published_list():
    text = "# notes\nYYYY MM DD Lon  Source/comments\n3025 12  1 16439 (extrapolation)\n2025 12  1 439   (2010-present)\n2024 10  1 421\n"
    s = redspot.read_list(text, date(2026, 12, 27))
    assert (s.longitude, s.on) == (79, "2025-12-01")
    with pytest.raises(InsufficientData):
        redspot.read_list("<html>moved</html>", date(2026, 12, 27))


# ---- the page --------------------------------------------------------------------------------------
@pytest.fixture
def page(app_home, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from jbvbs.core.settings import Settings
    from jbvbs.core.store import Store
    from jbvbs.ui import background, planetary, registry, theme
    from jbvbs.ui.context import AppContext

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    monkeypatch.setattr(planetary, "now_jd", lambda: WINTER)
    store = Store()
    ctx = AppContext(store, Settings())
    p = planetary.PlanetaryPage(ctx, registry.entry("planetary"))
    p.resize(1200, 760)
    p.show()

    def settle(until=lambda: True, seconds=30):
        import time

        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            if until():
                return
            time.sleep(0.01)
        raise AssertionError("took too long")

    p.settle = settle
    p.refresh()
    settle(lambda: p.result is not None)
    yield p
    p.close()
    background.pool().waitForDone(20000)
    app.processEvents()
    store.close()


def place(page, lat, lon):
    page.result = None
    page.place.lat.setText(lat)
    page.place.lon.setText(lon)
    page.place.save()


def test_shadows_go_ahead_of_their_moons_before_opposition_and_follow_after():
    (opposition,) = (c.jd for c in upcoming.with_sun(2461400, 90) if c.kind == upcoming.OPPOSITION and c.names == ("jupiter",))
    found = jupiter.moon_events(opposition - 25, opposition + 25)
    pairs = 0
    for e in found:
        if e.kind == jupiter.SHADOW and e.moon < 3 and abs(e.middle - opposition) > 2:
            own = min((x for x in found if x.kind == jupiter.TRANSIT and x.moon == e.moon), key=lambda x: abs(x.middle - e.middle))
            assert (e.middle < own.middle) == (e.middle < opposition), (e, own)
            m = jupiter.now(e.middle).moons[e.moon]  # in the drawing: moons in front go from east to west
            assert (m.shadow[0] > m.west) == (e.middle < opposition)
            pairs += 1
    assert pairs > 40


def test_a_shadow_falls_where_the_line_from_the_sun_through_the_moon_meets_the_globe():
    from jbvbs.ui import globe

    e = next(e for e in jupiter.moon_events(2461400, 2461410) if e.kind == jupiter.SHADOW)
    n = jupiter.now(e.begin + (e.end - e.begin) * 0.93)  # near the edge, where it is stretched
    m = n.moons[e.moon]
    shape = globe._Shape("jupiter", 300, n.tilt, n.sun, (1, 1))
    ((at, left),) = shape.darkened([globe.Shadow(m.axis, m.dark, m.soft)])
    y, x = np.divmod(shape.at[at[left < 0.5]], shape.size)
    x, y = (x + 0.5 - shape.size / 2) / 300, -(y + 0.5 - shape.size / 2) / 300
    assert abs(x.mean() - m.shadow[0]) < 0.004 and abs(y.mean() - m.shadow[1]) < 0.004
    assert 0.95 < (np.ptp(y) + 1 / 300) / (2 * m.radius) < 1.05  # its true size up and down
    # across, the slant of the ground stretches it for the Sun and squeezes it for us
    seen = math.asin(m.shadow[0])
    stretch = math.cos(seen) / math.cos(seen - math.asin(n.sun[0]))
    assert abs((np.ptp(x) + 1 / 300) / (2 * m.radius) - stretch) < 0.06 and stretch > 1.1


def test_the_moon_stands_as_jpl_says():
    from jbvbs.ui import globe

    for jd, lit, size, lon, lat, sun_lon, sun_lat in PUBLISHED["moon_jpl"]:
        a = views.aspect("moon", jd)
        assert abs(a.lit * 100 - lit) < 0.02 and abs(a.size - size) < 0.3
        assert abs((a.lon_east - lon + 180) % 360 - 180) < 0.03 and abs(a.tilt - lat) < 0.03
        # the Sun must stand over the published place
        assert math.dist(globe.place(sun_lat, sun_lon - lon, lat, 1.0), a.sun) < 0.002


def test_the_sunlight_of_every_planet_fits_its_phase_and_the_tilt_to_the_sun():
    for name in th.PLANETS:
        a, look = views.aspect(name, WINTER), views.appearance(name, np.array([WINTER]))
        assert abs((1 + a.sun[2]) / 2 - look.lit[0]) < 1e-6 and abs(np.linalg.norm(a.sun) - 1) < 1e-9
        t = math.radians(a.tilt)
        assert abs(math.degrees(math.asin(a.sun[1] * math.cos(t) + a.sun[2] * math.sin(t))) - look.sun_tilt[0]) < 0.02


def test_places_come_out_where_they_belong_on_the_globe():
    """The dark plain of Syrtis Major, the bright rays of Tycho and Hokusai: right place in the map, and right place in the drawing."""
    from jbvbs.planetary import maps
    from jbvbs.ui import globe

    for body, lat, lon, brighter, near in (("mars", 8.4, 69.5, False, 5), ("moon", -43.3, 348.8, True, 2), ("mercury", 57.8, 16.8, True, 2)):
        flat = maps.BODIES[body].flat
        a = globe.render(globe.Scene(body, lon - 20, 10, (0.0, 0.0, 1.0)), 300)[..., :3].mean(-1)
        n = a.shape[0]
        ys, xs = np.mgrid[:n, :n]
        x, y, _ = globe.place(lat, 20, 10, flat)
        off = np.hypot((xs + 0.5 - n / 2) / 300 - x, (ys + 0.5 - n / 2) / 300 + y)
        here, around = a[off < near * 0.012].mean(), a[(off > 0.3) & (off < 0.45) & (a > 0)].mean()
        assert (here > around * 1.08) if brighter else (here < around * 0.92), (body, here, around)


def test_saturn_and_its_rings_shade_each_other():
    from jbvbs.ui import globe

    # the Sun on the same side as we are, but higher: a shadow of the rings on the globe and none on the near half of the rings
    tilt, sun = 8.0, np.array([0.1, 0.15, 0.98])
    sun = tuple(float(v) for v in sun / np.linalg.norm(sun))
    a = globe.render(globe.Scene("saturn", 0, tilt, sun), 150).astype(float)
    h, w = a.shape[:2]
    down = a[:, w // 2, :3].mean(-1)
    south = down[h // 2 + 5 : h // 2 + 120]
    assert south.min() < 0.45 * np.median(south)
    a = globe.render(globe.Scene("saturn", 0, tilt, (0.1, 0.0, 0.995)), 150).astype(float)
    h, w = a.shape[:2]
    # behind the globe, on the side away from the Sun, the rings are dark; on the other side they are not
    far = lambda x: a[h // 2 - round(150 * math.sqrt(1.75**2 - x * x) * math.sin(math.radians(tilt))), w // 2 + round(150 * x), :3].mean()  # noqa: E731
    assert far(-1.06) < 0.3 * far(1.06)
    assert 0 < a[h // 2, w // 2 + round(150 * 1.35), 3] < 200  # the C ring lets the sky through
    edge = globe.render(globe.Scene("saturn", 0, 0.0, (0.0, 0.0, 1.0)), 100)  # exactly edge-on is no trouble
    assert np.isfinite(edge.astype(float)).all()


def test_every_map_has_a_licence_and_a_place_in_the_credits():
    from jbvbs.planetary import maps

    credits = (Path(__file__).parents[1] / "docs" / "CREDITS.md").read_text(encoding="utf-8")
    files = {f.stem for f in maps.FOLDER.iterdir()}
    assert files == {k for k, b in maps.BODIES.items() if b.picture} | {"saturn_rings"}
    assert sum(f.stat().st_size for f in maps.FOLDER.iterdir()) < 40e6
    for name, b in maps.BODIES.items():
        if b.picture:
            assert b.credit and b.licence and b.changes and all(x in credits for x in b.address.split(" and ")), name
        else:
            assert b.colour and np.ptp(maps.load(name).reshape(-1, 3), axis=0).max() == 0  # no invented detail
        if name != "moon":
            assert b.flat == views.BODIES[name][1]


def test_the_only_red_spot_is_in_its_place_on_the_map():
    from jbvbs.planetary import maps

    a = maps.load("jupiter").astype(float)
    red = np.median(a[..., 0] - a[..., 2])
    h, w = a.shape[:2]
    strong = (a[..., 0] - a[..., 2])[int(h * 0.55) : int(h * 0.68)] > red + 45
    columns = strong.sum(0) > 0.02 * h
    east = np.flatnonzero(columns) * 360 / w
    assert len(east) and np.all(np.abs(east - maps.SPOT_EAST) < 9), (east.min(), east.max())


def test_the_tile_opens_the_page():
    from jbvbs.ui import registry
    from jbvbs.ui.sections import SECTIONS

    (tile,) = (s for s in SECTIONS if s.title == "Planetary")
    assert tile.ready and tile.about == "Moon transits, the Red Spot and what's up tonight"
    assert registry.load(registry.entry("planetary")).__name__ == "PlanetaryPage"


def test_asks_for_a_place_and_works_without_one(page):
    assert page.planet_stack.currentIndex() == 1 and not page.visible.isEnabled()
    assert page.event_model.rows and page.event_table.isColumnHidden(3)
    page.place.lat.setText("95")
    page.place.lon.setText("0")
    page.place.save()
    assert "between -90 and 90" in page.place.problem.text() and page.ctx.settings.site_lat_deg is None
    place(page, "", "")
    assert "both" in page.place.problem.text()
    place(page, "51,5", "-0.1")
    page.settle(lambda: page.result is not None)
    assert page.ctx.settings.site_lat_deg == 51.5 and page.planet_stack.currentIndex() == 0 and len(page.planet_model.rows) == 7


def test_only_what_can_be_seen_and_longer_spans(page):
    place(page, "-33.9", "151.2")
    page.settle(lambda: page.result is not None)
    every = len(page.event_model.rows)
    page.visible.setChecked(True)
    assert 0 < len(page.event_model.rows) < every
    assert all(r.altitude >= 10 and r.sun <= -6 for r in page.event_model.rows)
    assert all(p.visible for p in page.planet_model.rows)
    page.span.pick(7)
    page.settle(lambda: page.result.days == 7)
    assert len(page.event_model.rows) > every and not page.planet_table.isColumnHidden(3)
    assert (page.jupiter.sx, page.jupiter.sy) == (-1, -1)  # south up


def test_slider_moves_the_drawings_and_every_view_can_be_drawn(page):
    place(page, "51.5", "-0.1")
    page.settle(lambda: page.result is not None)
    from jbvbs.planetary import maps
    from jbvbs.ui import planet_view as pv

    for key, _ in __import__("jbvbs.ui.planetary", fromlist=["CHIPS"]).CHIPS:
        page.chips._chips[key].click()
        assert not page.grab().isNull()
        if key in maps.BODIES and key != "jupiter":
            assert page.globe.scene.body == key and page.time.isVisible() and page.first.isVisible()
    page.chips._chips["jupiter"].click()
    before = page.jupiter.dots
    page.time.slider.setValue(page.time.slider.value() + 180 * 60)
    assert page.jupiter.dots != before and not page.time.live
    shadow = next(r for r in page.event_model.rows if r.e.kind == "shadow")
    page._show_event(shadow)
    assert f"{th.JUPITER_MOONS[shadow.e.moon]}'s shadow" in [n for n, *_ in page.jupiter.marks]
    spot = next(r for r in page.event_model.rows if r.e.kind == "red spot")
    page._show_event(spot)
    assert abs((page.jupiter.scene.middle - maps.SPOT_EAST + 180) % 360 - 180) < 1
    for view, _ in pv.VIEWS:
        page.view.pick(view)
        assert not page.jupiter.grab().isNull()
    page.time.go_live()
    assert page.time.jd == WINTER


def test_every_time_in_the_list_is_the_moment_the_drawing_changes(page):
    """The same calculation makes both, so a second before and a second after an event the drawing differs."""
    page.chips._chips["jupiter"].click()
    page.span.pick(7)
    page.settle(lambda: page.result is not None and page.result.days == 7)
    second, checked = 1 / 86400, 0
    for r in page.event_model.rows:
        e = r.e
        for t, starts in ((e.begin, True), (e.end, False)):
            if e.moon < 0 or not page.time.start + second < t < page.time.end - second:
                continue
            seen = []
            for jd in (t - second, t + second):
                page.time.show_moment(jd)
                n = jupiter.now(jd, page.result.source).moons[e.moon]
                assert (e.kind in n.doing) == ((jd > t) == starts), (e, jd)
                d = page.jupiter.dots[e.moon]
                seen.append({jupiter.TRANSIT: math.hypot(d.x, d.y / 0.935) < 1.0002 and d.in_front, jupiter.OCCULTATION: d.why == "behind Jupiter",
                             jupiter.ECLIPSE: d.light < 0.5, jupiter.SHADOW: any(m[0].startswith(d.name) for m in page.jupiter.marks)}[e.kind])  # fmt: skip
            assert seen == ([False, True] if starts else [True, False]) or e.kind == jupiter.TRANSIT, (e, seen)
            checked += 1
    assert checked > 30


def test_play_now_and_next_event(page):
    page.chips._chips["jupiter"].click()
    start = page.time.jd
    page.time.play.click()
    page.settle(lambda: page.time.jd > start + 2 / 1440)
    assert page.time.playing and page.time.play.text() == "Pause"
    page.time.next.click()
    first = page.time.jd
    assert not page.time.playing
    times = [t for r in page.event_model.rows for t in ((r.e.middle,) if r.e.moon < 0 else (r.e.begin, r.e.end))]
    assert min(abs(first - t) for t in times) < 1e-7
    page.time.next.click()
    assert page.time.jd > first
    page.time.now.click()
    assert page.time.live and page.time.jd == WINTER


def test_names_of_the_moons_never_overlap(page):
    from itertools import combinations

    from PySide6.QtCore import QRectF

    page.chips._chips["jupiter"].click()
    page.span.pick(7)
    page.settle(lambda: page.result is not None and page.result.days == 7)
    for width in (780, 1150):
        page.resize(width, 700)
        for jd in np.linspace(page.time.start, page.time.end, 90):
            page.time.show_moment(jd)
            for v in (page.jupiter, page.strip):
                v.grab()
                inside = QRectF(v.rect())
                for (a, r), (b, q) in combinations(v.names, 2):
                    assert not r.intersects(q), (a.text, b.text, jd)
                assert all(inside.contains(r) for _, r in v.names)
            assert len(page.strip.names) == 4, jd  # none is left out


def test_times_in_utc_and_an_old_red_spot_is_said_to_be_old(page):
    page.system.pick("utc")
    assert "UTC" in page.status.text() and page.time.text.text().split("(")[0].strip().endswith("UTC")
    assert page.spot.old(WINTER) and "out of date" in page.spot_info.toolTip()
    assert page.spot_row.isHidden()  # behind the info sign, until it is badly out of date
    page.spot = redspot.Spot(91, "2025-06-01", 21, "test")
    page._fill_events()
    assert not page.spot_row.isHidden()


def test_red_spot_dialog(page):
    from jbvbs.ui.planetary import SpotDialog

    page.ctx.settings.online_enabled = False
    d = SpotDialog(page, page.ctx, page.spot)
    assert not d.look.isEnabled() and "switched off" in d.note.text()
    d.on.setText("yesterday")
    assert "year-month-day" in d.validate()
    d.lon.setText("104")
    d.on.setText("2026-12-01")
    assert d.validate() is None and redspot.load().longitude == 104
    d._found(redspot.Spot(79, "2025-12-01", 16, "list"))
    assert "not newer" in d.note.text()
