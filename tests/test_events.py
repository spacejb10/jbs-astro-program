"""Predicted times of known variable stars and planets. The rows in tests/data are real catalogue rows, unchanged."""

import csv
import io
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QShowEvent
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.catalogues import events as ev
from jbvbs.catalogues import shapes, tess
from jbvbs.catalogues.client import Client, OfflineMiss, Reply
from jbvbs.core import settings
from jbvbs.photometry import timing
from jbvbs.ui import sky_events as page_mod
from jbvbs.ui import sky_events as se
from jbvbs.ui import sky_filters as sf
from jbvbs.ui.sky_lists import SkyLists, now_jd

DATA = Path(__file__).parent / "data"
GREENWICH = (51.4779, 0.0)
AT = 2461401.5  # 27 December 2026, 0 h UTC
PLANET = {"pl_name": "HD 189733 b", "hostname": "HD 189733", "ra": "300.1821223", "dec": "22.7097759", "sy_vmag": "7.67",
          "pl_trandur": "1.8233621", "pl_trandep": "2.4", "pl_ratror": "0.15534", "pl_imppar": "0.6636", "ttv_flag": "0", "pl_controv_flag": "0"}  # fmt: skip


def times():
    return list(csv.DictReader(io.StringIO((DATA / "hd189733b_times.csv").read_text(encoding="utf-8"))))


@pytest.fixture
def lists():
    stars = [ev.Known(**r) for r in ev.read_stars((DATA / "vsx_rows.tsv").read_text(encoding="utf-8"))]
    ev.add_lengths(stars, ev.read_lengths((DATA / "gcvs_rows.tsv").read_text(encoding="utf-8")))
    out = ev.Lists([*ev.join_planets([PLANET], times(), AT), *stars], "2026-12-27T00:00:00Z")
    for e, c in zip(out.entries, ev.constellations(out.ra, out.dec), strict=True):
        e.constellation = c
    return out


def named(lists, name):
    return next(i for i, e in enumerate(lists.entries) if e.name == name)


@pytest.mark.parametrize(
    ("text", "kind"),
    [("EA/SD", ev.ECLIPSE), ("DCEP", ev.CEPHEID), ("CW-FU", ev.CEPHEID), ("RRAB/BL", ev.RR_LYRAE), ("SXPHE(B)", ""), ("M", ev.MIRA),
     ("M|SR", ""), ("EB|EW", ev.ECLIPSE), ("SRB", ""), ("RS", ""), ("EP", ""), ("ROT", ""), ("EA|ROT", ""), ("", "")],
)  # fmt: skip
def test_only_types_with_a_predictable_moment_are_used(text, kind):
    assert ev.star_kind(text) == (ev.SHORT if text == "SXPHE(B)" else kind)


def test_reading_the_star_catalogue(lists):
    names = {e.name for e in lists.entries}
    assert {"bet Per", "del Cep", "RR Lyr", "omi Cet", "SX Phe", "bet Lyr"} <= names
    assert len(names) == 7  # the semi-regular star in the file is left out
    algol = lists.entries[named(lists, "bet Per")]
    assert (algol.kind, algol.constellation, algol.t0, algol.period) == (ev.ECLIPSE, "Perseus", 2457675.72, 2.867343)
    assert algol.t0_err == pytest.approx(0.005) and algol.period_err == pytest.approx(5e-7)  # the filled-up zeros do not count
    assert algol.change == pytest.approx(1.21) and algol.rounded_only


def test_a_planet_uses_the_publication_that_predicts_best(lists):
    p = lists.entries[named(lists, "HD 189733 b")]
    assert p.reference == "Kokori et al. 2023" and p.url.startswith("https://ui.adsabs.harvard.edu/")
    assert p.change == pytest.approx(0.024) and p.duration == pytest.approx(1.8233621 / 24) and not p.rounded_only


def test_the_prediction_meets_transits_published_by_others(lists):
    """Counted back to the reference times of the other publications, some measured 17 years earlier.

    Publications differ from each other by up to half a minute, more than their errors, so one minute is allowed.
    """
    p = lists.entries[named(lists, "HD 189733 b")]
    checked = 0
    for s in ev.solutions(times())["HD 189733 b"]:
        cycles = (s.t0 - p.t0) / p.period
        if s.reference and round(cycles) and s.t0_err and s.t0_err < 1e-3 and s.system_err < 100 / 86400:  # Bouchy 2005 gives plain JD
            both = np.hypot(np.hypot(s.t0_err, s.system_err), p.error(cycles))
            assert abs(cycles - round(cycles)) * p.period < max(3 * both, 1 / 1440), s.reference
            checked += 1
    assert checked >= 6


def test_times_at_the_sun_become_times_on_the_earth(lists):
    """Turned back by astropy, the predicted time must give the published reference time plus whole periods."""
    p = ev.predict(lists, AT, 400)
    for i, e in enumerate(lists.entries):
        published = e.t0 + p.cycle[i] * e.period
        if e.kind == ev.TRANSIT:
            assert abs(timing.to_bjd_tdb(np.array([p.jd[i]]), e.ra, e.dec, None)[0] - published) * 86400 < 5
        else:
            assert abs(p.jd[i] - published) <= ev.LIGHT_TIME_D * 1.02
            assert abs(p.jd[i] + ev.light_time(p.jd[i], e.ra, e.dec) - published) * 86400 < 0.1


def test_height_above_the_horizon_agrees_with_astropy(lists):
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_sun
    from astropy.time import Time

    t = AT + np.arange(0, 1, 0.13)
    with timing._offline():
        there = EarthLocation.from_geodetic(GREENWICH[1] * u.deg, GREENWICH[0] * u.deg)
        frame = AltAz(obstime=Time(t, format="jd", scale="utc"), location=there)
        star = SkyCoord(47.04221 * u.deg, 40.95567 * u.deg).transform_to(frame).alt.deg
        sun = get_sun(frame.obstime).transform_to(frame).alt.deg
    assert np.abs(ev.altitude(t, np.radians(47.04221), np.radians(40.95567), *GREENWICH) - star).max() < 0.4
    assert np.abs(ev.sun_altitude(t, *GREENWICH) - sun).max() < 0.05


def test_the_next_event_is_the_first_one_that_is_not_over(lists):
    p = ev.predict(lists, AT, 7)
    i = named(lists, "HD 189733 b")
    half = lists.entries[i].duration / 2
    assert AT - half <= p.jd[i] <= AT + lists.entries[i].period
    assert ev.predict(lists, p.jd[i] + half * 0.9, 7).cycle[i] == p.cycle[i]  # still under way
    assert ev.predict(lists, p.jd[i] + half * 1.1, 7).cycle[i] == p.cycle[i] + 1
    assert np.isnan(p.jd[named(lists, "omi Cet")])  # its next maximum is further away than a week


def test_only_events_up_in_a_dark_sky(lists):
    p = ev.predict(lists, AT, 30, GREENWICH, only_visible=True)
    found = np.isfinite(p.jd)
    assert found[named(lists, "bet Per")] and not found[named(lists, "SX Phe")]  # never rises there
    assert (p.altitude[found] >= ev.MIN_ALTITUDE).all() and (p.sun[found] <= ev.MAX_SUN).all()


def test_a_prediction_that_says_nothing_is_left_out(lists):
    e = lists.entries[named(lists, "bet Per")]
    vague = ev.Lists([ev.Known(e.kind, e.name, e.ident, e.type, e.ra, e.dec, e.t0, 2.87, 0.005, 0.005)], "")  # its period cut to 2 decimals
    assert np.isnan(ev.predict(vague, AT, 7).jd[0]) and ev.unpredictable(vague, AT) == 1


def test_lists_are_kept_in_a_file_and_need_permission_to_fetch(lists, store, app_home):
    assert ev.load() is None
    ev.save(lists)
    again = ev.load()
    assert again.entries == lists.entries and again.fetched == lists.fetched
    assert again.lengths and again.entries[named(lists, "del Cep")].rise
    ev.save(ev.Lists(lists.entries, lists.fetched, lengths=False))  # as version 1.3.0 wrote them
    assert not ev.load().lengths
    ev.file().write_text("{", encoding="utf-8")
    assert ev.load() is None
    with pytest.raises(OfflineMiss):
        ev.download(Client(store, settings.Settings(online_enabled=False)), AT)


# ---- how long it lasts -------------------------------------------------------------------------
def test_durations_come_from_the_catalogues_and_are_never_guessed(lists):
    of = lambda name: ev.lasts(lists.entries[named(lists, name)])  # noqa: E731
    assert of("HD 189733 b") == (pytest.approx(1.8233621 / 24), ev.PUBLISHED)
    assert of("bet Per") == (pytest.approx(0.14 * 2.867343), ev.ROUNDED)  # 14 % of the period, 9.6 h
    assert of("bet Lyr") == (pytest.approx(lists.entries[named(lists, "bet Lyr")].period / 2), ev.HALF_ORBIT)
    assert of("del Cep") == (5.36629, ev.CYCLE)
    assert lists.entries[named(lists, "del Cep")].rise == pytest.approx(0.25 * 5.36629)
    assert ev.lasts(S_CNC) == (None, "")
    for code in ("EA", "ESD", "E", "ED|ESD", "EC|ESD"):  # may have a pause between eclipses
        assert ev.lasts(ev.Known(ev.ECLIPSE, "x", "", code, 0, 0, 1, 1)) == (None, "")
    assert ev.lasts(ev.Known(ev.TRANSIT, "x", "", "", 0, 0, 1, 1)) == (None, "")


def test_a_duration_needs_the_same_place_period_and_sort_of_star(lists):
    found = ev.read_lengths((DATA / "gcvs_rows.tsv").read_text(encoding="utf-8"))
    algol = lists.entries[named(lists, "bet Per")]
    for change in ({"dec": algol.dec + 0.01}, {"period": 2 * algol.period}, {"kind": ev.CEPHEID}):
        values = {n: getattr(algol, n) for n in ev.Known.__slots__} | {"duration": None, "rise": None} | change
        other = ev.Known(**values)
        ev.add_lengths([other], found)
        assert other.duration is None and other.rise is None, change


def test_durations_as_people_say_them(lists):
    assert [page_mod.length_text(m / 1440) for m in (0.2, 10, 59.8, 109, 120, 4 * 1440)] == ["1 min", "10 min", "1 h", "1 h 49 min", "2 h", "4.0 days"]
    texts = {e.name: page_mod.lasts_text(e) for e in lists.entries}
    assert texts["HD 189733 b"] == "1 h 49 min" and texts["bet Per"] == "about 9.6 h" and texts["del Cep"] == "Cycle of 5.4 days"
    assert page_mod.lasts_text(S_CNC) == "Not stated"


def test_an_eclipse_that_has_begun_is_shown_as_under_way(lists, monkeypatch):
    i = named(lists, "bet Per")
    e, middle = lists.entries[i], float(ev.predict(lists, AT, 7).jd[i])
    assert ev.predict(lists, middle + 0.4 * e.duration, 7).jd[i] == pytest.approx(middle)
    row = page_mod.Row(i, e, middle, 0.01, None, None, None)
    monkeypatch.setattr(page_mod, "now_jd", lambda: middle + 0.4 * e.duration)
    assert page_mod.happens(row) == "Eclipse happening now"
    monkeypatch.setattr(page_mod, "now_jd", lambda: middle + 0.6 * e.duration)
    assert page_mod.happens(row) == "Eclipse finished"
    monkeypatch.setattr(page_mod, "now_jd", lambda: middle - e.duration / 2 - 200 / 1440)
    assert page_mod.happens(row) == "Eclipse starts in 3 h 20 min"  # until it starts, not until its middle
    assert "Halfway through the eclipse. It starts" in page_mod.time_tip(row, page_mod.UTC_TIME)
    row.error = e.duration * 0.6  # too uncertain to say that it goes on right now
    monkeypatch.setattr(page_mod, "now_jd", lambda: middle)
    assert page_mod.happens(row) == "Eclipse may be happening now"


def test_whether_something_is_still_to_come(lists, monkeypatch):
    def said(name, before, error=0.001):
        i = named(lists, name)
        monkeypatch.setattr(page_mod, "now_jd", lambda: AT - before)
        return page_mod.happens(page_mod.Row(i, lists.entries[i], AT, error, None, None, None))

    half = lists.entries[named(lists, "HD 189733 b")].duration / 2
    assert said("HD 189733 b", half + 5) == "Transit starts in 5 days" and said("HD 189733 b", 0) == "Transit happening now"
    assert said("HD 189733 b", -half - 0.01) == "Transit finished"
    assert said("del Cep", 0.5) == "Cepheid brightest in 12 h" and said("del Cep", -0.01) == "Cepheid brightest, just passed"
    assert said("del Cep", 5, error=0.7) == "Cepheid brightest in 5 days" and said("del Cep", 0, error=0.7) == "Cepheid brightest about now"
    assert [page_mod.wait_text(m / 1440) for m in (0.1, 59, 60, 61, 599, 660, 3000)] == ["1 min", "59 min", "1 h", "1 h 1 min", "9 h 59 min", "11 h", "2 days"]


def test_page_offers_an_update_when_the_lists_lack_durations(page, lists):
    assert not page.message.isVisibleTo(page)
    page.ctx.settings.online_enabled = True
    page.sky.lists = ev.Lists(lists.entries, lists.fetched, lengths=False)
    page._lists_changed()
    assert page.message.isVisibleTo(page)


# ---- the page ----------------------------------------------------------------------------------
def test_page_offers_the_download_only_when_lookups_are_on(window, app):  # noqa: F811
    window.navigate("events")
    page = window.pages["events"]
    settle(app, lambda: page.sky.ready)
    assert "switched off" in page._empty._body.text()
    window.ctx.settings.online_enabled = True
    page.refresh()
    assert "Download" in page._empty._buttons.itemAt(0).widget().text()


@pytest.fixture
def page(window, app, lists):  # noqa: F811
    ev.save(lists)
    window.ctx.settings.site_lat_deg, window.ctx.settings.site_lon_deg = 51.4779, 0.001
    window.navigate("events")
    p = window.pages["events"]
    p.when.pick(90)
    settle(app, lambda: bool(p.rows) and p.site is not None)
    return p


def test_page_filters_by_sky_half_constellation_kind_and_name(page):
    p = page
    p.clear_filters()
    names = lambda: {r.e.name for r in p.model.rows}  # noqa: E731
    assert {"bet Per", "SX Phe", "HD 189733 b"} <= names()
    assert [r.jd for r in p.model.rows] == sorted(r.jd for r in p.model.rows)
    p.hemisphere.pick(page_mod.SOUTH)
    assert "SX Phe" in names() and "bet Per" not in names()
    p.hemisphere.pick("")
    p.constellation.setCurrentIndex(p.constellation.findData("Lyra"))
    assert names() == {"RR Lyr", "bet Lyr"}
    p.kinds._pick(ev.RR_LYRAE)
    assert names() == {"RR Lyr"}
    p.clear_filters()
    p.kinds._pick(ev.TRANSIT)
    p.search.setText("Algol")
    p._filter()
    assert not names() and "other filters" in p.none_text.text()
    p.clear.click()  # keeps the name
    assert names() == {"bet Per"}
    p.search.setText("beta per")
    p._filter()
    assert names() == {"bet Per"}
    p.mag.setCurrentIndex(p.mag.findData(6.0))
    p.search.setText("HD 189")
    p._filter()
    assert not names() and not p.export.isEnabled() and p.none.isVisibleTo(p)


def test_page_shows_one_event_in_both_time_systems(page):
    p = page
    p.clear_filters()
    p.table.selectRow(next(n for n, r in enumerate(p.model.rows) if r.e.name == "HD 189733 b"))
    r = p.chosen
    texts = [w.text() for w in p.next.findChildren(page_mod.label().__class__)]
    assert "Halfway, local" in texts and "Halfway, UTC" in texts and "Starts" in texts and "Lasts" in texts and "1 h 49 min" in texts and page_mod.when_text(r.jd, "utc") in texts
    for n in range(len(p.model.rows)):  # every kind of star has its own texts
        p.table.selectRow(n)
        assert p.chosen.e.name == p.panel.title.text() or p.panel.open_key is None
        assert p.facts.findChildren(page_mod.label().__class__)
    p.table.selectRow(next(n for n, r in enumerate(p.model.rows) if r.e.name == "HD 189733 b"))
    p.system.pick("utc")
    assert p.model.columns[0].title == "Predicted (UTC)" and p.chosen.e.name == "HD 189733 b"


def test_page_keeps_only_what_can_be_seen_from_the_site(page, app):  # noqa: F811
    page.clear_filters()
    page.visible.setChecked(True)
    settle(app, lambda: bool(page.rows) and all(r.visible for r in page.rows))
    assert "SX Phe" not in {r.e.name for r in page.rows}


def test_saved_table_names_its_sources_and_not_the_site(page):
    text = page_mod.table_text(page.rows, "2026-12-27T00:00:00Z")
    assert "VSX" in text and "Nothing here was measured by your telescope" in text and "HD 189733 b" in text
    assert "published in whole percent of the period" in text and "one full cycle" in text
    assert "51.47" not in text


def test_stopping_the_application_ends_a_download(window, app, monkeypatch):  # noqa: F811
    window.ctx.settings.online_enabled = True
    sky = SkyLists.of(window.ctx)
    sky.stop()
    sky.fetch()
    settle(app, lambda: not sky.busy)
    assert sky.lists is None and sky.problem


def test_mira_stars_get_a_date_only(lists):
    assert ev.only_a_date(ev.MIRA, 0.1) and not ev.only_a_date(ev.ECLIPSE, 0.1) and ev.only_a_date(ev.CEPHEID, 0.7)
    mira = lists.entries[named(lists, "omi Cet")]
    up, sun = ev.at_site(mira, AT + 0.5, GREENWICH, all_day=True)  # asked at noon, answered for the night
    assert 30 < up < 37 and sun <= ev.MAX_SUN  # it culminates 35.5 degrees high at Greenwich
    assert ev.at_site(mira, AT + 120, GREENWICH, all_day=True)[0] < 0  # in late April it is beside the Sun
    assert ":" not in page_mod.when_text(now_jd(), "utc", True)


# ---- the usual dip -----------------------------------------------------------------------------
S_CNC = ev.Known(ev.ECLIPSE, "S Cnc", "", "EA/DS", 130.98392, 19.03417, 2455963.503, 9.4844897)


@pytest.fixture
def gaia(store):
    """A client that is handed Gaia's real answer for S Cancri, and remembers what was asked."""
    asked = []
    text = (DATA / "gaia_s_cnc.tsv").read_text(encoding="utf-8")

    def answer(url, params):
        asked.append(params)
        return Reply(200, text, None)

    c = Client(store, settings.Settings(online_enabled=True), transport=answer, sleep=lambda _s: None)
    c.asked = asked
    return c


def test_measured_eclipse_lies_at_the_predicted_moment(gaia):
    m = shapes.from_gaia(gaia, S_CNC)
    assert len(m.value) > 50 and np.abs(m.days).max() <= S_CNC.period / 2
    assert abs(m.days[m.value.argmax()]) < 0.15  # days; the eclipse itself lasts most of a day
    outside = np.median(m.value[np.abs(m.days) > 1])
    assert 1.5 < m.value.max() - outside < 2.1  # the catalogue says 1.96 mag in another band
    assert [2014, 2017] == [ev.year_of(m.jd.min()), ev.year_of(m.jd.max())]
    shapes.from_gaia(gaia, S_CNC)
    assert len(gaia.asked) == 1  # the second time from the stored answer


def test_a_star_without_measurements_has_no_curve(gaia):
    head = [x for x in (DATA / "gaia_s_cnc.tsv").read_text(encoding="utf-8").split("\n") if x.startswith("#")]
    gaia.transport = lambda _u, _p: Reply(200, "\n".join(head), None)
    assert shapes.from_gaia(gaia, S_CNC) is None


def test_covered_part_of_a_disc():
    assert shapes.covered(np.array([0.0, 0.5, 1.2, 5.0]), 0.1) == pytest.approx([0.01, 0.01, 0, 0])
    half = shapes.covered(np.array([1.0]), 0.01)[0]  # a small disc on the edge is half inside
    assert half == pytest.approx(0.5 * 0.01**2, rel=0.01)
    z = np.linspace(0, 1.2, 500)
    assert (np.diff(shapes.covered(z, 0.15)) <= 1e-12).all()


def test_expected_dip_has_the_published_depth_and_duration(lists):
    p = lists.entries[named(lists, "HD 189733 b")]
    t, y = shapes.expected_dip(p)
    assert 1 - y.min() == pytest.approx(p.change) and y.max() == 1
    assert np.ptp(t[y < 1]) == pytest.approx(p.duration, rel=0.02)
    assert y[len(y) // 2] == y.min() and y == pytest.approx(y[::-1])
    assert shapes.expected_dip(ev.Known(ev.TRANSIT, "x", "", "", 0, 0, 1, 1, change=0.01)) is None  # no duration, no guess


ALGOL = ev.Known(ev.ECLIPSE, "bet Per", "", "", 47.04221, 40.95567, 2457675.72, 2.867343, change=1.21, duration=None)
HAT_P_32 = ev.Known(ev.TRANSIT, "HAT-P-32 b", "", "", 31.0427614, 46.6878512, 2456265.154123, 2.150008197, change=0.022160000000000003, duration=0.13002)


@pytest.fixture
def archive(store):
    """VizieR and MAST with the real TESS files of Algol and HAT-P-32, and the real answer of Gaia for S Cancri."""
    asked = []
    files = {346783960: "tess_algol_s18.fits", 292152376: "tess_hat_p_32_s18.fits"}

    def answer(url, params):
        asked.append((url, params))
        if params.get("-source") == "IV/39/tic82":
            number = 346783960 if params["-c"].startswith("47.") else 292152376 if params["-c"].startswith("31.") else 1
            return Reply(200, f"#Table\tx\nTIC\tTmag\n\tmag\n---\t---\n{number}\t9.0\n", None)
        if url.endswith("/sector"):
            return Reply(200, '{"results": [{"sector": "0018"}, {"sector": "1751"}]}', None)
        if url.endswith("/file"):
            for number, name in files.items():
                if params["uri"] == tess.file_uri(number, 18):
                    return Reply(200, "", None, (DATA / name).read_bytes())
            return Reply(404, "not found", None, b"not found")
        return Reply(200, (DATA / "gaia_s_cnc.tsv").read_text(encoding="utf-8"), None)

    c = Client(store, settings.Settings(online_enabled=True), transport=answer, sleep=lambda _s: None)
    c.asked = asked
    return c


def test_the_catalogues_duration_agrees_with_the_measured_eclipse_of_algol(archive, lists):
    """TESS saw it: nearly all the light is back at the beginning and end that the catalogue leads to, and not before."""
    length, _ = ev.lasts(lists.entries[named(lists, "bet Per")])
    m = shapes.measurements(archive, ALGOL)
    light = lambda lo, hi: np.median(m.value[(np.abs(m.days) >= lo * length) & (np.abs(m.days) < hi * length)])  # noqa: E731
    outside = light(0.6, 0.8)
    assert light(0.5, 0.55) > 0.97 * outside and light(0.3, 0.35) < 0.95 * outside and light(0, 0.05) < 0.7 * outside


def test_tess_shows_algols_eclipse_at_the_predicted_moment(archive):
    m = shapes.measurements(archive, ALGOL)
    assert m.sector == 18 and shapes.repeats(m.days, m.value, ALGOL.period) > 0.9
    assert abs(m.days[m.value.argmin()]) < 30 / 1440
    asked = len(archive.asked)
    assert shapes.measurements(archive, ALGOL).sector == 18 and len(archive.asked) == asked  # from the stored answers


def test_tess_shows_a_planet_with_the_published_depth(archive):
    m = shapes.measurements(archive, HAT_P_32)
    inside, outside = np.abs(m.days) < 0.3 * HAT_P_32.duration, np.abs(m.days) > 0.6 * HAT_P_32.duration
    depth = 1 - np.median(m.value[inside]) / np.median(m.value[outside])
    assert depth == pytest.approx(HAT_P_32.change, rel=0.2)


def test_without_a_tess_file_gaia_is_used(archive):
    m = shapes.measurements(archive, S_CNC)
    assert m.sector == 0 and len(m.value) > 50
    assert not archive._down  # a missing file says nothing about the server
    files = sum(url.endswith("/file") for url, _ in archive.asked)
    shapes.measurements(archive, S_CNC)
    assert sum(url.endswith("/file") for url, _ in archive.asked) == 2 * files > 0  # "no such file" is not remembered


def test_changes_that_do_not_follow_the_period_are_not_shown(archive):
    wrong = ev.Known(ev.RR_LYRAE, "x", "", "", ALGOL.ra, ALGOL.dec, ALGOL.t0, 0.7234567)
    assert shapes.from_tess(archive, wrong) is None


def test_stored_tess_measurements_work_offline(archive):
    shapes.measurements(archive, ALGOL)
    archive.settings.online_enabled = False
    assert shapes.measurements(archive, ALGOL).sector == 18
    with pytest.raises(OfflineMiss):
        shapes.measurements(archive, HAT_P_32)


def test_tess_sectors_and_files():
    assert tess.preferred([14, 41, 54, 81, 1751]) == [54, 41, 81, 14]
    assert tess.read_curve(b"") == []
    with pytest.raises(ValueError):
        tess.read_curve(b"<html>an error page</html>")


def test_no_star_position_is_sent_before_the_user_agrees(page, app, archive):  # noqa: F811
    from jbvbs.ui import kit

    page.ctx.settings.online_enabled = True
    page.sky._client = archive
    page.clear_filters()
    page.panel.open("event")

    def choose(name):
        page.table.selectRow(next(n for n, r in enumerate(page.model.rows) if r.e.name == name))

    choose("HD 189733 b")
    assert page.dip.plot.isVisibleTo(page) and "Not a measurement" in page.dip.origin.text()
    assert page.dip.load.isVisibleTo(page) and "is sent to" in page.dip.text.text()
    choose("bet Per")
    page.dip.showEvent(QShowEvent())
    assert not page.dip._wait.isActive() and not archive.asked and not page.dip.plot.isVisibleTo(page)
    page.dip.load.click()
    settle(app, lambda: page.dip.measured is not None)
    assert kit.recall("sky.measured.archives") and "real measurements by the TESS" in page.dip.origin.text()
    choose("HD 189733 b")
    page.dip._ask()
    settle(app, lambda: "No measurements of this transit" in page.dip.text.text())
    assert "Not a measurement" in page.dip.origin.text()  # the calculated dip stays, and is named as such


def test_the_very_name_comes_first(page):
    page.clear_filters()
    page.search.setText("bet")
    page._filter()
    assert {r.e.name for r in page.model.rows} == {"bet Per", "bet Lyr"}
    page.search.setText("betlyr")
    page._filter()
    assert page.model.rows[0].e.name == "bet Lyr"


def test_a_name_shows_its_next_event_beyond_the_chosen_days(page, app):  # noqa: F811
    """HAT-P-32 b was not found because its next transit was a day later than the 24 hours that were chosen."""
    p = page
    p.clear_filters()
    p.when.pick(1)
    settle(app, lambda: bool(p.rows) and p._made > 0)
    absent = [e.name for i, e in enumerate(p.sky.lists.entries) if i not in {r.index for r in p.rows}]
    assert absent  # within one day not every star of the list changes
    p.search.setText(absent[0].replace(" ", ""))
    p._filter()
    shown = {r.e.name: r for r in p.model.rows}
    assert absent[0] in shown and shown[absent[0]].jd > page_mod.now_jd()
    assert p.sky.lists.entries[shown[absent[0]].index].name == absent[0]  # the details belong to the same star
    assert "however far ahead" in p.status.text()
    p.search.clear()
    p._filter()
    assert absent[0] not in {r.e.name for r in p.model.rows}


# ---- the finer filters -------------------------------------------------------------------------
def minutes_of(jd):
    t = se.moment(jd + 30 / 86400)
    return t.hour * 60 + t.minute


@pytest.mark.parametrize("hours", [(22 * 60, 3 * 60), (9 * 60, 11 * 60)])
def test_the_search_goes_on_to_an_event_inside_the_hours(lists, hours):
    times = sf.Times(se.UTC_TIME, hours=hours)
    first, p = ev.predict(lists, AT, 60), ev.predict(lists, AT, 60, accept=times.accept(lists, AT, AT, 60))
    a, b = hours
    exact = [i for i in np.flatnonzero(np.isfinite(p.jd)) if not ev.only_a_date(lists.entries[i].kind, p.error[i])]
    assert len(exact) > 3
    for i in exact:
        m = minutes_of(p.jd[i])
        assert (a <= m <= b) if a <= b else (m >= a or m <= b)
        # and it is the first one: none between that one and the first event of all
        e = lists.entries[i]
        for c in range(int(first.cycle[i]), int(p.cycle[i])):
            jd = ev.to_utc(np.array([e.t0 + c * e.period]), np.array([e.ra]), np.array([e.dec]), np.array([e.kind == ev.TRANSIT]))[0]
            assert not ((a <= minutes_of(jd) <= b) if a <= b else (minutes_of(jd) >= a or minutes_of(jd) <= b))
    assert any(p.cycle[i] > first.cycle[i] for i in exact)


def test_local_hours_follow_the_clock_of_this_computer():
    start = AT + 80  # across the change to summer time in Europe and in America
    jd = start + np.arange(0, 30, 0.37)
    clock = sf.Clock(se.LOCAL, start, 30).minutes(jd)
    assert list(clock) == [(t := se.moment(j + 30 / 86400, se.LOCAL)).hour * 60 + t.minute for j in jd]


def test_dates_include_their_last_day_and_today_begins_now(lists):
    times = sf.Times(se.UTC_TIME, date(2026, 12, 28), date(2026, 12, 29))
    assert times.span(AT, 7) == (AT + 1, 2)
    assert times.span(AT + 1.5, 7) == (AT + 1.5, 1.5)
    start, days = times.span(AT, 7)
    found = ev.predict(lists, start, days, accept=times.accept(lists, AT, start, days)).jd
    found = found[np.isfinite(found)]
    assert found.size and found.min() >= AT + 1 and found.max() < AT + 3


def test_started_or_not(lists):
    i = next(i for i, e in enumerate(lists.entries) if e.kind == ev.TRANSIT and e.duration)
    e = lists.entries[i]
    half, jd = e.duration / 2, AT + 3
    for before, error, expected in ((half * 1.1, 0.001, sf.LATER), (half * 0.9, 0.001, sf.NOW), (-half * 1.1, 0.001, sf.OVER),
                                    (half * 1.1, half * 2, sf.UNKNOWN), (half * 4, half * 2, sf.LATER)):  # fmt: skip
        assert sf.state(e, jd, error, jd - before) == expected
    assert sf.state(replace(e, duration=None), jd, 0.001, jd - 1) == sf.UNKNOWN
    middle = float(ev.predict(lists, AT, 30).jd[i])
    accept = sf.Times(not_started=True).accept(lists, middle, middle, 30)
    assert ev.predict(lists, middle, 30, accept=accept).jd[i] > middle + half  # the next one, not the one under way


def test_dip_and_magnitude_limits_say_what_they_leave_out(page, app):  # noqa: F811
    everything = list(page.model.rows)
    page.mag.setCurrentIndex(0)
    page.fine.low.setText("5")
    page.fine.high.setText("60,5")
    page.fine._typed()
    assert page.model.rows and all(0.05 <= r.share <= 0.605 for r in page.model.rows)
    unstated = sum(r.share is None for r in page.rows)
    assert not unstated or f"{unstated:,} left out: magnitude or change not stated." in page.status.text()
    assert page.fine_button.text() == "More filters (1 in use)"
    page.fine.low.clear()
    page.fine.high.clear()
    page.fine.bright.setText("3")
    page.fine.faint.setText("8")
    page.fine._typed()
    assert page.model.rows and all(3 <= r.e.mag <= 8 for r in page.model.rows)
    page.fine.faint.setText("bright")
    page.fine._typed()
    assert page.fine.faint.property("invalid") and page.filter.faint is None
    page.clear_filters()
    settle(app)
    assert page.fine.active == 0 and page.filter == se.Filter() and len(page.model.rows) >= len(everything)


def test_fine_filters_are_folded_away_remembered_and_cleared(page, app):  # noqa: F811
    assert page.fine.isHidden()
    page.fine_button.click()
    assert not page.fine.isHidden()
    page.fine.use_hours.setChecked(True)
    page.fine.use_dates.setChecked(True)
    settle(app)
    assert not page.when_buttons.isEnabled() and page._times.hours == (22 * 60, 3 * 60)
    again = sf.FineFilters(lambda: se.UTC_TIME)
    assert again.use_hours.isChecked() and again.use_dates.isChecked() and again.times.hours == (22 * 60, 3 * 60)
    page.fine.first.setDate(page.fine.first.date().addDays(-3000))
    page.fine._moved()
    assert page.fine.first.date().daysTo(page.fine.last.date()) == sf.LONGEST - 1
    page.clear_filters()
    settle(app)
    assert page._times == sf.Times(page.system.key) and page.when_buttons.isEnabled()
    assert not sf.FineFilters(lambda: se.UTC_TIME).active


def test_what_cannot_be_promised_inside_the_hours_is_marked(lists):
    mira = next(e for e in lists.entries if e.kind == ev.MIRA)
    r = se.Row(0, mira, AT, 1.0, None, None, None)
    hours = sf.Times(se.UTC_TIME, hours=(22 * 60, 3 * 60))
    assert "Only the day is known" in se.doubt(r, hours) and not se.doubt(r, sf.Times())
    planet = next(e for e in lists.entries if e.kind == ev.TRANSIT)
    assert "larger than the hours" in se.doubt(se.Row(0, planet, AT, 0.3, None, None, None), hours)
    assert not se.doubt(se.Row(0, planet, AT, 0.01, None, None, None), hours)
