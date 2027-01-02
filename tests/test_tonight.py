"""The Tonight page: real objects, real places on public observatories, known facts about the sky."""

from pathlib import Path

import numpy as np
import pytest
from test_events import lists  # noqa: F401
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.catalogues import events as ev
from jbvbs.core.models import Exposure
from jbvbs.planning import tonight as tn

GREENWICH, SYDNEY, TROMSO = (51.4779, 0.0), (-33.86, 151.2), (69.65, 18.96)
WINTER = 2461405.25  # 2027-01-02 18:00 UTC
JUNE = 2461580.0  # 2027-06-23


def names(plan):
    return " ".join(p.title for p in plan.picks)


def test_the_list_of_objects():
    t = {g.name: g for g in tn.targets()}
    assert sum(g.fame == 3 for g in t.values()) == 106
    m31 = t["M 31"]
    assert (m31.ra, m31.dec) == pytest.approx((10.685, 41.269), abs=0.01) and m31.size == pytest.approx(178, abs=1)
    root = Path(__file__).parents[1]
    assert "OpenNGC" in (root / "docs/CREDITS.md").read_text(encoding="utf-8")
    assert "src/jbvbs/planning/data" in (root / "packaging/jbvbs.spec").read_text(encoding="utf-8")
    assert all(0 <= g.ra < 360 and -90 <= g.dec <= 90 for g in t.values())


def test_every_place_gets_its_own_sky():
    north, south = tn.plan(WINTER, GREENWICH), tn.plan(WINTER - 0.35, SYDNEY)
    assert "M 81" in names(north) and "NGC 104" not in names(north)  # 47 Tucanae never rises over England
    assert "M 81" not in names(south)
    assert north.hours > 11 > south.hours > 5 and not north.twilight
    for plan in (north, south):
        assert [p.points for p in plan.picks] == sorted((p.points for p in plan.picks), reverse=True)
        for p in plan.picks:
            assert 0 <= p.points <= 100 and p.begin <= p.best <= p.end + 1e-6 and p.reasons
            if p.group == tn.DEEP:
                assert p.altitude >= tn.LOW and plan.start <= p.begin and p.end <= plan.end


def test_summer_nights():
    june = tn.plan(JUNE, GREENWICH)
    assert june.twilight and 2 < june.hours < 5  # the Sun stays above -18 degrees
    white = tn.plan(JUNE, TROMSO)
    assert white.start is None and not [p for p in white.picks if p.group == tn.DEEP]


def test_what_is_over_is_not_offered():
    evening = tn.plan(WINTER, GREENWICH)
    late = tn.plan(WINTER + 0.4, GREENWICH)  # 03:36 in the same night
    assert late.start >= WINTER + 0.4 and late.hours < evening.hours
    assert all(p.end >= WINTER + 0.4 and p.best >= WINTER + 0.4 - 1e-6 for p in late.picks)


def test_moonlight():
    up = np.array([True, True, True, False])
    full = tn.moonlight(1.0, up, np.array([10.0, 60.0, 150.0, 10.0]))
    assert full[0] == 1 and full[0] > full[1] > full[2] > 0 and full[3] == 0
    assert tn.moonlight(0.1, up, np.full(4, 30.0))[0] < 0.05
    assert tn.separation(0.0, 0.0, np.array([[0.0, 2.0, 0.0]]))[0] == pytest.approx(90)


def test_framing():
    e = Exposure(path="a.fit", width=6000, height=4000, focal_length_mm=400.0, pixel_size_um=3.76)
    f = tn.field_of([e])
    assert (f.long, f.short) == pytest.approx((193.7, 129.2), abs=0.5)
    assert tn.field_of([Exposure(path="a.fit", width=6000, height=4000)]) is None
    assert tn.fits(60, f)[0] > tn.fits(400, f)[0] and "Larger" in tn.fits(400, f)[1] and "Tiny" in tn.fits(1, f)[1]
    assert tn.fits(None, f)[1] == "" and tn.fits(60, None)[1] == ""


def test_changing_stars_happen_wholly_in_the_dark(lists):  # noqa: F811
    seen = []
    for day in range(40):
        p = tn.plan(WINTER + day, GREENWICH, None, lists)
        assert p.had_events
        for c in (c for c in p.picks if c.group == tn.CHANGE):
            seen.append(c.title)
            assert p.start <= c.begin < c.end <= p.end and c.kind in ("Exoplanet transit", "Eclipsing star")
            assert ev.altitude(np.array([c.begin, c.end]), np.radians(c.ra), np.radians(c.dec), *GREENWICH).min() >= tn.LOW
    assert "bet Per" in seen  # Algol is eclipsed every 2.87 days, so some of 40 nights must show it


def test_page(window, app, lists):  # noqa: F811
    ev.save(lists)
    window.navigate("tonight")
    page = window.pages["tonight"]
    settle(app, lambda: page.place.isVisibleTo(page))
    assert page.plan is None  # without a place it asks for one
    window.ctx.settings.site_lat_deg, window.ctx.settings.site_lon_deg = GREENWICH
    window.ctx.settings_changed.emit()
    settle(app, lambda: page.plan is not None and page.plan.had_events)
    assert not page.place_row.isVisibleTo(page) and not page.place.isVisibleTo(page) and page.model.rows and not page.lists_row.isVisibleTo(page)
    assert "weather is not known" in page.foot.text() and page.head.text()
    page.activate(group=tn.PLANET)
    assert {p.group for p in page.model.rows} <= {tn.PLANET}
    page.activate(group="")
    page.table.selectRow(0)
    page.table.clicked.emit(page.model.index(0, 0))  # a click opens the panel
    assert page.what.text() == page.model.rows[0].title and page.details.isVisibleTo(page)
    assert all(c.text(p) is not None for c in page.model.columns for p in page.model.rows)


def test_somebody_elses_exposures_do_not_move_the_user(window, app, monkeypatch):  # noqa: F811
    page_of = window.navigate
    ctx = window.ctx
    theirs = Exposure(path="a.fit", site_lat_deg=SYDNEY[0], site_lon_deg=SYDNEY[1])
    ctx.dataset_id = ctx.store.create_dataset("Theirs")
    monkeypatch.setattr(ctx.store, "exposures", lambda *_a, **_k: [theirs])
    page_of("tonight")
    page = window.pages["tonight"]
    settle(app, lambda: page.plan is not None)
    assert page.place_row.isVisibleTo(page)  # nothing typed yet: the page says whose place it is
    planned = []
    monkeypatch.setattr(tn, "plan", lambda now, site, *a, **k: planned.append(site) or page.plan)
    ctx.settings.site_lat_deg, ctx.settings.site_lon_deg = GREENWICH
    ctx.settings_changed.emit()
    settle(app, lambda: bool(planned))
    assert planned[-1] == GREENWICH and not page.place_row.isVisibleTo(page)


def test_before_dawn_the_coming_night_is_planned():
    late = tn.plan(WINTER + 0.53, GREENWICH)  # 06:43, when less than an hour of darkness is left
    assert late.hours > 10 and late.start > WINTER + 0.9
    assert tn.plan(WINTER + 0.4, GREENWICH).start < WINTER + 0.5  # with hours left it is still this night
    white = tn.plan(JUNE, TROMSO)
    assert white.start is None


def test_the_best_known_come_first():
    plan = tn.plan(WINTER, GREENWICH)
    first = [p.title for p in plan.picks[:12]]
    assert "Jupiter" in first and any("Andromeda" in t for t in first) and any("Pleiades" in t for t in first)
    assert any(p.title.startswith("M 42") for p in plan.picks)
    assert 0 < sum(p.verdict == tn.BEST for p in plan.picks) < len(plan.picks) / 2
