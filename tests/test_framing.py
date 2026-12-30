"""Camera, picture size and target search: published sensor numbers, the real catalogue, a public observatory as the place."""

import pytest
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.core.models import Exposure
from jbvbs.planning import finder as fi
from jbvbs.planning import framing as fr
from jbvbs.planning import tonight as tn

GREENWICH = (51.4779, 0.0)
WINTER = 2461405.25  # 2027-01-02 18:00 UTC
APSC = fr.Rig("test", 6248, 4176, 3.76, 400)
TARGETS = {t.name: t for t in tn.targets()}


def test_scale_and_field_of_a_known_set_up():
    assert APSC.scale == pytest.approx(1.939, abs=0.001)
    assert APSC.sides == pytest.approx((201.8, 134.9), abs=0.2)
    assert all(c.width * c.pixel < 37000 and c.pixel > 1.5 for c in fr.CAMERAS)  # none is larger than full frame
    assert len({c.name for c in fr.CAMERAS}) == len(fr.CAMERAS)


def test_set_ups_come_from_the_users_own_exposures():
    def e(**k):
        return Exposure(path="a.fit", **({"camera": "A", "width": 3840, "height": 2160, "pixel_size_um": 2.9, "focal_length_mm": 400.0} | k))

    rigs = fr.rigs_of([e(jd_utc_mid=1.0), e(focal_length_mm=401.0, jd_utc_mid=2.0), e(camera="B", jd_utc_mid=3.0), e(focal_length_mm=None)])
    assert [(r.camera, r.focal) for r in rigs] == [("B", 400.0), ("A", 401.0)]


def test_mosaics():
    a, b = APSC.sides
    assert fr.panels(a, b, APSC) == (1, 1)
    assert fr.panels(a * 1.85, b, APSC) == (2, 1) and fr.panels(a * 1.86, b * 1.01, APSC) == (3, 2)
    upright = fr.Rig("test", 4176, 6248, 3.76, 400)
    assert fr.panels(a * 1.5, 10, upright) == (1, 2)
    assert "mosaic of 2 by 1" in fr.words(a * 1.5, 10, APSC) and "nicely" in fr.words(a * 0.7, 10, APSC)
    assert "small" in fr.words(2, 2, APSC) and "no size" in fr.words(None, None, APSC) and "Far larger" in fr.words(5000, 5000, APSC)


def test_the_camera_is_turned_along_the_object():
    assert fr.along(90, APSC) == 0 and fr.along(0, APSC) == 90 and fr.along(None, APSC) == 0
    assert fr.along(30, fr.Rig("test", 10, 20, 3, 400)) == 30


def test_moving_the_frame():
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    start = SkyCoord(10 * u.deg, 60 * u.deg)
    for east, north in ((30, 0), (0, -45), (60, 60)):
        p = SkyCoord(*fr.moved(10, 60, east, north), unit="deg").transform_to(start.skyoffset_frame())
        assert (p.lon.deg * 60, p.lat.deg * 60) == pytest.approx((east, north), abs=0.05)


def test_types_and_filters_of_well_known_objects():
    kind = {n: fi.kind_of(TARGETS[n]) for n in ("M 42", "M 31", "M 57", "M 1", "M 13", "NGC 7023")}
    assert kind == {"M 42": fi.EMISSION, "M 31": "Galaxy", "M 57": "Planetary nebula", "M 1": "Supernova remnant", "M 13": "Globular cluster",
                    "NGC 7023": fi.REFLECTION}  # fmt: skip
    assert fi.glows(TARGETS["M 42"]) and fi.glows(TARGETS["M 1"]) and not fi.glows(TARGETS["M 31"]) and not fi.glows(TARGETS["NGC 7023"])
    assert set(map(fi.kind_of, TARGETS.values())) <= set(fi.KINDS)
    assert 170 > TARGETS["M 31"].angle > 20  # degrees from north


def test_every_wish_is_kept():
    w = fi.Wanted(height=45, hours=2, kinds=frozenset({fi.EMISSION}), filter=fi.DUAL, fit=fi.SINGLE)
    night = fi.search(WINTER, GREENWICH, w, APSC)
    assert night.found and night.hidden > 0
    for f in night.found:
        assert f.kind == fi.EMISSION and f.pick.altitude >= 45 and (f.pick.end - f.pick.begin) * 24 >= 1.95
        assert fr.panels(f.target.size, f.target.width or f.target.size, APSC) == (1, 1)
    lower = fi.search(WINTER, GREENWICH, fi.Wanted(20, 2, w.kinds, w.filter, w.fit), APSC)
    assert {f.title for f in night.found} < {f.title for f in lower.found}
    assert [f.pick.points for f in lower.found] == sorted((f.pick.points for f in lower.found), reverse=True)


def test_search_by_name():
    for text, name in (("m31", "M 31"), ("crab", "M 1"), ("ngc 224", "M 31")):
        assert fi.search(WINTER, GREENWICH, fi.Wanted(15, 0.5, text=text), None).found[0].target.name == name


# ---- the page ----------------------------------------------------------------------------------
def test_the_page(window, app, monkeypatch):  # noqa: F811
    window.ctx.settings.site_lat_deg, window.ctx.settings.site_lon_deg = GREENWICH
    monkeypatch.setattr("jbvbs.ui.target_picker.now_jd", lambda: WINTER)
    window.navigate("deepsky", view="targets")
    page = window.pages["deepsky"].picker
    settle(app, lambda: bool(page.model.rows))
    assert page.no_camera.isVisibleTo(page) or not page.selected()
    page.set_rig(APSC)
    page.search.setText("M 42")
    settle(app, lambda: bool(page.model.rows) and page.model.rows[0].target.name == "M 42", 20)
    page.table.selectRow(0)
    settle(app)
    assert page.what.text().startswith("M 42") and "dual-band" in page.light_text.text()
    ra, dec = page.middle(TARGETS["M 42"])
    page.view._move(30, 0)
    assert page.middle(TARGETS["M 42"])[0] > ra and page.middle(TARGETS["M 42"])[1] == pytest.approx(dec, abs=0.01)
    page._copy()
    assert page.view.grab().width() > 100


def test_without_a_place_it_asks_for_one(window, app):  # noqa: F811
    window.navigate("deepsky", view="targets")
    page = window.pages["deepsky"].picker
    settle(app)
    assert page.place.isVisibleTo(page) and not page.model.rows


def test_the_sky_is_not_fetched_while_lookups_are_off(window, app, monkeypatch):  # noqa: F811
    asked = []
    monkeypatch.setattr("jbvbs.catalogues.client.Client._get", lambda *a: asked.append(a))  # the only way out to the internet
    test_the_page(window, app, monkeypatch)
    page = window.pages["deepsky"].picker
    settle(app, lambda: not page.sky_on.isHidden())
    assert not window.ctx.settings.online_enabled and not asked and "Nothing about you" in page.sky_text.text()
