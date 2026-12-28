"""Radio, What's on: meteor showers and Jupiter's storms against published values (tests/data/radio_published.json), and the page."""

import json
from pathlib import Path

import numpy as np
import pytest

from jbvbs.radio import jupiter, meteors, sky

PUBLISHED = json.loads((Path(__file__).parent / "data" / "radio_published.json").read_text(encoding="utf-8"))
NOW = 2461402.5  # 28 December 2026, 0 UT
LONDON, SYDNEY, TROMSO, QUITO = (51.5, -0.1), (-33.9, 151.2), (69.6, 18.9), (0.0, -78.5)
PLACES = (LONDON, SYDNEY, TROMSO, QUITO, (89.9, 0.0), (-89.9, 179.9), (0.0, 180.0))


def jd(year, month, day, hour=0, minute=0):
    from datetime import date

    return date(year, month, day).toordinal() + 1721424.5 + (hour + minute / 60) / 24


def test_peaks_agree_with_the_meteor_organization():
    by = {s.code: s for s in meteors.SHOWERS}
    for code, when in PUBLISHED["peaks"].items():
        at = jd(2027, *when)
        assert abs(meteors.moment_of(by[code].longitude, at + 20) - at) * 24 < 0.7, code


def test_radiants_move_as_in_the_calendar():
    by = {s.code: s for s in meteors.SHOWERS}
    # month, day, right ascension, declination from table 6 of the calendar
    for code, m, d, ra, dec in (("PER", 8, 20, 57, 58), ("ORI", 10, 30, 101, 16), ("GEM", 12, 20, 118, 32), ("ETA", 4, 20, 323, -7), ("SDA", 8, 10, 349, -13)):
        a, b = meteors.radiant(by[code], float(meteors.sun_longitude(jd(2027, m, d))[0]))
        assert float(np.degrees(np.arccos(sky.unit(a, b) @ sky.unit(ra, dec)))) < 2.5, code


def test_showers_anywhere_on_earth():
    for site in PLACES:
        rows = meteors.coming(NOW, site)
        assert len(rows) == len(meteors.SHOWERS) and all(c.end + 1 > NOW and c.begin <= c.peak + 2 and c.end >= c.peak - 2 for c in rows)
        assert [c.peak for c in rows] == sorted(c.peak for c in rows)
    by = {c.shower.code: c for c in meteors.coming(NOW, SYDNEY)}
    assert not by["URS"].reaches and not by["PER"].reaches and by["SDA"].top > 70  # the north's showers do not rise there
    here = {c.shower.code: c for c in meteors.coming(NOW, LONDON)}
    assert here["QUA"].active(NOW) and 0 < here["QUA"].peak - NOW < 8  # begins in one year, peaks in the next
    assert not here["PHO"].reaches or here["PHO"].top < 15
    after = {c.shower.code: c for c in meteors.coming(jd(2027, 1, 6), LONDON)}["QUA"]
    assert after.active(jd(2027, 1, 6)) and after.peak < jd(2027, 1, 6)  # still going on after its peak


def test_storms_agree_with_radio_jove():
    """Every storm of its list for 2028, which was not used to set the limits. The list leaves out what is far from the meridian, so ours may be longer."""
    listed = PUBLISHED["storms"]
    mine = jupiter.windows(jd(2028, 1, 1), jd(2029, 1, 1))
    early, late = [], []
    for begin, minutes, kind in listed:
        end = begin + minutes / 1440
        found = [w for w in mine if w.kind.name[-1] == kind and w.begin < end and w.end > begin]
        assert len(found) == 1, (begin, kind)
        early.append((found[0].begin - begin) * 1440)
        late.append((end - found[0].end) * 1440)
    assert len(listed) == 224 and max(early) < 10 and max(late) < 10
    assert np.median(np.abs(early)) < 3


def test_storms_at_a_place():
    for site in PLACES:
        rows = jupiter.storms(NOW, 30, site)
        assert 25 < len(rows) < 60
        for s in rows:
            assert s.visible == (s.height >= jupiter.LEAST) and s.why and (s.chance != jupiter.GOOD or (s.sun < -6 and s.height >= 25))
    assert not any(s.visible for s in jupiter.storms(NOW, 30, (-89.9, 0.0)))  # Jupiter is in the north then


def test_sources_over_a_day():
    london, sydney = ({u.source.key: u for u in sky.day(NOW, p)} for p in (LONDON, SYDNEY))
    assert london["casa"].always and london["cena"].never and sydney["casa"].never and sydney["centre"].top > 85
    # the highest point follows from the latitude alone
    assert london["cyga"].top == pytest.approx(90 - 51.5 + 40.73, abs=0.3) and london["taua"].top == pytest.approx(90 - 51.5 + 22.0, abs=0.3)
    for u in london.values():
        assert all(u.start <= a < b <= u.end for a, b in u.spans) and (u.now > 0) == any(a <= NOW <= b for a, b in u.spans)


# ---- the page --------------------------------------------------------------------------------------
@pytest.fixture
def page(app_home, monkeypatch):
    import time

    from PySide6.QtWidgets import QApplication

    from jbvbs.core.settings import Settings
    from jbvbs.core.store import Store
    from jbvbs.ui import background, radio, registry, theme
    from jbvbs.ui.context import AppContext

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    monkeypatch.setattr(radio, "now_jd", lambda: NOW)
    store = Store()
    p = radio.RadioPage(AppContext(store, Settings()), registry.entry("radio"))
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

    p.settle = settle
    yield p
    p.close()
    background.pool().waitForDone(20000)
    app.processEvents()
    store.close()


def live(page, site=LONDON):
    page.ctx.settings.site_lat_deg, page.ctx.settings.site_lon_deg = site
    page.ctx.settings_changed.emit()
    page.settle(lambda: page.site == site)


def test_page_asks_for_the_place_first(page):
    page.refresh()
    page.settle(lambda: page.stack.currentWidget() is page.place_page)
    live(page)
    assert page.stack.currentWidget() is page.whats_on


def test_whats_on_for_both_hemispheres(page):
    live(page)
    page.system.pick("utc")
    w = page.whats_on
    assert "Quadrantids" in w.answer.text() and "Up now" in w.answer.text() and "Jupiter" in w.answer.text()
    names = [c.shower.name for c in w.shower_model.rows]
    assert names[0] == "Quadrantids" and w.shower_model.columns[1].text(w.shower_model.rows[0]) == "Mon 4 Jan 2027, 03:34"
    some = len(w.storm_model.rows)
    w.only.setChecked(False)
    assert len(w.storm_model.rows) > some > 0
    for c in w.shower_model.columns:
        assert all(isinstance(c.text(r), str) and (not c.tip or isinstance(c.tip(r), str)) for r in w.shower_model.rows)
    assert all(w.chart.words(u) for u in w.chart.rows) and "Does not rise" in w.chart.words(next(u for u in w.chart.rows if u.source.key == "cena"))
    live(page, SYDNEY)
    by = {c.shower.code: c for c in w.shower_model.rows}
    assert w._window(by["PER"]) == "Not at your place"
    assert "calculated" in page.status.text().lower()
