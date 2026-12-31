"""Stars that moved between an old plate and a new one. The places are real: measured on two public plates of 1950 and 1997 around
Groombridge 1830, one of the fastest stars of the sky, with the motions Gaia gives for the stars there."""

import dataclasses
import json
import math
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from astropy.wcs import WCS
from PySide6.QtCore import QPointF
from test_then_now import body, dialog
from test_ui import app, modules, settle, window  # noqa: F401

from jbvbs.catalogues import deepsky as ds
from jbvbs.catalogues import survey
from jbvbs.catalogues.client import Answer, CatalogueError
from jbvbs.imaging import moved, thennow, visible
from jbvbs.ingest.pictures import Picture
from jbvbs.ui import then_now

GROOMBRIDGE = "4034171629042489088"


@lru_cache
def field():
    return json.loads((Path(__file__).parent / "data" / "stars_that_moved.json").read_text(encoding="utf-8"))


def lights(rows):
    x, y, width = np.array(rows).T
    return visible.Lights(x, y, width, float(np.median(width)))


def look(change=lambda m: m, now=None):
    d = field()
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crpix, w.wcs.crval, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [901, 901], [178.24, 37.72], [-1 / 3600, 1 / 3600]
    p = Picture(Path("plate"), np.zeros((1801, 1801), np.float32), None, None, w)
    old, new = lights(d["old"]), lights(d["new"])
    fix, stars, miss = thennow._by_stars(p, new, thennow.Window(0, 0, 1801, 1801), old, w)
    assert stars > 200 and miss < 1
    movers = [change(survey.Mover(*m)) for m in d["movers"]]
    return moved.find(p, new, old, w, fix, miss, movers, date.fromisoformat(d["then"]), now or date.fromisoformat(d["now"]))


def turned(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return lambda m: survey.Mover(m.ident, m.ra, m.dec, m.pm_ra * c - m.pm_dec * s, m.pm_ra * s + m.pm_dec * c, m.mag)


def test_fast_stars_are_found_and_measured():
    found = look()
    assert found[0].star.ident == GROOMBRIDGE and found[0].arcsec == pytest.approx(332, abs=2)  # 7 arcseconds a year for 47 years
    assert len(found) >= 9 and [m.arcsec for m in found] == sorted((m.arcsec for m in found), reverse=True)
    assert all(abs(m.arcsec - m.expected) <= max(1.5, 0.3 * m.expected) for m in found)


def test_wrong_motions_are_not_confirmed():
    """The same stars with their motions turned: what is still found is chance."""
    false = [len(look(turned(d))) for d in (60, 90, 120, 150, 180, 210, 240, 270, 300)]
    assert sum(false) <= 6 and max(false) <= 2
    assert not look(now=date(1951, 5, 14))  # one year is too short for all but one, and that one is not there yet


def test_the_saved_star_list_is_used_and_completed_only_if_it_was_cut(monkeypatch):
    def row(ident, pm, mag="12.0"):
        return {"Source": ident, "RA_ICRS": "178.2", "DE_ICRS": "37.7", "pmRA": pm, "pmDE": "0.0", "Gmag": mag}

    asked = []

    class Client:
        def fetch(self, service, params, parse):
            asked.append(params)
            if "PM" in params:
                if fail:
                    raise CatalogueError("busy")
                return Answer([row("4", "80.0")], "", False, False)
            return Answer([row("1", "500.0"), row("2", "2.0"), row("3", None), row("5", "90.0", "20.5")], "", True, False)

    fail = False
    where = ((178.24, 37.72, 1.2), 178.24, 37.72, 60.0)
    assert [m.ident for m in survey.movers(Client(), *where)] == ["1"] and asked == [ds._params(ds.STARS, *ds.rounded_field(*where[0]))]
    monkeypatch.setattr(ds, "STARS", dataclasses.replace(ds.STARS, limit=4))
    assert [m.ident for m in survey.movers(Client(), *where)] == ["1", "4"] and asked[-1]["PM"] == ">30"
    fail = True
    assert [m.ident for m in survey.movers(Client(), *where)] == ["1"]


def test_marks_in_the_window(window, app, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(thennow, "_by_stars", lambda *a: (np.array([[1.0, 0, 0], [0, 1.0, 0]]), 20, 0.5))
    star = survey.Mover("1", 83.6, 22.0, 200.0, 0.0, 12.0)
    monkeypatch.setattr(moved, "find", lambda *a: [moved.Moved(star, (100.0, 80.0), (110.0, 80.0), 60.0, 59.0), moved.Moved(star, (200.0, 90.0), (200.0, 91.0), 6.0, 6.2)])
    monkeypatch.setattr(then_now, "date_taken", lambda p: (date(2024, 2, 3), False))
    d = dialog(window, app, tmp_path, monkeypatch, lambda *a: survey.read_plate(body()))
    settle(app, lambda: bool(d._found), 30)
    assert "2 stars moved, the fastest by 60″" in d.moved_note.text() and d.next_star.isVisibleTo(d)
    k = d._pair.arcsec / d.opened.picture.scale
    assert d.view.moved[0][0] == QPointF(100.5 / k, 80.5 / k) and d.view.moved[0][2] == "60″"
    d.view.grab()
    d.next_star.click()
    assert d.view.zoom > 1 and "Star 1 of 2" in d.moved_note.text() and "measured" in d.moved_note.text()
    d.marking.setChecked(False)
    assert not d.view.moved and not d.moved_marks()
    d.next_star.click()
    assert d.view.moved and "Star 2 of 2" in d.moved_note.text()
    d.done(0)
    d.deleteLater()


def test_marks_are_saved_too(app):  # noqa: F811
    a = np.zeros((400, 600), np.uint8)
    plain = then_now.labelled(a, a, ("Then", "Now"), "")
    marked = then_now.labelled(a, a, ("Then", "Now"), "", [(QPointF(200, 200), QPointF(300, 200), "60.0″")])
    for p, m in zip(plain, marked, strict=True):
        changed = np.argwhere((p != m).any(axis=2))
        assert len(changed) > 100 and changed[:, 1].min() > 180 and 170 < changed[:, 0].min() < changed[:, 0].max() < 230
