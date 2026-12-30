"""Naming satellites. The truth is SatChecker's own prediction for the Royal Observatory Greenwich, fetched 2026-12-30: no picture is made up."""

import csv
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from jbvbs.catalogues import crossmatch, passing
from jbvbs.catalogues.client import CatalogueError, Client, Reply
from jbvbs.core.errors import JbvbsError
from jbvbs.core.models import Candidate, Category, Exposure, Provenance, Sighting
from jbvbs.core.settings import Settings
from jbvbs.ui import names

DATA = json.loads((Path(__file__).parent / "data/passes.json").read_text(encoding="utf-8"))
PASSES = DATA["passes"]
PLACE = DATA["lat"], DATA["lon"], DATA["elev"]
ROWS = [[p["name"], p["number"], *p["lines"]] for p in PASSES]
OPENED = DATA["start"] - 30 / 86400


def trail(p, moved=0.0, shift=0.0):
    (a, d), (b, e) = p["ends"]
    return passing.Trail(((a, d + moved), (b, e + moved)), OPENED + shift, 120.0)


def archive(rows):
    text = io.StringIO()
    w = csv.writer(text)
    w.writerow(["satellite_name", "satellite_id", "tle_line1", "tle_line2", "epoch", "date_collected", "data_source"])
    w.writerows([*r, "", "", ""] for r in rows)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("tle_data.csv", text.getvalue())
    return out.getvalue()


@pytest.mark.parametrize("p", PASSES, ids=lambda p: p["number"])
def test_the_right_satellite_is_named(p):
    m = passing.compare(passing.orbits_from(ROWS), trail(p), *PLACE)
    assert [f.number for f in m.fits] == [p["number"]]
    f = m.fits[0]
    assert f.off < 0.02 and f.angle < 0.1  # two programs, partly with different orbits of the same day
    assert abs((f.jd - DATA["start"]) * 86400 - p["seconds"] / 2) < 1.5  # also the moment is right


def test_other_lines_fit_nothing():
    o, low = passing.orbits_from(ROWS), PASSES[0]
    assert not passing.compare(o, trail(low, moved=1.0), *PLACE).fits  # beside its path
    assert not passing.compare(o, trail(low, shift=20 / 1440), *PLACE).fits  # twenty minutes later it is gone
    assert not passing.compare(o, trail(low), -33.86, 151.2).fits  # from Sydney
    (a, d), (b, e) = low["ends"]
    across = passing.Trail(((a, d), (a + (e - d) / math.cos(math.radians(d)), d - (b - a) * math.cos(math.radians(d)))), OPENED, 120.0)
    assert not passing.compare(o, across, *PLACE).fits  # through its path, but at right angles
    assert passing.compare(o, passing.Trail(trail(low).ends, OPENED + 30, 120.0), *PLACE).tested == 0  # orbits a month old


def test_the_shadow_of_the_earth():
    sunward = np.array([[1.0, 0, 0]] * 3)
    places = np.array([[7000.0, 0, 0], [-7000.0, 0, 0], [-7000.0, 7000.0, 0]])
    assert passing._sunlit(places, sunward).tolist() == [True, False, True]


def test_the_archive_is_only_told_the_date(store, app_home, monkeypatch):
    monkeypatch.setattr(passing, "ENOUGH", len(ROWS))
    asked = []
    c = Client(store, Settings(online_enabled=True), transport=lambda u, p: asked.append((u, p)) or Reply(200, "", None, archive(ROWS)), sleep=lambda _s: None)
    first = passing.orbits(c, OPENED)
    assert asked == [(passing.ARCHIVE.urls[0], {"epoch": "2461400.0", "format": "zip"})] and len(first.names) == len(ROWS)
    c.settings.online_enabled = False
    assert passing.orbits(c, OPENED).names == first.names and len(asked) == 1  # now from this computer, also without lookups
    with pytest.raises(CatalogueError, match="July 2019"):
        passing.orbits(c, 2458000.0)


def test_nonsense_is_not_an_archive():
    for body in (b"", b"<html>", archive(ROWS)):  # the last has far too few
        with pytest.raises(ValueError):
            passing.read_archive(body)


def saved(store, p, **changes):
    """One exposure whose plate solution puts the trail's real ends on the pixels (100, 100) and (100, 1100)."""
    (a, d), (b, e) = p["ends"]
    ds = store.create_dataset(f"d{len(store.datasets())}")
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [(a + b) / 2, (d + e) / 2], [500.5, 500.5]
    w.wcs.cdelt = [-0.002, 0.002]
    x, y = w.all_world2pix([a, b], [d, e], 0)
    head = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": (a + b) / 2, "CRVAL2": (d + e) / 2, "CRPIX1": 500.5, "CRPIX2": 500.5,
            "CD1_1": -0.002, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 0.002}  # fmt: skip
    facts = {"path": "a.fits", "width": 1000, "height": 1000, "has_wcs": True, "header": head, "exposure_s": 120.0, "content_id": "a",
             "jd_utc_mid": OPENED + 60 / 86400, "site_lat_deg": PLACE[0], "site_lon_deg": PLACE[1], "site_elev_m": PLACE[2]}  # fmt: skip
    store.add_exposures(ds, [Exposure(**{**facts, **changes})])
    (shot,) = store.exposures(ds)
    line = {"type": "line", "x1": float(x[0]), "y1": float(y[0]), "x2": float(x[1]), "y2": float(y[1]), "width": 3.0}
    run = store.start_run(ds, "satellite", "1", {})
    c = Candidate(Category.SATELLITE, "Trail in a.fits", "m", "medium", [], [Sighting(shot.id, jd_utc_mid=shot.jd_utc_mid, shape=line)], "k", ra_deg=(a + b) / 2, dec_deg=(d + e) / 2)
    return store.save_candidates(ds, run, "satellite", [c])[0]


def check(store, cid, monkeypatch, cfg=None):
    monkeypatch.setattr(passing, "ENOUGH", len(ROWS))
    cfg = cfg or Settings(online_enabled=True)
    c = Client(store, cfg, transport=lambda _u, _p: Reply(200, "", None, archive(ROWS)), sleep=lambda _s: None)
    return crossmatch.crossmatch_candidates(store, [cid], cfg, lambda _f, _m="": None, c)


def test_a_candidate_gets_its_name(store, monkeypatch):
    p = PASSES[0]
    cid = saved(store, p)
    r = check(store, cid, monkeypatch)
    assert (r["checked"], r["matched"], r["errors"], r["messages"]) == (1, 1, [], [])
    c = store.candidate(cid)
    (said,) = [e for e in c.evidence if e.provenance == Provenance.CATALOGUE]
    assert said.text.startswith(f"Possibly {p['name']}") and c.quality == "medium"
    assert names.display_title(c) == f"{p['name']} (possible match)"
    check(store, cid, monkeypatch)
    assert store.candidate(cid).evidence == c.evidence  # not said twice
    told = json.dumps(c.extra["satellites"]) + said.text
    assert "51.4" not in told and "from you" not in told and "distance" not in told  # nothing that says where the telescope stood


def test_no_satellite_fits(store, monkeypatch):
    cid = saved(store, PASSES[0], jd_utc_mid=OPENED + 0.02)
    assert check(store, cid, monkeypatch)["matched"] == 0
    c = store.candidate(cid)
    assert "None of 12 satellites" in c.evidence[-1].text and names.display_title(c) == "Trail in a.fits"


def test_what_is_missing_is_said(store, monkeypatch):
    unplaced = saved(store, PASSES[0], site_lat_deg=None, site_lon_deg=None)
    assert "place of the telescope" in check(store, unplaced, monkeypatch)["messages"][0]
    here = Settings(online_enabled=True, site_lat_deg=PLACE[0], site_lon_deg=PLACE[1])
    assert check(store, unplaced, monkeypatch, here)["matched"] == 1  # the place typed in Settings serves too
    assert "is a stack" in check(store, saved(store, PASSES[0], is_stack=True, content_id="b"), monkeypatch)["messages"][0]


def test_switched_off_and_nothing_stored(store):
    cid = saved(store, PASSES[0])
    with pytest.raises(JbvbsError, match="Allow online lookups"):
        crossmatch.crossmatch_candidates(store, [cid], Settings(), lambda _f, _m="": None)
