"""The report to the Minor Planet Center. Places in the file test are those JBAP measured for 433 Eros; the star patterns are plain arithmetic."""

import math

import numpy as np
import pytest

from jbvbs.catalogues import astrometry as am
from jbvbs.core.errors import JbvbsError
from jbvbs.core.models import Candidate, Category, Evidence, Measurement, Provenance, Sighting
from jbvbs.reporting import ades
from jbvbs.ui.mpc_form import designation

D = ades.Details("433", "xxx", "A. Tester", "Reflector", 0.4, "CCD")
EROS = [
    ades.Place(2459426.46921, 254.525777, -30.080156, 0.044, 0.053, 12.5348, 0.08, 628, 2.8, 60.285, 0.049, 1529),
    ades.Place(2459426.52628, 254.526965, -30.069450, 0.031, 0.033, 12.4129, 0.06, 1025, 2.0, 60.285, 0.032, 1556),
    ades.Place(2459426.55323, 254.527514, -30.064337, 0.034, 0.038, None, None, 1351, None, None, 0.036, 1544),
]


@pytest.mark.parametrize("text, found", [
    ("433", ("permID", "433")), ("(433) Eros", ("permID", "433")), ("433 Eros", ("permID", "433")), ("1P", ("permID", "1P")),
    ("2009 KO42", ("provID", "2009 KO42")), ("2014  AA", ("provID", "2014 AA")), ("C/2020 F3", ("provID", "C/2020 F3")),
    ("2040 P-L", ("provID", "2040 P-L")), ("JB00001", ("trkSub", "JB00001")), ("Eros", None), ("", None), ("2009 II1", None), ("a|b1", None),
])  # fmt: skip
def test_designations(text, found):
    assert ades.identify(text) == found


def rows(text):
    table = [[c.strip() for c in line.split("|")] for line in text.splitlines() if line[0] not in "#!"]
    return [dict(zip(table[0], r, strict=True)) for r in table[1:]]


def test_the_file(tmp_path):
    path = ades.export(D, EROS[::-1], tmp_path / "r.psv")
    text = path.read_text("utf-8")
    assert text.startswith("# version=2022\n# observatory\n! mpcCode XXX\n# submitter\n! name A. Tester\n")
    first, _, last = rows(text)
    assert first["permID"] == "433" and first["obsTime"] == "2021-07-30T23:15:39.7Z" and first["stn"] == "XXX" and first["mode"] == "CCD"
    assert (first["ra"], first["dec"], first["mag"], first["band"], first["astCat"]) == ("254.525777", "-30.080156", "12.53", "G", "Gaia3")
    assert last["mag"] == last["band"] == last["seeing"] == ""  # unknown stays empty
    assert "trkSub" not in first


def test_adding_to_a_report(tmp_path):
    path = ades.export(D, EROS, tmp_path / "r.psv")
    with pytest.raises(JbvbsError, match="already"):
        ades.export(D, EROS[:1], path, add=True)
    other = ades.Details("65803", "XXX", "A. Tester", "Reflector", 0.4, "CCD")
    ades.export(other, EROS, path, add=True)
    text = path.read_text("utf-8")
    assert text.count("# version") == 1 and text.count("# observatory") == 2 and text.count("433 ") == 3
    strange = tmp_path / "notes.psv"
    strange.write_text("shopping", "utf-8")
    with pytest.raises(JbvbsError, match="no report"):
        ades.export(other, EROS, strange, add=True)
    assert strange.read_text("utf-8") == "shopping"


@pytest.mark.parametrize("change, word", [
    ({"designation": "Eros"}, "name alone"), ({"designation": "JB1"}, "known asteroids"), ({"code": "X"}, "observatory code"),
    ({"observer": " | "}, "your name"), ({"aperture_m": math.nan}, "diameter"), ({"aperture_m": 200.0}, "diameter"),
])  # fmt: skip
def test_what_is_missing_is_said(change, word):
    d = ades.Details(**{**{k: getattr(D, k) for k in D.__slots__}, **change})
    assert word in (ades.problem_with(d) or "")
    assert ades.problem_with(D) is None


def test_the_plane_and_back():
    for ra0, dec0 in ((254.5, -30.1), (359.999, 60.0), (10.0, 89.0)):
        x, y = am.to_plane([ra0 + 0.1], [dec0 + 0.05], ra0, dec0)
        ra, dec = am.from_plane(float(x[0]), float(y[0]), ra0, dec0)
        assert (ra - ra0 - 0.1 + 180) % 360 - 180 == pytest.approx(0, abs=1e-9) and dec == pytest.approx(dec0 + 0.05, abs=1e-9)


def test_a_shifted_and_turned_field_is_put_right():
    rng = np.random.default_rng(1)
    gx, gy = rng.uniform(-800, 800, (2, 300))
    turn = math.radians(0.02)
    x = (gx * math.cos(turn) - gy * math.sin(turn)) * 1.0001 - 3.0
    y = (gx * math.sin(turn) + gy * math.cos(turn)) * 1.0001 + 2.0
    noise = rng.normal(0, 0.05, (2, 200))
    # a third of the stars seen are not in the catalogue
    sx, sy = np.concatenate([x[:200] + noise[0], rng.uniform(-800, 800, 60)]), np.concatenate([y[:200] + noise[1], rng.uniform(-800, 800, 60)])
    M, used, partner, spread = am.fit_stars(sx, sy, gx, gy)
    assert used.size >= 195 and (used[used < 200] == partner[used < 200]).all() and max(spread) < 0.07
    assert M @ np.array([-3.0, 2.0, 1.0]) == pytest.approx([0, 0], abs=0.03)  # the middle of the field
    assert am.fit_stars(sx[:5], sy[:5], gx, gy) is None


def finding(times, **extra):
    return Candidate(Category.MOVING_OBJECT, "t", "m", "high", [], [Sighting(i, 5.0, 5.0, t, {"snr": i}) for i, t in enumerate(times)], "k", extra=extra)


def test_a_few_places_from_every_night():
    times = [*np.linspace(100.0, 100.2, 40), *np.linspace(101.0, 101.1, 12)]
    parts = am._evenly(finding(times).sightings)
    assert len(parts) == 10 and all(p[0].values["snr"] == max(s.values["snr"] for s in p) for p in parts)
    place = EROS[0]
    made = [ades.Place(t, *[getattr(place, n) for n in place.__slots__[1:]]) for t in (100.0, 100.1, 100.2, 101.0)]
    assert "Only 1" in am.too_few(made) and am.too_few(made[:3]) is None and am.too_few([])


def test_calculated_places_are_never_reported():
    assert am.refusal(finding([1.0, 1.1, 1.2])) is None
    assert "too faint" in am.refusal(finding([1.0, 1.1, 1.2], added_up=3))
    assert "At least" in am.refusal(finding([1.0]))


def test_the_known_asteroid_is_filled_in():
    c = finding([1.0, 1.1, 1.2])
    assert designation(c) == ""
    c.measurements = [Measurement("Separation from Eros", 1.0, "arcsec", None, Provenance.CATALOGUE, "SkyBoT, seen from the Earth's centre.")]
    assert designation(c) == ""  # a name alone is not accepted there
    c.evidence = [Evidence("SkyBoT (IMCCE): consistent with (433) Eros, class NEA>Amor, predicted 1 arcsec away", Provenance.CATALOGUE)]
    assert designation(c) == "433"
