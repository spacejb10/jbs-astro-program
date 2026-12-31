"""Distances from the Sloan Digital Sky Survey. The rows are real answers for the surroundings of M 51."""

import json
from collections import Counter
from pathlib import Path

import pytest

from jbvbs.catalogues import deepsky as ds
from jbvbs.catalogues import distance as dist
from jbvbs.catalogues.services import parse_skyserver

DATA = Path(__file__).parent / "data"
M51 = json.loads((DATA / "deepsky_m51.json").read_text(encoding="utf-8"))
ROWS = json.loads((DATA / "sdss_m51.json").read_text(encoding="utf-8"))


def galaxies(rows):
    return [t for t in ds.merge(rows) if t.kind == ds.GALAXY]


def kinds(things):
    return Counter(t.distance.kind if t.distance else "none" for t in things)


def test_measured_redshifts_replace_estimates_and_fill_gaps():
    before, after = galaxies(M51), galaxies(M51 | ROWS)
    assert [t.name for t in after] == [t.name for t in before]  # none is added
    assert kinds(after)[dist.REDSHIFT] >= kinds(before)[dist.REDSHIFT] + 50 and kinds(after)["none"] < kinds(before)["none"]
    for a, b in zip(before, after, strict=True):
        if a.distance and a.distance.kind in (dist.MEASURED, dist.REDSHIFT):
            assert b.distance == a.distance  # what was measured stays
        if ds.SDSS.name in b.sources:
            assert b.distance is None or "SDSS DR16" in b.distance.how
    m51 = next(t for t in after if t.name == "M 51")
    assert m51.distance.kind == dist.MEASURED


def one(z=None, e=0.0001, distance=None, no_distance="", known=None, colours=False):
    t = ds.Thing(ds.GALAXY, "PGC 1", 202.0, 47.0, distance=distance, z=known)
    t.no_distance = no_distance or t.no_distance
    ds._sdss({(ds.SDSS_COLOURS if colours else ds.SDSS).key: [{"ra": 202.0, "dec": 47.001, "z": z, "zErr": e}]}, [t])
    return t


def test_estimates_from_colours_are_used_only_where_they_are_good():
    assert one(0.2, 0.02, colours=True).distance.kind == dist.COLOURS
    assert one(0.07, 0.01, colours=True).distance is None  # near ones are often wrong by more than half
    assert one(0.2, 0.02, known=0.03, colours=True).distance is None  # another catalogue says something else
    assert one(0.2, 0.02, no_distance=ds.TOO_NEAR, colours=True).distance is None
    other = dist.from_redshift(0.15, 0.015, True, "GLADE+")
    assert one(0.2, 0.001, distance=other, colours=True).distance is other
    assert one(0.2, 0.0001, distance=other).distance.kind == dist.REDSHIFT


def test_a_galaxy_next_door_loses_its_wrong_estimate():
    t = one(0.0008, distance=dist.from_redshift(0.15, 0.015, True, "GLADE+"))
    assert t.distance is None and t.no_distance == ds.TOO_NEAR
    assert one(-9999.0, -9999.0).distance is None


def test_the_suns_own_motion():
    towards, away = dist.seen_from_rest(0.0, 167.942, -6.944), dist.seen_from_rest(0.0, 347.942, 6.944)
    assert towards * dist.C == pytest.approx(369.82) and away * dist.C == pytest.approx(-369.82)


@pytest.mark.parametrize(("ra", "dec", "radius", "words"), [
    (202.47, 47.2, 0.3, "s.ra BETWEEN 202.0"), (0.1, 10.0, 0.5, "(s.ra >= 359."), (359.9, 10.0, 0.5, "OR s.ra <= 0."), (10.0, 89.8, 0.5, "WHERE s.dec BETWEEN 89.300 AND 90.000"),
])  # fmt: skip
def test_the_question_covers_the_field_everywhere(ra, dec, radius, words):
    measured, colours = ds.sdss_questions(ra, dec, radius)
    assert words in measured and "p.r < 19 " in colours
    assert "p.r < 17.5 " in ds.sdss_questions(ra, dec, 4.0)[1]


def test_other_answers_are_refused():
    assert parse_skyserver('[{"TableName": "Table1", "Rows": []}, {"TableName": "SqlQuery", "Rows": [{"query": ""}]}]') == []
    for wrong in ("<html>busy", "[]", '{"ErrorCode": 400}', '[{"TableName": "Table1"}]', ""):
        with pytest.raises(ValueError):
            parse_skyserver(wrong)
