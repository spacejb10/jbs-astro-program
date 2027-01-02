"""The comparison of a dip with other colours. The numbers are plain patterns, except the depths of WASP-43 b, which JBAP measured."""

import math

import numpy as np
import pytest

from jbvbs.core.models import Candidate, Category
from jbvbs.engines.combine import same_dip
from jbvbs.engines.transit import TransitEngine
from jbvbs.ingest import reader
from jbvbs.photometry import colours

# WASP-43 b on 2021-04-09 through four filters at once: depth and error of the box
WASP43 = {"zs": (0.0194, 0.0017), "gp": (0.0214, 0.0021), "ip": (0.0213, 0.0018), "rp": (0.0202, 0.0015)}


def box(depth, err, mid=0.5, duration=0.1):
    return colours.Box(mid, duration, depth, err, 1.0)


def candidate(name, mid=0.5, ra=154.9, quality="medium"):
    extra = {"group": name, "filter": name, "box": {"mid": mid, "duration": 0.05, "depth": 0.02, "err": 0.001, "beta": 1.0}}
    reasons = ["The dip is strong.", "Seen only once, so the rating cannot be higher than medium."]
    return Candidate(Category.TRANSIT, "t", "m", quality, list(reasons), [], name, ra_deg=ra, dec_deg=-9.8, extra=extra)


def test_a_real_planet_shows_alike_in_four_filters():
    for a, own in WASP43.items():
        seen = [colours.compare(box(*own), b, *WASP43[b]) for b in WASP43 if b != a]
        assert {s.verdict for s in seen} == {colours.SAME}


@pytest.mark.parametrize("depth, err, verdict", [
    (0.0, 0.002, colours.MISSES),
    (0.0, 0.01, colours.UNCLEAR),  # too noisy to say that it is missing
    (0.02, 0.01, colours.UNCLEAR),  # as deep, but this could be noise
    (0.024, 0.0005, colours.SAME),  # a fifth deeper, as the darker edge of a star can make it
    (0.04, 0.001, colours.OTHER),
    (0.012, 0.0005, colours.OTHER),
    (math.nan, math.nan, colours.UNCLEAR),
])  # fmt: skip
def test_verdicts(depth, err, verdict):
    assert colours.compare(box(0.02, 0.001), "x", depth, err).verdict == verdict


def test_another_colour_lowers_the_rating_but_never_raises_it():
    for quality in ("low", "medium"):
        c = candidate("gp", quality=quality)
        TransitEngine._apply_colours(c, "gp", box(0.02, 0.001), [colours.Seen("rp", 0.02, 0.001, colours.SAME)])
        assert c.quality == quality and "not raised" in c.quality_reasons[-1]
        TransitEngine._apply_colours(c, "gp", box(0.02, 0.001), [colours.Seen("ip", 0.0, 0.001, colours.MISSES)])
        assert c.quality == "low" and c.quality_reasons[-1].startswith("Lowers the rating: the dip is missing in another colour")
    c = candidate("gp")
    TransitEngine._apply_colours(c, "gp", box(0.02, 0.001), [colours.Seen("rp", math.nan, math.nan, colours.UNCLEAR)])
    assert c.quality == "medium" and not c.measurements and c.extra["colours"]["effect"] == ""


def test_a_star_is_compared_with_the_others_and_never_with_itself():
    flux = np.full((6, 40), 1000.0) * np.arange(1, 7)[:, None]
    cloud = np.where(np.arange(40) % 7 == 0, 0.7, 1.0)
    flux = flux * cloud
    flux[0, 15:25] *= 0.9
    y, w = colours.relative(flux, flux * 0.01, np.ones(flux.shape, bool))
    assert np.allclose(y[0, 15:25], 0.9) and np.allclose(np.delete(y[0], np.arange(15, 25)), 1.0) and (w[0] > 0).all()
    assert np.allclose(y[1:], 1.0)  # its dip does not show up, turned round, in the others
    t = np.arange(40) / 400
    depth, err = colours.depth_at(t, y, w, np.zeros(40, int), 0, box(0.1, 0.01, 19.5 / 400, 10 / 400))
    assert depth == pytest.approx(0.1, abs=1e-6) and err > 0
    y, w = colours.relative(flux[:3], flux[:3] * 0.01, np.ones((3, 40), bool))
    assert np.isnan(y).all() and not w.any()  # two comparison stars are too few


def test_one_dip_through_two_filters_is_one_finding():
    a = candidate("gp")
    assert same_dip(a, candidate("rp")) and not same_dip(a, a)
    assert not same_dip(a, candidate("rp", mid=0.6)) and not same_dip(a, candidate("rp", ra=154.91))


def test_all_colours_in_one_reading_are_what_single_readings_give(tmp_path, monkeypatch):
    from jbvbs.core.models import Exposure

    raw = np.arange(48, dtype=np.uint16).reshape(6, 8)
    e = Exposure(path="x", width=8, height=6, channels=1, bayer_pattern="RGGB", header={})
    monkeypatch.setattr(reader, "read_raw", lambda _: raw.copy())
    both = reader.read_planes(e, ("R", "B"))
    for p in "RB":
        assert np.array_equal(both[p].data, reader.read_plane(e, p).data)
    assert both["R"].data[0, 0] == 0 and both["B"].data[0, 0] == 9
