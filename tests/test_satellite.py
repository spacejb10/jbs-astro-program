"""Geometry, thresholds and decision rules of the trail module. No image containing a line is made or searched."""

import math

import numpy as np
import pytest
from scipy.stats import norm

from jbvbs.core.errors import InsufficientData
from jbvbs.core.models import Dataset, Exposure, Quality
from jbvbs.core.settings import Settings
from jbvbs.engines import satellite as sat
from jbvbs.engines.base import AnalysisContext
from jbvbs.engines.registry import get_engine
from jbvbs.imaging import lines
from jbvbs.imaging.lines import Segment


def test_segment_length_angle_and_points():
    s = Segment(1, 2, 4, 6)  # 3-4-5 triangle
    assert s.length == 5 and s.middle == (2.5, 4)
    assert s.angle == pytest.approx(math.degrees(math.atan2(4, 3)))
    assert s.at(5) == pytest.approx((4, 6)) and s.at(-5) == pytest.approx((-2, -2))
    # y increases downwards: down-right is 45 degrees, up-right is 135, and direction does not matter
    assert Segment(0, 0, 1, 1).angle == pytest.approx(45)
    assert Segment(0, 1, 1, 0).angle == pytest.approx(135)
    assert Segment(1, 1, 0, 0).angle == pytest.approx(45)
    assert Segment(5, 0, 0, 0).angle == pytest.approx(0)


def test_angle_between_wraps():
    assert lines.angle_between(179, 1) == pytest.approx(2)
    assert lines.angle_between(10, 100) == pytest.approx(90)


def test_distance_to_a_segment():
    s = Segment(0, 0, 10, 0)
    along, across = s.coordinates(3, 4)
    assert (along, across) == (3, 4)  # positive on the +y side for a line along +x
    assert s.distance(3, 4) == 4
    assert s.distance(13, 4) == 5  # beyond the end: distance to the end point
    assert s.distance(-3, -4) == 5


def test_mapping_uses_column_vectors():
    quarter_turn = np.array([[0.0, -1.0, 10.0], [1.0, 0.0, 20.0], [0.0, 0.0, 1.0]])
    assert Segment(1, 0, 0, 2).mapped(quarter_turn) == Segment(10, 21, 8, 20)


def test_clipping():
    assert lines.clip(Segment(-5, 5, 20, 5), 11, 11) == Segment(0, 5, 10, 5)
    assert lines.clip(Segment(2, 2, 3, 4), 11, 11) == Segment(2, 2, 3, 4)
    assert lines.clip(Segment(-1, 0, -1, 9), 11, 11) is None  # parallel to a border and outside
    assert lines.clip(Segment(-5, 1, 1, -5), 11, 11) is None  # passes the corner outside
    full = lines.chord(Segment(4, 4, 5, 5), 11, 11)
    assert (full.x1, full.y1, full.x2, full.y2) == pytest.approx((0, 0, 10, 10))


def test_binned_coordinates():
    assert lines.binned_to_full(0, 4) == 1.5 and lines.binned_to_full(2, 1) == 2
    seg = Segment(1.5, 5.5, 9.5, 1.5)
    assert sat.SatelliteEngine._to_binned(seg, 4) == Segment(0, 1, 2, 0)


def test_block_mean_crops_limits_and_keeps_gaps():
    a = np.arange(20, dtype=np.float32).reshape(4, 5)
    assert lines.block_mean(a, 2, -np.inf, np.inf).tolist() == [[3, 5], [13, 15]]
    assert lines.block_mean(a, 2, 0, 5).tolist() == [[2.75, 3.75], [5, 5]]  # limited to 2, 3, 5, 5
    a[0, 0] = np.nan
    assert np.isnan(lines.block_mean(a, 2, -np.inf, np.inf)[0, 0])


def test_masks():
    disc = lines.mask_discs((5, 5), np.array([2.0]), np.array([1.0]), np.array([1.0]))
    assert disc.sum() == 5 and disc[1, 2] and disc[0, 2] and disc[1, 3] and not disc[2, 3]
    band = lines.mask_segment((5, 6), Segment(1, 2, 4, 2), 0.5)
    assert np.argwhere(band).tolist() == [[2, 1], [2, 2], [2, 3], [2, 4]]


def test_radon_sums_by_hand():
    a = np.arange(1, 17, dtype=np.float32).reshape(4, 4)  # rows 1-4, 5-8, 9-12, 13-16
    (h2, two), (h4, four) = list(lines.radon_levels(a))
    pad = 4
    assert (h2, two.shape) == (2, (2, 2, 8)) and (h4, four.shape) == (4, (1, 4, 8))
    assert two[0, 0, pad + 1] == 2 + 6  # straight down column 1
    assert two[1, 1, pad + 0] == 9 + 14  # one step right
    assert four[0, 0, pad + 2] == 3 + 7 + 11 + 15
    assert four[0, 3, pad + 0] == 1 + 6 + 11 + 16  # the diagonal
    assert four[0, 3, pad - 1] == 5 + 10 + 15  # enters through the left border
    assert four[0, 3, pad + 2] == 3 + 8  # leaves through the right border


def test_radon_counts_pixels_of_an_odd_height():
    levels = dict(lines.radon_levels(np.ones((3, 2), np.float32)))
    assert levels[4][0, 0, 3 + 1] == 3  # three real rows, one added empty row


def test_quadrants_undo():
    a = np.arange(6).reshape(2, 3)
    for q, view in enumerate(lines._quadrants(a)):
        for row in range(view.shape[0]):
            for col in range(view.shape[1]):
                x, y = lines._to_image(q, col, row, a.shape)
                assert a[int(y), int(x)] == view[row, col]


def test_best_run():
    assert lines.best_run(np.array([0, 0, 2, 2, np.nan, 2, 0.0]), 1.0) == (2, 5)


def test_spikes_are_blanked_but_steps_stay():
    v = np.array([1.0, 1, 1, 50, 1, 1, 1])
    lines.drop_spikes(v, 1.0)
    assert np.isnan(v[3]) and np.isfinite(np.delete(v, 3)).all()
    step = np.array([0.0, 0, 0, 50, 50, 50, 50])
    lines.drop_spikes(step, 1.0)
    assert np.isfinite(step).all()


def test_binned_light_and_scatter():
    mean, err = lines.binned_light(np.array([1.0, 3, np.nan, np.nan, 5, 5]), 2.0, 3)
    assert mean[0] == 2 and np.isnan(mean[1]) and mean[2] == 5
    assert err[0] == pytest.approx(2 / math.sqrt(2))
    assert lines.intrinsic_scatter(np.array([1.0, 1, 1, 1, 1]), np.full(5, 0.1)) == 0
    assert math.isnan(lines.intrinsic_scatter(np.ones(4), np.ones(4)))
    # variance of 1..5 is 2.5; minus 0.25 from the errors, relative to the mean 3
    got = lines.intrinsic_scatter(np.arange(1.0, 6), np.full(5, 0.5))
    assert got == pytest.approx(1.5 / 3)


def test_threshold_rises_with_trials():
    assert sat.required_sigma(0.01, 10, 7.0) == 7.0
    needed = sat.required_sigma(1e-4, 10**8, 5.0)
    assert 10**8 * norm.sf(needed) == pytest.approx(1e-4)


def test_shared_length_and_same_line():
    a = Segment(0, 0, 10, 0)
    assert sat.shared_length(a, Segment(5, 0, 15, 0)) == pytest.approx(0.5)
    assert sat.shared_length(a, Segment(18, 0, 14, 0)) == pytest.approx(-1)  # a gap of 4 over a length of 4
    assert sat.same_line(a, Segment(20, 1, 30, 1), 1.5)
    assert not sat.same_line(a, Segment(20, 3, 30, 3), 1.5)
    assert not sat.same_line(a, Segment(0, 0, 10, 1), 1.5)  # 5.7 degrees


def seen(x1, x2, minute, complete=True):
    return sat.Seen(Segment(x1, 0, x2, 0), 60.0, 2460000.5 + minute / 1440, complete)


def test_continuation_needs_matching_speed():
    a = seen(0, 60, 0)  # 1 px/s
    assert sat.continuation(a, seen(120, 180, 2), 2.0) == pytest.approx(1.0, rel=1e-3)
    assert sat.continuation(a, seen(300, 360, 2), 2.0) is None  # would need 2.5 px/s
    assert sat.continuation(a, seen(120, 240, 2), 2.0) is None  # twice as fast
    assert sat.continuation(a, seen(0, 60, 2), 2.0) is None  # the same place, not a continuation
    # cut by the border after 30 of 60 px: its middle is 15 px short of the true one
    assert sat.continuation(a, seen(120, 150, 2, complete=False), 2.0) == pytest.approx(1.0)
    assert sat.continuation(seen(0, 60, 0, False), seen(120, 180, 2, False), 2.0) is None


def features(**changes):
    base = dict(edges=2, length_in_star_widths=500, chord_share=1.0, width_ratio=1.1, visible=1.0, axis_angle=30.0,
                on_sensor=False, on_sky=False, field_moved=True)  # fmt: skip
    return sat.Features(**{**base, **changes})


@pytest.mark.parametrize(
    ("changes", "kind"),
    [
        ({}, "satellite"),
        ({"trailed_stars": 0.8, "edges": 0}, "trailed stars"),
        ({"trailed_stars": 0.8}, "satellite"),  # star trails do not run from edge to edge
        ({"on_sensor": True}, "sensor line"),
        ({"on_sensor": True, "on_sky": True, "field_moved": False, "axis_angle": 0.0}, "sensor line"),
        ({"on_sensor": True, "on_sky": True, "field_moved": False}, "sky structure"),
        ({"on_sky": True}, "sky structure"),
        ({"on_sensor": True, "on_sky": True}, "sky structure"),  # a large nebula shines at both places
        ({"on_sky": True, "bright_star": True}, "diffraction spike"),
        ({"on_sky": None, "bright_star": True}, "diffraction spike"),
        ({"bright_star": True}, "satellite"),  # shown to be absent in the next frame
        ({"width_ratio": 0.4, "edges": 0, "length_in_star_widths": 40}, "particle track"),
        ({"width_ratio": 0.4}, "satellite"),
        ({"width_ratio": 5.0}, "aircraft"),
        ({"parallel": 1, "visible": 0.5}, "aircraft"),
        ({"parallel": 1, "blinking_partner": True}, "aircraft"),
        ({"blinking_partner": True}, "satellite"),
        ({"parallel": 1}, "satellite"),
        ({"tapered": True, "edges": 0}, "meteor"),
        ({"tapered": True, "edges": 0, "continues": True}, "satellite"),
        ({"width_ratio": math.nan}, "satellite"),
    ],
)
def test_classifier(changes, kind):
    assert sat.classify(features(**changes)) == kind


def test_grades():
    assert sat.grade(features(), 20, 7, True, False)[0] == Quality.HIGH
    assert sat.grade(features(), 8, 7, True, False)[0] == Quality.MEDIUM
    assert sat.grade(features(), 20, 7, False, False)[0] == Quality.MEDIUM
    assert sat.grade(features(chord_share=0.1), 8, 7, True, False)[0] == Quality.LOW
    assert sat.grade(features(), 20, 7, True, True)[0] == Quality.LOW  # a stack


def test_verdict_from_neighbours():
    v = sat.SatelliteEngine._verdict
    assert v([], "sky") is None
    assert v([{"sky": 0.9, "sky_err": 0.1}], "sky") is True
    assert v([{"sky": 0.0, "sky_err": 0.1}], "sky") is False
    assert v([{"sky": 0.0, "sky_err": 0.5}], "sky") is None  # too noisy to say
    assert v([{"sky": 0.0, "sky_err": 0.1}, {"sky": 0.9, "sky_err": 0.1}], "sky") is True
    assert v([{"sensor": 0.9, "sensor_err": 0.1}], "sky") is None
    # A line just over the limit that loses a quarter of its light to a permanent glow is no detection any more.
    partial = [{"sky": 0.35, "sky_err": 0.1}]
    assert v(partial, "sky") is None and v(partial, "sky", 0.05) is True and v(partial, "sky", 0.6) is None
    assert v([{"sky": 0.25, "sky_err": 0.1}], "sky", 0.05) is None  # the glow itself is not certain


class NoProducts:
    """Stands in for the product store when nothing could be measured."""

    failures: dict = {}
    notes: dict = {}

    def ensure(self, exposures, progress=None):
        return {}

    def groups(self, exposures):
        return []


def test_refuses_without_frames(tmp_path):
    ctx = AnalysisContext(
        Dataset(1, "d", ""), [Exposure("a.fit", id=1)], NoProducts(), sat.SatelliteEngine.resolve_params(None), Settings(),
        None, tmp_path, lambda f, m: None, lambda: False,
    )  # fmt: skip
    with pytest.raises(InsufficientData):
        sat.SatelliteEngine().run(ctx)


def test_params_and_registry():
    p = sat.SatelliteEngine.resolve_params({"min_sigma": 1, "max_per_frame": "x"})
    assert p["min_sigma"] == 5.0 and p["max_per_frame"] == 8
    assert get_engine("satellite") is sat.SatelliteEngine


def test_straighten_reads_the_right_coordinates():
    # Each pixel holds its own coordinates, x + 100 y, so the values show which places were read.
    yy, xx = np.mgrid[:20, :30]
    ramp = (xx + 100 * yy).astype(np.float32)
    strip = lines.straighten(ramp, Segment(5, 10, 15, 10), 2, None)
    assert strip.shape == (11, 5)
    assert strip[0].tolist() == [805, 905, 1005, 1105, 1205]  # the normal of a line along +x points to +y
    assert strip[:, 2].tolist() == [1005 + i for i in range(11)]
    down = lines.straighten(ramp, Segment(5, 2, 5, 6), 1, None)
    assert down[0].tolist() == [206, 205, 204]  # going down, the normal points to -x
    outside = lines.straighten(ramp, Segment(0, 0, 4, 0), 1, None)
    assert np.isnan(outside[:, 0]).all() and np.isfinite(outside[:, 1:]).all()
    hidden = lines.straighten(ramp, Segment(5, 10, 15, 10), 2, lambda x, y: x > 14.5)
    assert np.isnan(hidden[10]).all() and np.isfinite(hidden[:10]).all()


def test_nothing_visible_gives_nothing():
    empty = np.zeros((64, 64), np.float32)
    assert lines.strongest_line(empty, np.zeros_like(empty, bool), 16) is None
    assert math.isnan(lines.robust_sigma(np.array([np.nan])))


# ---- nebulae and galaxies ------------------------------------------------------------------------------------------
def shares(*values, err=0.1):
    return [{"sky": v, "sky_err": err} for v in values]


def test_a_line_is_compared_with_more_than_the_two_exposures_next_to_it():
    assert sat.compared_with(20, 52) == [7, 18, 19, 21, 22, 33, 46]
    assert sat.compared_with(0, 1) == [] and sat.compared_with(0, 2) == [1] and sat.compared_with(1, 3) == [0, 2]
    for n in range(1, 30):
        for i in range(n):
            picks = sat.compared_with(i, n)
            assert i not in picks and picks == sorted(set(picks)) and all(0 <= j < n for j in picks)
            assert len(picks) >= min(3, n - 1)  # what a middle value needs


def test_many_exposures_decide_by_their_middle_value():
    v = sat.SatelliteEngine._verdict
    assert v(shares(0.0, 0.02, -0.03, 0.01, 0.9), "sky") is False  # one exposure with something else in it
    assert v(shares(1.2, 0.7, 1.1, 0.9, err=0.4), "sky") is True  # each alone is too uncertain to say
    assert v(shares(1.2, err=0.4), "sky") is None
    assert v(shares(0.2, 0.4, -0.3, 0.45, 0.1, err=0.03), "sky") is None  # they contradict each other


def test_absence_needs_two_witnesses_where_the_background_has_structure():
    v = sat.SatelliteEngine._verdict
    assert v(shares(0.0), "sky") is False and v(shares(0.0), "sky", structured=True) is None
    assert v(shares(0.0, 0.0), "sky", structured=True) is False
    assert v(shares(0.9), "sky", structured=True) is True


def test_weak_undecided_lines_are_not_listed():
    def out(sigma=20.0, **changes):
        return sat.uncertain(features(**{"contrast": 20.0, **changes}), sigma, 7.0)

    assert not out() and not out(sigma=7.5)  # shown to be absent in other exposures
    assert not out(on_sky=None)  # undecided, but long, strong and as wide as a star
    assert out(on_sky=None, sigma=8.0, chord_share=0.4) and not out(on_sky=None, sigma=20.0, chord_share=0.4)
    assert not out(on_sky=None, sigma=8.0)  # across the whole frame
    assert out(on_sky=None, chord_share=0.1) and out(on_sky=None, width_ratio=3.5)
    assert out(on_sky=None, contrast=2.0) and out(on_sky=None, contrast=math.nan)
    assert out(structured=True, contrast=2.0) and not out(structured=True)
    assert out(on_sky=None, structured=True, width_ratio=2.5) and not out(on_sky=None, width_ratio=2.5)
    assert not out(on_sky=None, chord_share=0.1, continues=True)


def test_an_unlikely_number_of_trails():
    assert sat.unlikely_number(79, 150) and sat.unlikely_number(20, 60)
    assert not sat.unlikely_number(3, 1) and not sat.unlikely_number(3, 52) and not sat.unlikely_number(12, 300)


def test_ridges_beside_a_line_measure_the_structure():
    # Bands of plain numbers along x: the band under the segment is compared with those beside it.
    bands = np.zeros((101, 60), np.float32)
    bands[48:53] = 10
    bands[::7] += 1
    contrast, structure = lines.surroundings(bands, Segment(5, 50, 55, 50), 2, lambda x, y: np.zeros(x.shape, bool), 1.0)
    assert contrast > 5 and np.isfinite(structure)
    assert all(math.isnan(v) for v in lines.surroundings(bands, Segment(5, 50, 55, 50), 2, lambda x, y: np.ones(x.shape, bool), 1.0))


def test_structure_is_a_weakness_that_is_named():
    quality, reasons = sat.grade(features(structured=True, contrast=6.0), 20, 7, True, False)
    assert quality == Quality.MEDIUM and any("nebula or galaxy" in r for r in reasons)
    assert sat.grade(features(structured=True, contrast=30.0), 20, 7, True, False)[0] == Quality.HIGH
