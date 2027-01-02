"""Arithmetic, decision rules and refusals of the transit module. No light curve is simulated: the small numbers
below are worked out by hand and are not observations. The search itself has not run on real exposures yet."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from jbvbs.core.errors import InsufficientData
from jbvbs.core.models import Dataset, Exposure, Quality
from jbvbs.core.settings import Settings
from jbvbs.engines.base import AnalysisContext
from jbvbs.engines.registry import get_engine
from jbvbs.engines.transit import Event, Periodic, TransitEngine
from jbvbs.imaging.types import FrameGroup
from jbvbs.photometry import transit_model as tm


def test_trapezoid_values():
    # T14 = 4 around t = 10, a quarter of it (1) spent fading: contacts at 8, 9, 11, 12
    t = np.array([7.0, 8.0, 8.5, 9.0, 10.0, 11.0, 11.75, 12.0, 13.0])
    lost = tm.trapezoid(t, 10.0, 4.0, 0.25, 0.02)
    assert lost == pytest.approx([0, 0, 0.01, 0.02, 0.02, 0.02, 0.005, 0, 0])
    assert tm.trapezoid(np.array([9.0]), 10.0, 4.0, 0.5, 0.02) == pytest.approx([0.01])  # V shape: half way down


def test_model_adds_the_line():
    f = tm.TrapezoidFit(10.0, 4.0, 0.25, 0.02, 1.0, 0.001, None, None, None, None, 1.0, 9)
    assert f.model(np.array([10.0, 20.0])) == pytest.approx([0.98, 1.01])


def test_radius_ratio():
    r, e = tm.radius_ratio(0.01, 0.002)
    assert r == pytest.approx(0.1) and e == pytest.approx(0.01)
    assert math.isnan(tm.radius_ratio(0.0, 0.1)[0])
    assert tm.radius_ratio(0.04, None) == (pytest.approx(0.2), None)


def test_coverage_leaves_gaps_out():
    # hours 0,1,2,3 then a pause and 13,14,15: spacing 1 h, stretches of 4 and 3 exposures
    c = tm.coverage(np.array([0, 1, 2, 3, 13, 14, 15]) / 24)
    assert c.cadence_d * 24 == pytest.approx(1.0)
    assert c.hours == pytest.approx(7.0) and c.longest_h == pytest.approx(4.0)
    assert [(a * 24, b * 24) for a, b in c.gaps] == [pytest.approx((3.0, 13.0))]
    assert tm.coverage(np.array([5.0])).hours == 0.0
    assert tm.coverage(np.array([])).gaps == []


def test_period_lower_limit_stops_at_gaps():
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 9.0, 10.0])
    assert tm.period_lower_limit(t, 1.0, 2.0) == pytest.approx(3.0)  # unbroken from 0 to 4
    assert tm.period_lower_limit(t, 1.0, 10.0) == pytest.approx(9.0)  # the pause of 5 cannot hide half a dip of 10
    assert tm.period_lower_limit(np.array([]), 1.0, 1.0) == 0.0


def test_duration_grid_limits():
    d = tm.duration_grid(2 / 1440, 5 / 24, 8 / 24) * 24  # every 2 min, 5 h unbroken
    assert d[0] == pytest.approx(0.33) and d[-1] <= 3.75 and d[1] / d[0] == pytest.approx(1.3)
    assert d[-1] * 1.3 > 3.75
    assert tm.duration_grid(10 / 1440, 5 / 24, 8 / 24)[0] * 1440 == pytest.approx(50)  # five exposures
    assert tm.duration_grid(10 / 1440, 1 / 24, 8 / 24).size == 0
    assert tm.duration_grid(float("nan"), 1.0, 1.0).size == 0


def test_trials_and_threshold():
    assert tm.independent_epochs([6.0, 1.0], 2.0) == pytest.approx(4.0)  # three places and one
    assert tm.trial_count(10, [6.0], np.array([2.0, 3.0])) == pytest.approx(50.0)
    assert tm.snr_threshold(0.00135, 1.0, 0.0) == pytest.approx(3.0, abs=0.001)
    assert tm.snr_threshold(0.0135, 10.0, 0.0) == pytest.approx(3.0, abs=0.001)
    assert tm.snr_threshold(0.01, 100.0, 6.0) == 6.0


def test_binned_beta_by_hand():
    ones = np.ones(5)
    # one point per bin, values +-1: mean square 1, factor sqrt(5/4)
    r = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    assert tm.binned_beta(r, ones, np.arange(5)) == pytest.approx(math.sqrt(1.25))
    # two equal points per bin: the averages stay +-1 while noise would give variance 1/2
    assert tm.binned_beta(np.repeat(r, 2), np.ones(10), np.repeat(np.arange(5), 2)) == pytest.approx(math.sqrt(2.5))
    assert math.isnan(tm.binned_beta(r[:4], ones[:4], np.arange(4)))
    assert math.isnan(tm.binned_beta(r, np.zeros(5), np.arange(5)))


def test_bins_restart_in_each_stretch():
    t, labels = np.array([0.0, 0.4, 1.1, 5.0, 5.9]), np.array([0, 0, 0, 1, 1])
    assert tm.bin_ids(t, labels, 1.0).tolist() == [0, 0, 1, 2, 2]


def test_box_needs_points_and_ignores_missing_ones():
    t = np.arange(6.0)
    empty = tm.Prefix(t, np.full((1, 6), np.nan), np.zeros((1, 6))).fit(np.array([1.0]), np.array([3.0]), 5.0)
    assert math.isnan(empty.depth[0, 0]) and empty.n_in[0, 0] == 0
    few = tm.Prefix(t, np.ones((1, 6)), np.ones((1, 6))).fit(np.array([1.0]), np.array([3.0]), 5.0)
    assert few.n_in[0, 0] == 3 and math.isnan(few.depth[0, 0])


def test_box_error_matches_the_normal_equations():
    # The error depends only on times and weights: element (box, box) of the inverse of A^T W A.
    t, w = np.arange(14.0) ** 1.1, np.tile([1.0, 2.0], 7)
    box = (t >= 4.0) & (t <= 10.0)
    a = np.column_stack([np.ones(14), t, -box.astype(float)])
    expected = math.sqrt(np.linalg.inv(a.T @ (a * w[:, None]))[2, 2])
    f = tm.Prefix(t, np.ones((1, 14)), w[None, :]).fit(np.array([4.0]), np.array([10.0]), 100.0)
    assert f.n_in[0, 0] == box.sum() and f.sigma[0, 0] == pytest.approx(expected)


def test_nuisance_term_needs_variation():
    x = np.arange(12.0)
    assert tm.depth_with_term(x, np.ones(12), np.ones(12), 6.0, 4.0, np.full(12, 3.0)) is None
    assert tm.depth_with_term(x, np.ones(12), np.ones(12), 6.0, 4.0, np.full(12, np.nan)) is None


def test_fit_refuses_too_few_points():
    assert tm.fit_trapezoid(np.arange(8.0), np.ones(8), np.ones(8), 4.0, 2.0, 0.01, 1.0) is None


def clean(**changes):
    values = dict(snr=9.0, threshold=6.0, depth=0.01, n_in=20, n_before=15, n_after=15, others_tested=100,
                  half_depths=(0.0101, 0.0099), ingress=0.1, ingress_err=0.05)  # fmt: skip
    return tm.Checks(**{**values, **changes})


@pytest.mark.parametrize(
    ("changes", "quality"),
    [
        ({}, Quality.MEDIUM),  # seen once: never high
        ({"events": 3}, Quality.HIGH),
        ({"events": 3, "snr": 7.0}, Quality.MEDIUM),
        ({"events": 3, "n_in": 4}, Quality.LOW),
        ({"n_after": 2}, Quality.LOW),
        ({"events": 3, "beta": 2.5, "share_of_stretch": 0.7}, Quality.MEDIUM),  # slow noise and little normal brightness around it
        ({"others_dipping": 5}, Quality.LOW),
        ({"others_dipping": 1}, Quality.MEDIUM),
        ({"others_dipping": 10, "others_able": 59, "others_as_deep": 1}, Quality.MEDIUM),  # WASP-12, 2021-02-08
        ({"others_dipping": 10, "others_able": 59, "others_as_deep": 4}, Quality.LOW),
        ({"others_dipping": 8, "others_able": 9, "others_as_deep": 0}, Quality.LOW),  # too few good stars to overrule the others
        ({"nuisance": {"airmass": 0.62, "sky brightness": 0.66}, "beta": 2.8}, Quality.MEDIUM),  # one slow change, and slow noise
        ({"nuisance": {"airmass": 0.62, "star width (FWHM)": 0.66}, "beta": 2.8}, Quality.LOW),
        ({"transparency_drop": 0.2}, Quality.LOW),
        ({"half_depths": (0.002, 0.012)}, Quality.LOW),
        ({"nuisance": {"airmass": 0.3}}, Quality.LOW),
        ({"nuisance": {"airmass": 0.95}}, Quality.MEDIUM),
        ({"flip_near_edge": True}, Quality.LOW),
        ({"saturated": True}, Quality.LOW),
        ({"depth": 0.4, "half_depths": (0.4, 0.4)}, Quality.LOW),
        ({"bumps_as_strong": 4, "dips_as_strong": 5}, Quality.LOW),
        ({"bumps_as_strong": 1}, Quality.MEDIUM),
        ({"crowded": True}, Quality.LOW),
        ({"without_deepest": 0.76}, Quality.LOW),  # one exposure makes a quarter of the dip
        ({"without_deepest": 0.99, "flicker": 1.2}, Quality.MEDIUM),
        ({"flicker": 2.7}, Quality.LOW),
        ({"flicker": 2.7, "flicker_limit": 3.0}, Quality.MEDIUM),
        ({"flicker": 2.7, "events": 3}, Quality.HIGH),  # comes back, so it is not one cloud
        ({"blended": True, "gap_at_edge": True, "near_border": True}, Quality.LOW),  # three weaknesses, seen once
    ],
)
def test_rating_table(changes, quality):
    assert tm.judge(clean(**changes)).quality == quality


def test_one_low_exposure_is_not_a_dip():
    t, err = np.arange(20.0), np.ones(20)
    box = (t >= 7) & (t <= 12)
    even = tm.without_deepest(t, 1 - 0.01 * box, err, 9.5, 5.0)
    assert even == pytest.approx(1.0)  # every exposure inside says the same
    y = np.ones(20)
    y[9] = 0.9
    one = tm.without_deepest(t, y, err, 9.5, 5.0)
    assert one == pytest.approx(0.0, abs=1e-9)
    assert tm.without_deepest(t, 1 + 0.01 * box, err, 9.5, 5.0) is None  # a brightening


def test_flicker_compares_inside_with_outside():
    t = np.arange(30.0)
    box = np.abs(t - 14.5) <= 5
    sign = np.where(t % 2 == 0, 1.0, -1.0)
    assert tm.flicker(t, sign * np.where(box, 3.0, 1.0), 14.5, 10.0) == pytest.approx(3.0)
    assert tm.flicker(t, sign, 14.5, 4.0) is None  # too few exposures inside
    assert tm.flicker_limit(200, 200) == tm.FLICKER
    assert tm.flicker_limit(15, 22) == pytest.approx(math.exp(2.925 * math.sqrt(1 / 15 + 1 / 22)))  # few exposures: more is needed


def test_judge_names_binaries():
    v = tm.judge(clean(depth=0.08, half_depths=(0.08, 0.08), ingress=0.5, ingress_err=None))
    assert any("eclipsing binary" in m for m in v.minor) and any("V-shaped" in m for m in v.minor)
    assert any("eclipsing binary" in a.lower() for a in tm.judge(clean()).alternatives)


def test_event_support():
    events = [Event(1.0, 0.010, 0.002, 9), Event(2.0, 0.009, 0.004, 9), Event(3.0, 0.0, 0.001, 9)]
    p = Periodic(1.0, 1.0, 0.1, 0.010, 8.0, 6.0, 100.0, events)
    assert p.supporting == 1 and p.contradicting == 1


def test_period_grid():
    grid, cut = TransitEngine._period_grid(10.0, 0.1, 0.5)
    assert grid[0] == 10.0 and grid[-1] >= 0.5 and not cut
    assert grid[0] / grid[1] == pytest.approx(1.0025)
    assert TransitEngine._period_grid(0.9, 0.1, 0.5)[0].size == 0
    assert TransitEngine._period_grid(1000.0, 0.02, 0.4)[1]
    assert TransitEngine._box_lengths(np.array([0.05, 0.1, 0.2]), 0.4).tolist() == [0.05, 0.1]


class NoGroups:
    def __init__(self, groups):
        self._groups = groups

    def groups(self, exposures):
        return self._groups


def test_refuses_small_groups_and_stacks(tmp_path):
    def context(groups):
        return AnalysisContext(
            Dataset(1, "d", ""), [], NoGroups(groups), TransitEngine.resolve_params(None), Settings(), None, tmp_path,
            lambda f, m: None, lambda: False,
        )  # fmt: skip

    assert get_engine("transit") is TransitEngine
    with pytest.raises(InsufficientData, match="at least 15"):
        TransitEngine().run(context([]))
    stacks = [Exposure(f"{i}", id=i, jd_utc_mid=float(i), is_stack=True) for i in range(20)]
    with pytest.raises(InsufficientData, match="has 0"):
        TransitEngine().run(context([FrameGroup("G", "G", stacks, None, None)]))


def test_spread_of_a_value():
    v = np.linspace(-1.0, 1.0, 2001)
    even = np.where(np.abs(v) <= 0.5, 1.0, 0.0)  # anywhere in a width of 1: 1 / sqrt(12)
    assert tm.spread(v, even, 0.0) == pytest.approx(1 / math.sqrt(12), rel=0.01)
    assert tm.spread(v, even, 0.5) == pytest.approx(math.sqrt(1 / 12 + 0.25), rel=0.01)  # the best fit lies at one end
    assert tm.spread(np.arange(4.0), np.ones(4), 1.5) is None  # still likely at the ends: not limited
    assert tm.spread(np.arange(4.0), np.zeros(4), 1.5) is None


def test_no_errors_without_a_dip():
    t = np.arange(20.0)
    assert tm.likelihood_errors(t, np.ones(20), np.ones(20), 10.0, 6.0, (10.0, 6.0, 0.0), 1.0) == (None, None, None)


def drifting():
    """Measured brightness of 20 stars on a real night on which the field drifted over the sensor; the first one has a dip that is not real."""
    z = json.loads((Path(__file__).with_name("data") / "drift_night.json").read_text("utf8"))
    return (np.array(z[k], float) for k in ("minutes", "dx", "dy", "brightness"))


def test_a_dip_from_uneven_places_on_the_sensor_is_recognised():
    t, dx, dy, y = drifting()
    uneven = tm.unevenness(t, dx, dy, y)
    assert uneven is not None and 0.008 < uneven.size < 0.02 and uneven.same_place < uneven.size
    ok = np.isfinite(y[0])
    args = t[ok] / 1440, y[0][ok], np.full(ok.sum(), 0.004), 191 / 1440, 1.6 / 24
    assert tm.box_at(args[0], y[:1, ok], np.ones((1, ok.sum())), np.zeros(ok.sum(), int), *args[3:]).depth[0] > 0.035
    depth, err = tm.depth_on_uneven_sensor(*args, dx[ok], dy[ok], uneven)
    assert depth < tm.UNEVEN_LEFT * 0.035 and depth < tm.UNEVEN_SNR * err
    assert tm.unevenness(t, 0 * dx, 0 * dy, y) is None  # a field that stays in place tells nothing


def test_a_dip_at_the_same_places_as_the_normal_brightness_keeps_its_depth():
    t = np.arange(90.0)  # plain numbers: the field goes to and fro, so every place is met inside and outside the dip
    y = 1 + 0.001 * (-1) ** np.arange(90) - 0.02 * (np.abs(t - 45) <= 15)
    depth, err = tm.depth_on_uneven_sensor(t, y, np.full(90, 0.001), 45.0, 30.0, t % 10, 0 * t, tm.Uneven(0.01, 8.0, 0.001))
    assert depth == pytest.approx(0.02, abs=0.001) and depth > 10 * err


def test_uneven_places_lower_the_rating_only_when_they_explain_the_dip():
    assert tm.judge(clean(uneven=(0.0095, 0.0010))).quality == "medium"
    assert tm.judge(clean(uneven=(0.0030, 0.0010))).quality == "low"
    assert tm.judge(clean(uneven=(0.0055, 0.0005))).quality == "medium"  # less deep, but still clear: a weakness only
