"""Formula, decision-rule and refusal checks for the variable-star module. No light curve is simulated:
the numbers below are small hand-worked examples of the arithmetic, not observations."""

import math

import numpy as np
import pytest

from jbvbs.core.errors import InsufficientData
from jbvbs.core.models import Dataset, EngineResult, Exposure, Quality
from jbvbs.core.settings import Settings
from jbvbs.engines.base import AnalysisContext
from jbvbs.engines.common import report_frames
from jbvbs.engines.registry import get_engine
from jbvbs.engines.variable import VariableStarEngine
from jbvbs.imaging.types import SOURCE_DTYPE, FrameGroup, FrameProducts, PhotFlag, PhotometrySet
from jbvbs.photometry import lightcurve
from jbvbs.photometry import variability as var


def test_weighted_chi():
    mean, q = var.weighted_chi(np.array([1.0, 4.0]), np.array([1.0, 2.0]))
    assert mean == pytest.approx((1 + 4 / 4) / (1 + 1 / 4))  # 1.6
    assert q == pytest.approx(math.sqrt(0.6**2 + 1.2**2))


def test_von_neumann_arithmetic():
    ratio, n = var.von_neumann(np.array([1.0, -1.0, 1.0, -1.0]), np.array([True, True, False]))
    assert n == 2 and ratio == pytest.approx(4 / (4 / 3))
    assert math.isnan(var.von_neumann(np.array([1.0, 2.0]), np.array([False]))[0])
    assert var.von_neumann_sigma(10) == pytest.approx(2 * math.sqrt(9 / 120))
    assert var.von_neumann_sigma(1) == math.inf


def test_stetson_j_arithmetic():
    u = np.array([2.0, 2.0, -2.0])
    assert var.stetson_j(u, np.array([True, False])) == pytest.approx(math.sqrt(4 * 3 / 2))
    assert var.stetson_j(u, np.array([True, True])) == pytest.approx(0.0)


def test_pairs_do_not_cross_gaps_or_flips():
    jd = np.array([0.0, 1.0, 2.0, 3.0, 20.0])
    assert var.pair_mask(jd, np.array([0, 0, 1, 1, 1])).tolist() == [True, False, True, False]
    assert var.pair_mask(np.array([1.0]), np.array([0])).size == 0


def statistics(p_excess, p_corr, robust):
    n = len(p_excess)
    blank = [np.ones(n) for _ in range(10)]
    s = var.StarStatistics(np.ones(n, bool), *blank, *[np.ones(n) for _ in range(3)])
    s.p_excess, s.p_corr, s.robust_ratio = np.array(p_excess), np.array(p_corr), np.array(robust)
    return s


def test_decision_needs_excess_and_a_second_reason():
    #                     both     only excess  only smooth  large      just above 0.01/5
    s = statistics([1e-6, 1e-6, 0.5, 1e-6, 0.0021], [1e-5, 0.5, 1e-9, np.nan, 1e-9], [2, 2, 1, 6, 6])
    d = var.decide(s, 0.01)
    assert d.p_limit == pytest.approx(0.002)
    assert d.candidate.tolist() == [True, False, False, True, False]


def test_correlation_severity():
    assert var.Correlation("a", 0.95, float("nan"), 9).severity == 2
    assert var.Correlation("a", -0.5, 1e-4, 9).severity == 2
    assert var.Correlation("a", -0.75, float("nan"), 9).severity == 1
    assert var.Correlation("a", 0.3, 1e-9, 9).severity == 0


def test_spearman_of_ranks():
    c = var.spearman("a", np.array([1, 2, 3, 4, 5, 6.0]), np.array([10, 20, 30, 40, 50, 999.0]))
    assert c.rho == pytest.approx(1.0) and c.n == 6
    assert var.spearman("a", np.ones(6), np.arange(6.0)) is None
    assert var.spearman("a", np.full(6, np.nan), np.arange(6.0)) is None


def test_scatter_within_segments():
    v, e = np.array([1.0, 3.0, 11.0, 13.0, 12.0]), np.ones(5)
    assert var.scatter_within_segments(v, e, np.array([0, 0, 1, 1, 1])) == pytest.approx(math.sqrt(4 / 3))
    assert var.scatter_within_segments(v, e, np.zeros(5)) is None


def test_grade():
    assert var.grade(["x"], [], 50, True, 500) == Quality.LOW
    assert var.grade([], [], 8, True, 40) == Quality.HIGH
    assert var.grade([], ["a", "b"], 8, True, 40) == Quality.MEDIUM
    assert var.grade([], [], 8, False, 40) == Quality.MEDIUM


def test_lightcurve_helpers():
    assert lightcurve.to_list(np.array([1.0, np.nan])) == [1.0, None]
    assert lightcurve.flag_names(0) == "ok"
    assert lightcurve.flag_names(int(PhotFlag.CLOUDY | PhotFlag.BLENDED)) == "blended, cloudy"
    good = np.array([True, True, True, False])
    assert lightcurve.unusual_points(np.array([1.0, 1.0, 6.0, 9.0]), np.ones(4), good, 1.0) == [2]


def unmeasured_set(m=2, n=3):
    """A set in which nothing was measured: every brightness is missing."""
    gap, star, frame = np.full((m, n), np.nan), np.full(m, np.nan), np.full(n, np.nan)
    return PhotometrySet(
        group_key="G1", plane="G", scale=2, filter=None, reference_id=1, exposure_ids=np.arange(1, n + 1),
        jd_utc_mid=np.arange(n) + 2460000.5, bjd_tdb=frame, time_note="note", exptime=frame, airmass=frame, fwhm=frame,
        sky=frame, zero_point=frame, zero_point_err=frame, dx=frame, dy=frame, star_ids=np.arange(m),
        x_ref=np.array([10.0, 20.0]), y_ref=np.array([5.0, 6.0]), ra=star, dec=star, flux=gap, flux_err=gap,
        flags=np.full((m, n), int(PhotFlag.NOT_REGISTERED)), rel_flux=gap, rel_flux_err=gap, comp_weight=np.zeros(m),
        rms=star, expected_rms=star, aperture_px=frame,
    )  # fmt: skip


def test_unmeasured_stars_stay_gaps(tmp_path):
    phot = unmeasured_set()
    blank = np.zeros((1, 1))
    ref = FrameProducts(1, "G", 2, (20, 30), 0.0, 1.0, blank, blank, np.empty(0, SOURCE_DTYPE), 2.0, 0.0, 0.0, 0, 65535.0)
    curve = lightcurve.make_lightcurve(phot, 0, FrameGroup("G1", "G1", [], None, None, 1), None, {1: ref})
    assert curve.rel_flux == [None] * 3 and curve.bjd_tdb == [] and curve.highlighted == []
    assert (curve.x, curve.y) == (20.5, 10.5) and curve.aux["x"] == [20.5, None, None]
    assert curve.comparison_stars == [] and curve.stats["amplitude_5_95"] is None
    tested = var.select_stars(phot, 5.0, 1, 10)
    assert not tested.any()
    assert not var.decide(var.star_statistics(phot, tested, np.zeros(3, int)), 0.01).candidate.any()
    phot.save(tmp_path / "p.npz")
    assert PhotometrySet.load(tmp_path / "p.npz").time_note == "note"


def test_params():
    p = VariableStarEngine.resolve_params({"min_snr": "abc", "max_stars": 10**9, "false_alarm": 0, "min_points": 2})
    assert p == {"min_snr": 20.0, "max_stars": 2000, "false_alarm": 1e-6, "min_points": 8, "search_periods": True}
    assert get_engine("variable_star") is VariableStarEngine


class NoGroups:
    """Stands in for the product store when nothing may be measured."""

    def __init__(self, groups):
        self._groups = groups

    def groups(self, exposures):
        return self._groups


def context(tmp_path, groups):
    return AnalysisContext(
        Dataset(1, "d", ""), [], NoGroups(groups), VariableStarEngine.resolve_params(None), Settings(), None,
        tmp_path, lambda f, m: None, lambda: False,
    )  # fmt: skip


def test_refuses_empty_and_small_groups(tmp_path):
    with pytest.raises(InsufficientData, match="at least 8"):
        VariableStarEngine().run(context(tmp_path, []))
    records = [Exposure(f"{i}", id=i, jd_utc_mid=float(i)) for i in range(7)] + [Exposure("undated", id=9)]
    with pytest.raises(InsufficientData, match="has 7"):
        VariableStarEngine().run(context(tmp_path, [FrameGroup("G1", "G1", records, None, None)]))
    stacks = [Exposure(f"{i}", id=i, jd_utc_mid=float(i), is_stack=True) for i in range(20)]
    with pytest.raises(InsufficientData, match="has 0"):
        VariableStarEngine().run(context(tmp_path, [FrameGroup("G2", "G2", stacks, None, None)]))


def test_image_layer_remarks_are_passed_on(tmp_path):
    ctx = context(tmp_path, [])
    ctx.products.failures, ctx.products.notes = {1: "unreadable"}, {2: ["remark"], 3: ["remark"]}
    group = FrameGroup("G1", "G1", [Exposure(f"{i}.fit", id=i) for i in (1, 2, 3)], None, None)
    result = EngineResult()
    report_frames(ctx, group, result)
    assert ctx.warnings == ["1.fit could not be measured: unreadable"]
    assert result.notes == ["G1: 2 exposures (first: 2.fit): remark"]


def test_changes_that_follow_the_star_width():
    """Arithmetic on plain number series, not light curves."""
    from types import SimpleNamespace

    width = np.array([3, 7, 1, 9, 4, 8, 2, 6, 5, 0, 7.5, 2.5, 4.5, 8.5, 1.5, 6.5])
    other = np.array([1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0.0])
    phot = SimpleNamespace(fwhm=width, rel_flux=np.array([1 + 0.01 * width, 1 + 0.01 * other, np.ones(16)]))
    good = np.ones(16, bool)
    assert [var.follows_star_width(phot, s, good) for s in range(3)] == [True, False, False]
    assert not var.follows_star_width(phot, 0, good & (np.arange(16) < 5))  # too few points to say


def test_averages_of_blocks_show_a_slow_change():
    y = np.tile([0.9, 1.1], 50) + np.repeat([0.0, 0.1], 50)  # by hand: the jumps cancel in blocks of 10, the step stays
    chi, blocks = var.block_chi(y, np.full(100, 0.1), np.zeros(100, int), 10)
    assert blocks == 10 and chi == pytest.approx(np.sqrt(10 * 0.05**2 * 10 / 0.01 / 9))
    assert np.isnan(var.block_chi(y[:40], np.full(40, 0.1), np.zeros(40, int), 10)[0])  # too few blocks
    assert var.block_chi(y, np.full(100, 0.1), np.repeat([0, 1], 50), 20)[1] == 4  # a block never crosses a break; half a block does not count


def test_a_slow_change_hidden_by_scatter_must_pass_both_limits():
    s = statistics([0.03, 0.03, 0.03], [1e-13, 0.01, 1e-13], [1, 1, 1])
    s.p_slow = np.array([1e-9, 1e-9, 0.01])
    d = var.decide(s, 0.01)
    assert d.candidate.tolist() == [True, False, False] == d.smooth.tolist()
