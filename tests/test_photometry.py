"""Arithmetic checks of the photometry formulas. No image, star field or light curve is simulated here:
inputs are hand-worked numbers, coordinates, header values and tiny integer matrices."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from jbvbs.core.errors import InsufficientData
from jbvbs.core.models import Exposure
from jbvbs.core.settings import Settings
from jbvbs.imaging.types import PhotFlag
from jbvbs.photometry import differential as diff
from jbvbs.photometry import measure, period, timing

DATA = Path(__file__).with_name("data")


# ---- noise model --------------------------------------------------------------------------------------
def test_aperture_variance_by_hand():
    # 1000 ADU at 2 e-/ADU -> 500; area 10, sigma 3, 100 sky px -> 10*9*(1 + 0.1) = 99; scintillation 0.01*1000 -> 100
    v = measure.aperture_variance(np.array([1000.0]), 2.0, 10.0, np.array([3.0]), np.array([100]), 0.01)
    assert v[0] == pytest.approx(500 + 99 + 100)


def test_negative_flux_has_no_photon_noise():
    v = measure.aperture_variance(np.array([-50.0]), 1.0, 10.0, np.array([2.0]), np.array([40]), 0.0)
    assert v[0] == pytest.approx(10 * 4 * 1.25)


def test_scintillation_scaling():
    one = measure.scintillation(1000.0, 1.0, 1.0, 0.0)
    assert one == pytest.approx(1.5 * math.sqrt(1e-5))
    assert measure.scintillation(1000.0, 1.0, 100.0, 0.0) == pytest.approx(one / 10)
    assert measure.scintillation(125.0, 1.0, 1.0, 0.0) == pytest.approx(one * 4)  # (1/8)^(-2/3) = 4
    assert measure.scintillation(1000.0, 4.0, 1.0, 8000.0) == pytest.approx(one * 8 / math.e)


def test_telescope_aperture_from_header():
    assert measure.telescope_aperture_mm(Exposure("a", header={"APTDIA": "80"}))[0] == 80
    e = Exposure("a", header={"FOCRATIO": 5.0}, focal_length_mm=400.0)
    assert measure.telescope_aperture_mm(e)[0] == 80
    assert measure.telescope_aperture_mm(Exposure("a", header={"FOCRATIO": "n/a"})) == (None, "")


# ---- gain ----------------------------------------------------------------------------------------------
def test_adu_step():
    assert measure.adu_step(np.array([[16, 32], [48, 160]], dtype=np.float32), False) == 16
    assert measure.adu_step(np.array([[2, 6], [8, 10]], dtype=np.float32), True) == 4  # means of multiples of 4
    assert measure.adu_step(np.array([[1.25, 2.0]], dtype=np.float32), False) is None
    assert measure.adu_step(np.zeros((2, 2), dtype=np.float32), False) is None


def test_effective_gain_scaling_and_green_mean():
    exposures = [Exposure("a", egain=1.0, bayer_pattern="RGGB"), Exposure("b", bayer_pattern="RGGB")]
    gain, notes = measure.effective_gain(exposures, "G", 4, None, None)
    assert gain.tolist() == [0.5, 0.5]  # 1.0 / 4 for the stored scale, x 2 for the mean of two pixels
    assert any("divided by 4" in t for t in notes) and any("median" in t for t in notes)


def test_sky_noise_decides_how_egain_is_read():
    one = [Exposure("a", egain=1.0)]
    assert measure.effective_gain(one, "mono", 4, 0.25, None)[0].tolist() == [0.25]
    assert measure.effective_gain(one, "mono", 4, 1.1, None)[0].tolist() == [1.0]
    assert measure.effective_gain(one, "mono", 4, None, 0.8)[0].tolist() == [1.0]  # 0.8 > 3 x 0.25
    assert measure.effective_gain(one, "mono", 4, None, 0.5)[0].tolist() == [0.25]


def test_effective_gain_fallbacks():
    none = [Exposure("a"), Exposure("b", egain=0.0)]
    assert measure.effective_gain(none, "mono", 1, 0.8, 0.1)[0].tolist() == [0.8, 0.8]
    gain, notes = measure.effective_gain(none, "mono", 1, None, 0.1)
    assert gain.tolist() == [0.1, 0.1] and "too large" in notes[0]
    assert "indicative" in measure.effective_gain(none, "mono", 1, None, None)[1][0]


def test_conflicting_gain_uses_the_smaller():
    gain, notes = measure.effective_gain([Exposure("a", egain=4.0)], "mono", 1, 1.0, None)
    assert gain.tolist() == [1.0] and "disagrees" in notes[1]


def test_photon_transfer_is_a_slope():
    level = np.arange(10, dtype=float)
    assert measure.photon_transfer_gain(level, np.sqrt(level / 2 + 7)) == pytest.approx(2.0)  # variance = S/2 + 7
    assert measure.photon_transfer_gain(level[:9], np.ones(9)) is None
    assert measure.photon_transfer_gain(np.ones(10), np.ones(10)) is None


# ---- geometry, pixels and flags ------------------------------------------------------------------------
def test_inverse_positions():
    shift = np.array([[1, 0, 5], [0, 1, -2], [0, 0, 1]], dtype=float)
    half_turn = np.array([[-1, 0, 100], [0, -1, 60], [0, 0, 1]], dtype=float)
    x, y = measure.inverse_positions(np.stack([shift, half_turn, np.full((3, 3), np.nan)]), np.array([10.0]), np.array([20.0]))
    assert x[0, :2].tolist() == [5, 90] and y[0, :2].tolist() == [22, 40]
    assert np.isnan(x[0, 2]) and np.isnan(y[0, 2])
    assert abs(measure.rotation_deg(half_turn[None])[0]) == pytest.approx(180)


def test_segments_by_gap_and_flip():
    jd = np.array([0.0, 0.01, 0.02, 1.0, 1.01])
    labels, runs, flips = measure.segments(jd, np.array([0.0, np.nan, 180.0, 180.0, 180.0]), 4.0)
    assert labels.tolist() == [0, 0, 1, 2, 2] and (runs, flips) == (2, 1)
    assert measure.segments(np.array([]), np.array([]), 4.0)[1:] == (0, 0)


def test_ring_offsets_and_gather():
    dx, dy = measure.ring_offsets(0.0, 1.0)
    assert sorted(zip(dx.tolist(), dy.tolist(), strict=True)) == [(-1, 0), (0, -1), (0, 0), (0, 1), (1, 0)]
    grid = np.arange(9).reshape(3, 3)
    got = measure.gather(grid, np.array([0.0]), np.array([1.0]), np.array([-1, 0, 1]), np.array([0, 0, 1]), np.nan)
    assert np.isnan(got[0, 0]) and got[0, 1:].tolist() == [3, 7]


def test_clipped_sky_arithmetic():
    row = [1, 2, 3, 2, 1, 2, 3, 2, 1, 2, 3, 2, 1000]  # twelve small integers and one far outlier
    mean, sigma, n = measure.clipped_sky(np.array([row, [np.nan] * 13]))
    assert n.tolist() == [12, 0] and mean[0] == 2
    assert sigma[0] == pytest.approx(math.sqrt(6 / 11))
    assert np.isnan(mean[1]) and np.isnan(sigma[1])


def test_neighbour_counts_fully_inside_the_aperture():
    x, y, f = np.array([0.0, 2.0, 50.0]), np.zeros(3), np.array([100.0, 25.0, 10.0])
    share, nearest = measure.neighbour_light(x, y, f, x, y, f, 3.0, 2.0, 15.0)
    assert share.tolist() == [0.25, 4.0, 0.0]
    assert nearest.tolist() == [2.0, 2.0, np.inf]


def test_bad_frames_need_a_large_and_extreme_excess():
    fwhm = np.array([2.0, 2.0, 2.1, 2.0, 4.0, np.nan])
    zero = np.zeros(6)
    assert measure.bad_frames(fwhm, zero, zero).tolist() == [False] * 4 + [True, False]
    assert not measure.bad_frames(np.full(3, np.nan), zero[:3], zero[:3]).any()


def test_usable_flags():
    flags = np.array([0, PhotFlag.BLENDED, PhotFlag.LOW_SNR, PhotFlag.SATURATED, PhotFlag.CLOUDY | PhotFlag.BLENDED, 0])
    values = np.array([1, 1, 1, 1, 1, np.nan])
    assert diff.usable(flags, values).tolist() == [True, True, True, False, False, False]


# ---- ensemble algebra ----------------------------------------------------------------------------------
def test_leave_one_out_on_integers():
    f = np.array([[2.0, 4.0], [4.0, 4.0], [6.0, 10.0], [9.0, 9.0]])  # arithmetic only; row 3 is outside the ensemble
    var = np.ones_like(f)
    present = np.array([[True, True], [True, True], [True, False], [True, True]])
    ens = diff.leave_one_out(f, var, present, np.array([1.0, 1.0, 2.0, 0.0]))
    assert ens.level[:, 0].tolist() == pytest.approx([16 / 3, 14 / 3, 3, 18 / 4])
    assert ens.err[0, 0] == pytest.approx(math.sqrt(1 + 4) / 3)
    assert ens.err[3, 0] == pytest.approx(math.sqrt(1 + 1 + 4) / 4)
    # second column: the heaviest star is missing, so too little weight or too few stars remain
    assert np.isnan(ens.level[0, 1]) and np.isnan(ens.level[1, 1])
    assert np.isnan(ens.level[3, 1])  # exactly half the weight is not "more than half"


def test_relative_flux_error_propagation():
    ens = diff.Ensemble(np.array([[2.0, 0.0]]), np.array([[0.2, 0.1]]))
    rel, err = diff.relative_flux(np.array([[10.0, 1.0]]), np.array([[0.5, 1.0]]), np.array([5.0]), ens)
    assert rel[0, 0] == 1.0
    assert err[0, 0] == pytest.approx(math.hypot(0.05, 0.1))
    assert np.isnan(rel[0, 1]) and np.isnan(err[0, 1])


def test_weight_cap():
    capped = diff.cap_shares(np.array([100.0] + [1.0] * 9), 0.2)
    assert capped[0] / capped.sum() == pytest.approx(0.2, abs=1e-3)
    assert diff.cap_shares(np.array([5.0, 1.0]), 0.2).tolist() == [5.0, 1.0]


def test_split_halves_are_disjoint():
    a, b = diff.split_halves(np.array([4.0, 3.0, 2.0, 1.0, 0.0]), exclude=1)
    assert a.tolist() == [4, 0, 0, 1, 0] and b.tolist() == [0, 0, 2, 0, 0]


def test_ensemble_refuses_too_few_stars():
    one = np.ones((2, 3))
    with pytest.raises(InsufficientData):
        diff.solve(one, one, one > 0, np.ones(3, bool), np.array([True, True]))


def test_solve_on_a_multiplication_table():
    """Arithmetic identity, not an observation: if F = level x transparency exactly, F / (level x E) is 1."""
    f = np.outer([10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 1.0])
    s = diff.solve(f, f / 100, np.ones((4, 3), bool), np.ones(3, bool), np.array([True, True, True, False]))
    assert s.rel_flux == pytest.approx(np.ones((4, 3)))
    assert s.zero_point.tolist() == pytest.approx([1, 2, 1])
    assert s.weight.tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0])
    # own 1 % and the mean of two (members) or three (star 3) stars with 1 % each
    assert s.rel_flux_err[0, 0] == pytest.approx(0.01 * math.sqrt(1 + 1 / 2))
    assert s.rel_flux_err[3, 0] == pytest.approx(0.01 * math.sqrt(1 + 1 / 3))


def test_measure_frame_shapes_and_unmeasurable_positions():
    """A constant array has no noise and no star: everything must come back as NaN with the right shape."""
    grid = np.full((40, 50), 7, dtype=np.float32)
    x, y = np.array([25.0, 0.0, np.nan, 400.0]), np.array([20.0, 0.0, 3.0, 3.0])
    got = measure.measure_frame(grid, None, x, y, 2.0, 1.0, 0.0, np.full(4, 0.75))
    assert got.flux.shape == got.err.shape == got.flags.shape == (3, 4)
    assert np.isnan(got.flux).all() and np.isnan(got.err).all()
    assert (got.flags[:, 1:] & int(PhotFlag.NEAR_EDGE)).all()
    assert got.radius.tolist() == pytest.approx([2.0, 2.8, 3.8])


def test_running_median_and_mad():
    v = np.array([5.0, 1.0, 3.0, np.nan])
    assert diff.running_median(np.array([3.0, 1.0, 2.0, 4.0]), v, 3)[:3].tolist() == [3, 3, 3]
    assert diff.mad_sigma(np.array([1.0, 2.0, 3.0, 4.0, 100.0])) == pytest.approx(1.4826)
    assert np.isnan(diff.nanmedian(np.array([])))


# ---- time ------------------------------------------------------------------------------------------------
def test_tdb_minus_utc_since_2017():
    # 37 leap seconds + 32.184 s = 69.184 s; TDB-TT stays below 2 ms. A star at the ecliptic pole has almost no
    # light-travel term (the Sun's own distance from the barycentre leaves up to a few seconds).
    jd = np.array([2460000.5])
    bjd = timing.to_bjd_tdb(jd, 270.0, 66.5607, None)
    assert (bjd - jd)[0] * 86400 == pytest.approx(69.184, abs=6)


def test_light_travel_time_changes_sign_with_the_opposite_star():
    jd = np.array([2460000.5])
    a = (timing.to_bjd_tdb(jd, 100.0, 20.0, None) - jd)[0] * 86400
    b = (timing.to_bjd_tdb(jd, 280.0, -20.0, None) - jd)[0] * 86400
    assert (a + b) / 2 == pytest.approx(69.184, abs=0.01)
    assert abs(a - b) / 2 < 510


def test_site_moves_bjd_by_less_than_the_stated_bound():
    jd = np.array([2460000.5, np.nan])
    site = timing.Site(50.0, 10.0, 100.0, "FITS header")
    d = timing.to_bjd_tdb(jd, 100.0, 20.0, site) - timing.to_bjd_tdb(jd, 100.0, 20.0, None)
    assert abs(d[0]) * 86400 <= timing.GEOCENTRE_ERROR_S + 1e-4 and np.isnan(d[1])


def test_missing_position_or_site():
    jd = np.array([2460000.5])
    assert timing.to_bjd_tdb(jd, None, 1.0, None) is None and timing.airmass(jd, 1.0, 1.0, None) is None
    assert "not corrected" in timing.time_note(None, None, None)
    assert "21 ms" in timing.time_note(1.0, 1.0, None)


def test_airmass_values():
    x = timing.airmass_from_altitude(np.array([90.0, 30.0, 0.0, -5.0, np.nan]))
    assert x[0] == pytest.approx(1.0, abs=1e-3) and x[1] == pytest.approx(1.994, abs=2e-3)
    assert np.isnan(x[2:]).all()


def test_site_from_header_before_settings():
    s = Settings(site_lat_deg=1.0, site_lon_deg=2.0)
    e = Exposure("a", site_lat_deg=50.0, site_lon_deg=10.0)
    assert timing.resolve_site([Exposure("b"), e], s).lat_deg == 50.0
    assert timing.resolve_site([Exposure("b", site_lat_deg=0.0, site_lon_deg=0.0)], s).source == "application settings"
    assert timing.resolve_site([], None) is None
    assert timing.observer_site([e], s).source == "application settings"  # planning is for the user, not for whoever took the exposure
    assert timing.observer_site([e], None).lat_deg == 50.0 and timing.observer_site([], None) is None


# ---- periods ---------------------------------------------------------------------------------------------
def test_phase_fold():
    got = period.phase_fold(np.array([10.0, 11.0, 12.5, 9.0, np.nan]), 2.0, 10.0)
    assert got[:4].tolist() == [0, 0.5, 0.25, 0.5] and np.isnan(got[4])
    with pytest.raises(ValueError):
        period.phase_fold(np.array([1.0]), 0.0, 0.0)


def test_frequency_limits_follow_baseline_and_cadence():
    low, high, step = period.frequency_limits(np.arange(11.0))
    assert (low, high, step) == pytest.approx((0.1, 0.5, 1 / 80))
    assert period.frequency_limits(np.array([1.0, 1.0, 1.0])) is None
    assert period.frequency_limits(np.array([0.0, 1.0, 2.0])) is None  # one resolvable frequency at most


def test_refined_grid_is_finer_than_the_quoted_error():
    low, high, step = period.frequency_limits(np.arange(201.0))
    grid = period.refined_grid(0.1, step, low, high)
    sigma = math.sqrt(6 / 200) / (math.pi * 200 * 10)  # Montgomery & O'Donoghue, 200 points at S/N 10
    assert step / 2 > 10 * sigma > 10 * np.diff(grid).max()
    assert grid[0] == pytest.approx(0.1 - step) and grid[-1] == pytest.approx(0.1 + step)
    assert period.refined_grid(low, step, low, high)[0] == low


def test_cycle_coverage():
    cycles, share = period.cycle_coverage(np.array([0.0, 0.1, 0.2, 1.0, 1.1, 1.2, 2.5]), 1.0, 0.0)
    assert cycles == 2 and share == pytest.approx(0.4)


def test_period_refuses_few_points():
    t = np.arange(5.0)
    r = period.search_period(t, t, np.ones(5), 0.01)
    assert not r.searched and "at least 20" in r.note
    assert period.as_lightcurve_period(r, 0.0, "JD (UTC)") is None


def test_a_peak_that_always_stops_at_one_value_is_cut_off():
    # Measured peaks of a real night: the brightest star stops at 131 000, although the file allows 154 000.
    peaks = np.array(json.loads((DATA / "wasp18_peaks.json").read_text("utf8"))["peaks"], float)
    assert measure.ceiling(peaks) == pytest.approx(131400, rel=0.01)
    assert measure.ceiling(peaks[1:]) is None  # without it nothing is cut off
    assert measure.ceiling(peaks[:, :15]) is None  # too few exposures to tell
    assert measure.ceiling(peaks[:5]) is None  # too few stars to compare with
