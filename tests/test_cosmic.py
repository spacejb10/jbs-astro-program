"""Arithmetic, index mapping and decision logic. The pixel detector itself awaits real exposures: no test here
gives it an image with something to find."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from jbvbs.core.errors import InsufficientData
from jbvbs.core.models import EngineResult, Exposure, Quality
from jbvbs.engines import cosmic
from jbvbs.engines.cosmic import fragment_reach, join_fragments
from jbvbs.imaging import detector as det
from jbvbs.imaging.types import SOURCE_DTYPE, FrameProducts


def products(**kw):
    base = dict(
        exposure_id=1, plane="mono", scale=1, shape=(64, 128), bkg_median=100.0, bkg_rms=5.0,
        bkg_mesh=np.full((4, 4), 100.0), rms_mesh=np.full((4, 4), 5.0), sources=np.empty(0, SOURCE_DTYPE),
        fwhm_px=3.0, ellipticity=0.1, theta=math.nan, n_saturated_px=0, saturation_adu=math.inf,
    )  # fmt: skip
    return FrameProducts(**{**base, **kw})


# ---- probabilities and units --------------------------------------------------------------------------
def test_noise_threshold_matches_the_normal_table():
    # Q(4) = 3.1671e-5, four directions
    assert det.noise_tail(4.0) == pytest.approx(4 * 3.1671e-5, rel=1e-4)
    assert det.threshold_for(1 / (4 * 3.1671e-5), 1.0) == pytest.approx(4.0, abs=1e-4)
    assert det.threshold_for(26e6 * 100, 1.0) > det.threshold_for(26e6, 1.0) > 5


def test_repeats_needed_by_hand():
    # Two frames, chance 0.1 each: one or more 0.19, both 0.01
    assert det.repeats_needed(2, 0.1, 1, 0.2) == 1
    assert det.repeats_needed(2, 0.1, 1, 0.05) == 2
    assert det.repeats_needed(2, 0.1, 100, 0.05) is None  # 100 x 0.01 expected


def test_sensor_area_and_muons():
    # 6248 x 4176 pixels of 3.76 um: 2.3492 cm x 1.5702 cm
    area = cosmic.sensor_area_cm2(6248, 4176, 3.76)
    assert area == pytest.approx(2.349248 * 1.570176, rel=1e-6)
    assert cosmic.expected_muons(area, 120) == pytest.approx(2 * area)


def test_electrons_use_the_native_gain():
    e = Exposure(path="a.fit", egain=0.8)
    assert det.raw_gain(e, products(adu_step=1)) == 0.8
    gain = det.raw_gain(e, products(adu_step=16))
    assert gain == pytest.approx(0.05)
    assert cosmic.to_electrons(1000.0, gain) == pytest.approx(50.0)
    assert "divided by 16" in det.gain_note(e, products(adu_step=16))
    assert det.raw_gain(Exposure(path="b.fit"), products()) is None
    assert cosmic.to_electrons(1000.0, None) is None


def test_rate_check():
    assert not cosmic.rate_too_high(0, 1.0)
    assert not cosmic.rate_too_high(12, 1.0)  # ten are allowed, twelve is within chance
    assert cosmic.rate_too_high(40, 1.0)


# ---- index mapping -------------------------------------------------------------------------------------------
def test_second_largest_every_order():
    from itertools import permutations

    v = np.array(list(permutations([1.0, 2.0, 3.0, 4.0])))
    assert (det.second_largest(v) == 3).all()


def test_colour_cell_numbering():
    y, x = np.array([0, 0, 1, 1, 2]), np.array([0, 1, 0, 1, 3])
    assert det.phase_of(y, x, True).tolist() == [0, 1, 2, 3, 1]
    assert det.phase_of(y, x, False).tolist() == [0] * 5
    groups = det.window_groups(True)
    assert [len(g) for g in groups] == [24, 30, 30, 36]
    assert sorted(np.concatenate(groups).tolist()) == [i for i in range(121) if i != 60]


def test_window_keeps_colours_apart():
    # Each pixel holds the number of its place in the colour cell, so any mixing would leave a remainder.
    y, x = np.mgrid[0:14, 0:14]
    raw = (det.phase_of(y, x, True) * 1000).astype(np.uint16)
    at = np.array([5, 5, 6, 6])
    centre, pairs, levels, spread = det.contrast(raw, at, np.array([5, 6, 5, 6]), True, scatter=True)
    assert not centre.any() and not pairs.any() and not spread.any()
    assert levels[0].tolist() == [3000, 2000, 1000, 0]  # diagonal cell: row, column, diagonal neighbours


def test_unsigned_values_do_not_wrap():
    raw = np.arange(14 * 14, dtype=np.uint16).reshape(14, 14)
    centre, pairs, levels, _ = det.contrast(raw, np.array([6]), np.array([6]), False)
    assert centre[0] == 0 and not pairs.any() and levels[0, 0] == 6 * 14 + 6


@pytest.mark.parametrize("bayer", [False, True])
def test_mesh_interpolation_places_colours(bayer):
    raw = np.zeros((130, 200), np.uint16)
    sky = det.SkyMesh(raw, bayer)
    assert np.isnan(sky.sigma).all() and sky.flat.all()
    values = np.zeros_like(sky.level) + np.arange(len(sky.level))[:, None, None]
    y, x = np.mgrid[0:130, 0:200]
    np.testing.assert_array_equal(sky.strip(values, 6, 77), det.phase_of(y, x, bayer)[6:77])
    # A ramp along x must come back at the block centres
    ramp = np.zeros_like(sky.level) + sky.xs + 31.5
    row = sky.strip(ramp, 0, 1)[0]
    np.testing.assert_allclose(row[32:160], np.arange(32, 160), atol=1e-3)


def test_block_starts_cover_the_edge():
    assert det.block_starts(128).tolist() == [0, 64]
    assert det.block_starts(150).tolist() == [0, 64, 86]
    assert (det.block_starts(4177) % 2 == 0).all() and det.block_starts(4177)[-1] + 64 >= 4176


def test_block_stats_by_hand():
    middle, rms = det.block_stats(np.array([[1, 2, 3, 4, 5], [7, 7, 7, 7, 7]], np.float32))
    assert middle.tolist() == [3, 7]
    assert rms[0] == pytest.approx(math.sqrt(2)) and rms[1] == 0


def test_sharpness_formula():
    limits = np.full((1, 4), 0.5)
    one = np.ones(1)
    s = det.sharpness(np.array([100.0]), np.zeros((1, 4)), limits, one, np.ones((1, 4)))
    noise = math.sqrt(0.25 * (1 + math.pi / 48) + 0.5 + math.pi / 60)
    assert s[0] == pytest.approx(50 / noise, rel=1e-6)
    # Neighbours at 40 % where the sharpest star shows 50 %: too close to call, whatever the significance
    assert det.sharpness(np.array([1e4]), np.full((1, 4), 4e3), limits, one, np.ones((1, 4)))[0] == -np.inf
    assert det.sharpness(np.array([1e4]), np.zeros((1, 4)), limits * np.nan, one, np.ones((1, 4)))[0] == -np.inf


def test_limits_that_cannot_work_are_refused():
    assert det.usable_limits(np.full((4, 4), 0.3))
    assert not det.usable_limits(np.full((4, 4), 0.05))  # stars as sharp as hits
    assert not det.usable_limits(np.full((1, 4), np.nan))


@pytest.mark.parametrize("bayer,egain", [(None, 1.0), ("RGGB", None)])
def test_uniform_frame_is_not_tested_and_survives_the_cache(monkeypatch, bayer, egain):
    """A frame without any noise offers nothing to test against; also covers strips, shapes and (un)packing."""
    e = Exposure(path="a.fit", width=140, height=300, bayer_pattern=bayer, egain=egain)
    monkeypatch.setattr(det, "read_raw", lambda _: np.zeros((300, 140), np.uint16))
    f = det.examine_frame(e, products(scale=2 if bayer else 1), np.full((4 if bayer else 1, 4), 0.5))
    assert f.n_tested == 0 and len(f.bright) == 0 and len(f.dark) == 0
    assert f.row_profile.shape == (300,) and f.col_profile.shape == (140,)
    g = det.unpack({k: np.asarray(v) for k, v in det.pack(f).items()})
    assert g.flat_box == f.flat_box and g.n_minimum == 300 * 140 and math.isnan(g.sky_sigma)


# ---- joining pixels ----------------------------------------------------------------------------------------------
def pixel_list(rows, width):
    out = np.zeros(len(rows), det.PIXEL_DTYPE)
    for i, (x, y, snr, excess) in enumerate(sorted(rows, key=lambda r: (r[1], r[0]))):
        out[i] = (y * width + x, snr, excess, 3.0, excess)
    return out


def test_connect_is_eight_connected():
    index = np.array([12, 23, 34, 37])  # width 10: (2,1) (3,2) (4,3) on a diagonal, (7,3) apart
    label = det.connect(index, 10)
    assert label[0] == label[1] == label[2] != label[3]
    assert det.connect(np.array([12, 21]), 10).tolist() == [0, 0]  # the other diagonal
    assert len(det.connect(np.empty(0, np.uint32), 10)) == 0
    assert det.connect(np.array([1050, 1053, 1057]), 100).tolist() == [0, 1, 2]
    assert det.connect(np.array([1050, 1053, 1057]), 100, 3.7).tolist() == [0, 0, 1]


def test_join_pixels_bookkeeping():
    # Three touching pixels, one of them strong; a lone weak pixel that must go; a lone strong one
    px = pixel_list([(5, 5, 5, 10), (6, 6, 9, 40), (7, 6, 4, 20), (15, 5, 5, 99), (12, 9, 8, 30)], 20)
    ev = cosmic.join_pixels(px, 20, 7.0)
    assert len(ev) == 2 and sorted(ev.npix.tolist()) == [1, 3]
    i = int(np.argmax(ev.npix))
    assert ev.box[i].tolist() == [5, 5, 7, 6] and ev.total[i] == 70 and ev.snr[i] == 9
    assert ev.pixels["index"][ev.peak[i]] == 6 * 20 + 6
    assert ev.total_err[i] == pytest.approx(math.sqrt(27))
    assert len(ev.pixels_of(i)) == 3
    assert len(cosmic.join_pixels(px[:0], 20, 7.0)) == 0
    assert len(cosmic.join_pixels(px, 20, 99.0)) == 0


# ---- shapes from explicit coordinates -------------------------------------------------------------------------------
def test_shapes():
    line = cosmic.describe_shape(np.arange(10), np.full(10, 3))
    assert (line.length, line.width, line.kind) == (pytest.approx(10), pytest.approx(1), "track")
    assert line.elongation == pytest.approx(10) and line.angle_deg % 180 == pytest.approx(0, abs=1e-6)
    diagonal = cosmic.describe_shape(np.arange(5), np.arange(5))
    assert diagonal.length == pytest.approx(4 * math.sqrt(2) + 1) and diagonal.angle_deg == pytest.approx(45)
    one = cosmic.describe_shape(np.array([4]), np.array([7]))
    assert (one.length, one.elongation, one.kind) == (1, 1, "spot")
    corner = cosmic.describe_shape(np.array([0, 1, 2, 3, 4, 5, 5, 5, 5, 5]), np.array([0, 0, 0, 0, 0, 0, 1, 2, 3, 4]))
    assert corner.kind == "worm" and corner.bend > 1
    y, x = np.mgrid[0:5, 0:5]
    assert cosmic.describe_shape(x.ravel(), y.ravel()).kind == "blob"


def test_distance_to_a_segment():
    seg = np.array([[0.0, 0.0, 10.0, 0.0, 2.0]])
    near = cosmic.near_segments(np.array([5.0, 5.0, 13.0]), np.array([1.9, 2.1, 0.0]), seg)
    assert near.tolist() == [True, False, False]
    assert not cosmic.near_segments(np.array([1.0]), np.array([1.0]), np.empty((0, 5))).any()


# ---- decisions ----------------------------------------------------------------------------------------------------------
def decide(n_other=10, repeats=0, flux=0.0, moved=True, sky=0, needed=2, streak=False, length=2.0):
    a = np.array
    return cosmic.classify(n_other, a([repeats]), a([flux]), moved, a([sky]), needed, a([streak]), a([length]))[0]


def test_decision_table():
    assert decide() == cosmic.HIT
    assert decide(repeats=9, flux=1.0) == cosmic.HOT
    assert decide(repeats=5, flux=1.0) == cosmic.HOT
    assert decide(repeats=3, flux=1.0) == cosmic.UNSTABLE
    assert decide(repeats=9, flux=0.2) == cosmic.HIT  # a track that crosses a hot pixel
    assert decide(repeats=9, flux=1.0, moved=False) == cosmic.FIXED
    assert decide(sky=2) == cosmic.STAR and decide(sky=1) == cosmic.HIT
    assert decide(sky=5, needed=None) == cosmic.HIT
    assert decide(streak=True) == decide(length=500.0) == cosmic.TRAIL
    assert decide(n_other=0, needed=None) == cosmic.UNVERIFIED


def test_grading_never_exceeds_the_evidence():
    def q(n_other, npix=3, snr=20.0, sky=True, gain=True, many=False):
        return cosmic.grade(n_other, sky, npix, snr, 7.0, gain, many)[0]

    assert q(0) == Quality.LOW  # a single exposure can never do better
    assert q(3) == Quality.LOW and q(4) == Quality.MEDIUM and q(10) == Quality.HIGH
    assert q(10, sky=False) == Quality.LOW
    assert q(10, gain=False) == q(10, many=True) == q(10, snr=8.0) == Quality.MEDIUM
    assert q(10, npix=1) == Quality.LOW and q(20, npix=1) == Quality.MEDIUM
    assert q(20, npix=1, many=True) == Quality.LOW


def test_field_shift_in_raw_pixels():
    def at(dx):
        return products(scale=2, transform=np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1.0]]))

    assert cosmic.field_shift_px({1: at(0.0), 2: at(-3.0), 3: products()}) == pytest.approx(6.0)
    assert cosmic.field_shift_px({1: at(0.0)}) == 0.0


def test_stacks_alone_are_refused():
    ctx = SimpleNamespace(exposures=[Exposure(path="s.fit", is_stack=True)], params={})
    with pytest.raises(InsufficientData):
        cosmic.CosmicRayEngine().run(ctx)


def test_a_pixel_raised_elsewhere_is_said_so_and_never_rated_high():
    quality, reasons = cosmic.grade(299, True, 3, 20.0, 7.0, True, False, repeats=1)
    assert quality == Quality.MEDIUM and "also raised in 1 of the 299 other frames" in reasons[0]
    quality, reasons = cosmic.grade(299, True, 3, 20.0, 7.0, True, False)
    assert quality == Quality.HIGH and "was normal in the 299 other frames" in reasons[0]


def test_pieces_of_one_path_are_one_particle():
    x, y = np.array([100, 130, 160, 900]), np.array([100, 100, 100, 100])
    a, b, c, d = join_fragments(x, y, 50.0)
    assert a == b == c != d  # the ends are 60 px apart but linked through the middle one
    assert len(set(join_fragments(x, y, 20.0))) == 4
    assert list(join_fragments(x[:1], y[:1], 50.0)) == [0]


def test_reach_shrinks_when_events_are_dense():
    assert fragment_reach([1, 1, 0], 10**6) == fragment_reach([4] * 50, 8_294_400) == 50.0
    reach = fragment_reach([100], 1_000_000)  # 4950 pairs
    assert 4950 * math.pi * reach**2 / 1_000_000 == pytest.approx(1.0)


def test_result_table_runs_from_most_pixels_to_fewest():
    rows = [{"pixels": n, "sharpness_sigma": s} for n, s in ((3, 40.0), (15, 9.0), (1, 60.0), (3, 50.0))]
    out = EngineResult()
    cosmic.CosmicRayEngine._table(out, cosmic._Tally(rows=rows))
    assert [(r["pixels"], r["sharpness_sigma"]) for r in out.tables["events"]] == [(15, 9.0), (3, 50.0), (3, 40.0), (1, 60.0)]


# ---- stars that fill the pixels ------------------------------------------------------------------------------------
def test_an_event_on_a_saturated_star_is_a_star_with_or_without_other_frames():
    a = np.array
    for n_other in (0, 10):
        got = cosmic.classify(n_other, a([0, 0]), a([0.0, 0.0]), True, a([0, 0]), None, a([False, False]), a([2.0, 2.0]), a([True, False]))
        assert got.tolist() == [cosmic.STAR, cosmic.HIT if n_other else cosmic.UNVERIFIED]


def test_what_lies_inside_the_circles_of_saturated_stars():
    discs = np.array([[10.0, 10.0, 3.0], [50.0, 10.0, 12.0]])
    x, y = np.array([13, 14, 61, 63, 30]), np.array([10, 10, 10, 10, 10])
    assert det.in_discs(x, y, discs).tolist() == [True, False, True, False, False]
    assert not det.in_discs(x, y, np.empty((0, 3))).any()


def test_without_a_saturation_level_there_are_no_saturated_stars():
    raw = np.zeros((40, 40), np.uint16)
    assert det.saturated_stars(raw, math.inf, 3.0, False).shape == (0, 3)
    assert det.saturated_stars(raw, 100.0, 3.0, False).shape == (0, 3)


def test_the_edge_of_a_large_star_is_compared_with_its_whole_size():
    """The star list holds the centre only. The clipped core of a very bright star is far wider than the search radius,
    so an event at its edge used to have no partner in any other frame."""
    star = np.zeros(1, SOURCE_DTYPE)
    star["x"], star["y"], star["flux"], star["peak"], star["snr"], star["fwhm"] = 60, 30, 1e6, 1e4, 1000, 12
    star["a"] = star["b"] = 6
    both = [Exposure(path=f"{i}.fit", id=i) for i in (1, 2, 3, 4)]
    group = SimpleNamespace(exposures=both)

    def counted(clipped, x):
        star["saturated"] = clipped
        sky = cosmic.SkyIndex(group, {i: products(exposure_id=i, sources=star.copy(), transform=np.eye(3)) for i in (1, 2, 3, 4)})
        return sky.count(1, np.array([x]), np.array([30.0]))[0][0]

    assert counted(True, 60.0) == counted(False, 60.0) == 3
    assert counted(False, 72.0) == 0
    assert counted(True, 72.0) == 3  # at the edge of the core
    assert counted(True, 90.0) == 0  # a hit elsewhere
