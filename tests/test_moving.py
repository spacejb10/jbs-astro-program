"""Arithmetic, conversions and decision rules of the moving-object module. The numbers are hand-worked examples of the
formulas; nothing is linked or detected here."""

import math

import numpy as np
import pytest
from astropy.wcs import WCS
from scipy.stats import poisson

from jbvbs.core.errors import InsufficientData
from jbvbs.core.models import Candidate, Dataset, Exposure, Quality
from jbvbs.core.settings import Settings
from jbvbs.engines import moving as mov
from jbvbs.engines.base import AnalysisContext
from jbvbs.engines.registry import get_engine
from jbvbs.imaging import residuals as res
from jbvbs.imaging.types import SOURCE_DTYPE, FrameGroup, FrameProducts


def test_fit_through_three_points():
    m = mov.fit_motion([0, 10, 20], [100, 105, 110], [50, 48, 46], [0.5, 0.5, 0.5])
    assert (m.vx, m.vy) == pytest.approx((0.5, -0.2)) and m.chi2 == pytest.approx(0) and m.rms == pytest.approx(0)
    assert m.at(30) == pytest.approx((115, 44))
    assert m.pos_err == pytest.approx(0.5 / math.sqrt(3))
    assert m.v_err == pytest.approx(0.5 / math.sqrt(200))  # sum of (t - 10)^2 is 200
    assert m.error_at(10) == pytest.approx(m.pos_err)
    assert m.error_at(30) == pytest.approx(math.hypot(m.pos_err, 20 * m.v_err))


def test_fit_residuals():
    m = mov.fit_motion([0, 1, 2], [0, 3, 0], [0, 0, 0], [1, 1, 1])  # mean 1, residuals -1, 2, -1
    assert m.vx == pytest.approx(0) and m.chi2 == pytest.approx(6) and m.rms == pytest.approx(math.sqrt(2))
    with pytest.raises(ValueError):
        mov.fit_motion([5, 5], [0, 1], [0, 1], [1, 1])


def test_chance_tracks():
    mu = 0.01
    assert mov.chance_tracks(1000, mu, 2) == 1000
    assert mov.chance_tracks(1000, mu, 3) == pytest.approx(1000 * (1 - math.exp(-mu)))
    assert mov.chance_tracks(1000, mu, 4) == pytest.approx(1000 * poisson.sf(1, mu))
    assert mov.required_detections(1000, mu, 4, 0.1, 50) == 4  # 0.05 expected
    assert mov.required_detections(1000, mu, 4, 0.01, 50) == 5
    assert mov.required_detections(10**6, 5.0, 4, 0.01, 10) == 11  # impossible: more than there are frames


def test_pair_steps():
    assert mov.pair_steps(2) == [1] and mov.pair_steps(14) == [1, 2, 3, 5, 8, 13]


def test_rounding_carries_over():
    assert mov.calendar(2451544.5) == "2000 01 01.00000"
    assert mov.calendar(2451909.499999) == "2000 12 31.00000"  # 0.09 s before midnight rounds up to it


def test_sessions_split_at_gaps():
    parts = mov.split_sessions(np.array([0.0, 0.1, 1.0, 1.1]), 4.0)
    assert [p.tolist() for p in parts] == [[0, 1], [2, 3]]
    assert mov.split_sessions(np.array([]), 4.0) == []


def checks(**changes):
    base = dict(n=8, need=4, chance_fit=0.5, path_px=30.0, fwhm=3.0, sensor_path_px=25.0, expected=8, found_expected=8,
                flux_spread=0.1, flux_noise=0.1, width_ratio=1.0, width_expected=1.0, both_sides_of_flip=False,
                has_master=True)  # fmt: skip
    return mov.Checks(**{**base, **changes})


@pytest.mark.parametrize(
    ("changes", "quality"),
    [
        ({}, Quality.HIGH),
        ({"n": 5}, Quality.MEDIUM),
        ({"found_expected": 5}, Quality.MEDIUM),
        ({"found_expected": 3}, Quality.LOW),
        ({"chance_fit": 1e-4}, Quality.MEDIUM),
        ({"chance_fit": 1e-8}, Quality.LOW),
        ({"sensor_path_px": 1.0}, Quality.MEDIUM),
        ({"width_ratio": 3.0}, Quality.MEDIUM),
        ({"width_ratio": 3.0, "width_expected": 3.0}, Quality.HIGH),  # smeared by its own motion
        ({"n": 5, "has_master": False, "path_px": 5.0}, Quality.LOW),
        ({"expected": 0, "found_expected": 0}, Quality.HIGH),
    ],
)
def test_grades(changes, quality):
    assert mov.grade(checks(**changes))[0] == quality


def test_sensor_fixed():
    assert mov.is_sensor_fixed(checks(sensor_path_px=0.5))
    assert not mov.is_sensor_fixed(checks())
    assert not mov.is_sensor_fixed(checks(sensor_path_px=0.5, path_px=1.0))
    # numbers of a false track in the public HAT-P-32 exposures: blurred, so not at quite the same place every time
    assert mov.is_sensor_fixed(checks(sensor_path_px=2.4, path_px=83.7))
    assert not mov.is_sensor_fixed(checks(sensor_path_px=2.4, path_px=20.0))
    assert not mov.is_sensor_fixed(checks(sensor_path_px=6.0, path_px=300.0))


def test_smudges_are_told_from_comets():
    """The numbers are those of false tracks in the public HAT-P-32 exposures of MicroObservatory."""
    assert mov.is_smudge(checks(n=4, width_ratio=4.0, expected=5, found_expected=4))
    assert mov.is_smudge(checks(n=5, width_ratio=4.39, expected=39, found_expected=4))
    assert mov.is_smudge(checks(n=7, width_ratio=4.39, expected=39, found_expected=5))
    assert not mov.is_smudge(checks(n=5))  # as narrow as a star
    assert not mov.is_smudge(checks(n=8, width_ratio=4.0))  # wide, but always there: a comet
    assert not mov.is_smudge(checks(n=5, width_ratio=3.0, width_expected=3.0))  # smeared by its own motion


def test_one_stray_detection_does_not_hide_a_sensor_defect():
    spot = np.array([[329.6, 144.6], [328.2, 144.3], [328.8, 145.5], [328.4, 144.6]])
    stray = np.vstack([[376.0, 99.0], spot])
    assert mov.sensor_extent(stray) < 2.0 < np.hypot(*np.ptp(stray, axis=0))
    walk = np.column_stack([np.arange(6) * 5.0, np.zeros(6)])
    assert mov.sensor_extent(walk) >= 20


def test_optics_scale():
    e = Exposure("a", focal_length_mm=206.264806, pixel_size_um=1.0)
    assert res.optics_scale(e) == pytest.approx(1.0)
    assert res.optics_scale(Exposure("a")) is None


def test_bearing():
    assert res.bearing(10, 0, 10, 1) == pytest.approx(0)  # north
    assert res.bearing(10, 0, 11, 0) == pytest.approx(90)  # larger RA is east
    assert res.bearing(359.5, 0, 0.5, 0) == pytest.approx(90)  # across RA 0
    assert res.bearing(10, 1, 10, 0) == pytest.approx(180)


def frame_products(scale=1, transform=None):
    blank = np.zeros((1, 1))
    return FrameProducts(1, "mono", scale, (100, 100), 0.0, 1.0, blank, blank, np.empty(0, SOURCE_DTYPE), 3.0, 0.0, 0.0, 0,
                         65535.0, transform=transform)  # fmt: skip


class OneSolution:
    def __init__(self, wcs):
        self.wcs = wcs

    def sky(self, exposure):
        return self.wcs if exposure.has_wcs or exposure.solution else None


def test_sky_map_with_explicit_matrix():
    # 3.6 arcsec per raw pixel, north towards row 0 (up), east to the left: the usual view of the sky.
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [150.0, 0.0], [51.0, 51.0]  # crpix counts from 1, so this is pixel (50, 50)
    w.wcs.cd = [[-0.001, 0.0], [0.0, -0.001]]
    e = Exposure("a.fit", id=1, has_wcs=True)
    sky = res.SkyMap(OneSolution(w), [e], {1: frame_products()}, 1)
    assert sky.arcsec_per_px == pytest.approx(3.6) and sky.source == "a.fit"
    ra, dec = sky.radec(50, 50)
    assert (ra[0], dec[0]) == pytest.approx((150.0, 0.0))
    ra, dec = sky.radec(50, 40)  # ten rows up
    assert dec[0] == pytest.approx(0.01, rel=1e-6)
    assert sky.position_angle(50, 50, 50, 40) == pytest.approx(0, abs=1e-6)
    assert sky.position_angle(50, 50, 40, 50) == pytest.approx(90, abs=1e-3)
    # Binned green plane: analysis px (24.75, 24.75) is raw px (50, 50), and pixels are twice as large.
    sky = res.SkyMap(OneSolution(w), [e], {1: frame_products(2)}, 1)
    assert sky.arcsec_per_px == pytest.approx(7.2)
    assert sky.radec(24.75, 24.75)[0][0] == pytest.approx(150.0)


def test_sky_map_goes_through_the_transform():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [150.0, 0.0], [51.0, 51.0]
    w.wcs.cd = [[-0.001, 0.0], [0.0, 0.001]]
    shift = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])  # frame -> reference
    frames = {1: frame_products(transform=np.eye(3)), 2: frame_products(transform=shift)}
    exposures = [Exposure("ref", id=1), Exposure("solved", id=2, has_wcs=True)]
    sky = res.SkyMap(OneSolution(w), exposures, frames, 1)
    assert sky.source == "solved"
    assert sky.radec(55, 47)[0][0] == pytest.approx(150.0)  # reference (55, 47) is pixel (50, 50) of the solved frame
    # A solution made by this application counts as well as one in the header.
    exposures[1] = Exposure("solved here", id=2, solution={"cards": {}})
    assert res.SkyMap(OneSolution(w), exposures, frames, 1).source == "solved here"


def test_sky_map_without_solution():
    e = Exposure("a", id=1, focal_length_mm=206.264806, pixel_size_um=2.0)
    sky = res.SkyMap(OneSolution(None), [e], {1: frame_products(2)}, 1)
    assert sky.arcsec_per_px == pytest.approx(4.0)
    assert np.isnan(sky.radec(1, 1)[0]).all() and sky.position_angle(0, 0, 1, 1) is None


def test_chance_partners_grow_with_density():
    assert res.chance_partners(10, 1e6, 1.0) == 2
    assert res.chance_partners(100_000, 1e6, 1.0) > 2


class Groups:
    failures: dict = {}
    notes: dict = {}

    def __init__(self, groups):
        self._groups = groups

    def groups(self, exposures):
        return self._groups


def test_refuses_small_undated_and_stacked_groups(tmp_path):
    def run(exposures):
        group = FrameGroup("G", "G", exposures, None, None)
        ctx = AnalysisContext(
            Dataset(1, "d", ""), exposures, Groups([group]), mov.MovingObjectEngine.resolve_params(None), Settings(), None,
            tmp_path, lambda f, m: None, lambda: False,
        )  # fmt: skip
        return mov.MovingObjectEngine().run(ctx)

    with pytest.raises(InsufficientData, match="has 3"):
        run([Exposure(str(i), id=i, jd_utc_mid=float(i)) for i in range(3)] + [Exposure("undated", id=9)])
    with pytest.raises(InsufficientData, match="has 0"):
        run([Exposure(str(i), id=i, jd_utc_mid=float(i), is_stack=True) for i in range(9)])
    assert get_engine("moving_object") is mov.MovingObjectEngine


def test_empty_detections():
    e = [Exposure(str(i), id=i) for i in (1, 2, 3)]
    frames = {i: frame_products(transform=np.eye(3)) for i in (1, 2, 3)}
    factors = res.flux_factors(e, frames, e[0])
    assert [f.value for f in factors.values()] == [1, 1, 1] and math.isnan(factors[2].rel_err)
    for known in (None, res.KnownSky(np.empty(0, SOURCE_DTYPE), np.ones((100, 100), bool), 3)):
        left = res.leftovers(e, frames, factors, known, 7.0)
        assert left is not None and len(left.x) == 0 and set(left.removed.values()) == {0}
    assert res.leftovers(e[:2], frames, factors, None, 7.0) is None
    none = np.zeros(0)
    points = mov.Points(np.arange(5.0), [np.zeros(0, int)] * 5, none, none, none)
    link = mov.Linker(points, 0.1, 10.0, 3.0, 1e4, lambda: None)
    assert link.search(4, 0.01) == [] and link.stats.need == 4
    assert math.isnan(res.limiting_flux(frames[1], 1.0, 10.0))


def test_light_of_the_combined_image_explains_a_detection():
    """Plain arithmetic on a constant array: the light inside a circle is its area times the level."""
    level = 2.0
    known = res.KnownSky(np.empty(0, SOURCE_DTYPE), np.ones((60, 60), bool), 3, np.full((60, 60), level, np.float32))
    light = math.pi * 6.0**2 * level  # radius 1.5 x 4
    at = (np.full(4, 30.0), np.full(4, 30.0))
    flux = light * np.array([1.0, 1.9, 2.1, 50.0])
    small, large = np.full(4, 0.01 * light), np.full(4, 0.5 * light)
    assert known.shines(*at, flux, small, 4.0).tolist() == [True, True, False, False]
    assert known.shines(*at, flux, large, 4.0).tolist() == [True, True, True, False]  # 1.1 left is only 2 sigma
    known.image = None
    assert not known.shines(*at, flux, small, 4.0).any()


def test_a_second_track_within_a_wide_object_is_the_object():
    t = np.arange(11.0)
    x, y = 100 + 0.5 * t, 50 - 1.6 * t
    beside = (x - 3, y - 5)  # 5.8 px away all the time, the stars are 3 px wide
    assert mov.stays_inside(*beside, x, y, 3.0, 3.4)
    assert not mov.stays_inside(*beside, x, y, 3.0, 1.0)  # a point of light has no such pieces
    assert not mov.stays_inside(x + t * 2, y, x, y, 3.0, 3.4)  # moves away from it


def test_a_tail_excuses_the_width_but_nothing_else():
    def found(*weak):
        c = Candidate("moving_object", "pattern of numbers", "none", "medium", ["Seen.", *weak], [], "k")
        mov.excuse_width(c)
        return c

    wide = "Weakness: its width is 3.40 times that of the stars where 1.03 is expected."
    assert found(wide).quality == "high" and not any("Weakness" in r for r in found(wide).quality_reasons)
    assert found(wide, "Weakness: its brightness jumps from frame to frame.").quality == "medium"
    assert found("Weakness: its brightness jumps from frame to frame.").quality == "medium"


def real_rows(name):
    import json
    from pathlib import Path

    return json.loads((Path(__file__).with_name("data") / name).read_text("utf8"))


def test_an_object_the_telescope_followed_is_no_sensor_fault():
    """Real places of Eros, which stayed in the middle of the picture for six hours while the stars went by."""
    data = real_rows("eros_followed.json")
    t, sx, sy, x, y = np.array(data["rows"]).T
    sensor, sky = np.column_stack([sx, sy]), np.column_stack([x, y])
    assert res.was_followed(sensor, sky, t, data["width"])
    assert not res.was_followed(sensor, sky, t, 0.3)  # as sharp as a hot pixel
    pixel = np.tile(np.median(sensor, axis=0), (len(t), 1))  # a fault would have kept its pixel, and the guiding would show in the sky
    assert not res.was_followed(pixel, sky + pixel - sensor, t, data["width"])
    assert not res.was_followed(sensor[:10], sky[:10], t[:10], data["width"])  # too few to tell
    defect, width = np.ones(len(t), bool), np.full(len(t), data["width"])
    assert res._followed(defect, sensor, sky, t, width, 4.0).mean() > 0.8
    c = mov.Checks(60, 4, 0.5, 280, 3.9, 4.0, 60, 60, 0.05, 0.05, 1.1, 1.0, False, True, followed=True)
    assert not mov.is_sensor_fixed(c) and mov.grade(c)[0] == Quality.HIGH


def test_turning_glare_goes_and_the_asteroid_stays():
    """Real: 18 pieces of the glare of bright stars, and the asteroid 2009 KO42, in pictures of WASP-43."""
    from jbvbs.engines import faint_movers as faint

    data = real_rows("glare_wasp43.json")
    movers = [faint.Mover(*row, np.ones(3)) for row in data["movers"]]
    stars = np.zeros(len(data["stars"]), SOURCE_DTYPE)
    stars["x"], stars["y"], stars["flux"] = np.array(data["stars"]).T
    left = [m for m, g in zip(movers, faint.turning_glare(movers, stars, data["arc_min"]), strict=True) if not g]
    assert len(left) == 1 and left[0].snr == pytest.approx(12.1, abs=0.1)
    assert not any(faint.turning_glare(movers[:3], stars, data["arc_min"]))  # three alone prove nothing


def test_light_from_a_spot_of_the_sensor():
    from jbvbs.engines import faint_movers as faint

    places = np.column_stack([np.concatenate([np.linspace(0, 18, 20), np.full(20, 20.0)]), np.zeros(40)])  # one drift, then it holds still
    flicker = np.tile([-0.5, 0.5], 20)
    spot = np.where(places[:, 0] == 20, 2.0, 0.5) + flicker
    assert faint.from_a_spot(places, spot, 6.0)
    assert not faint.from_a_spot(places, 2.0 + flicker, 6.0)  # as bright everywhere
    assert not faint.from_a_spot(places * 10, spot, 6.0)  # far too long a way
    assert not faint.from_a_spot(places[:8], spot[:8], 6.0)  # too few to compare
