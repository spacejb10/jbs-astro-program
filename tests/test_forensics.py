"""Arithmetic, limits and the grouping of conditions, on hand-written numbers. No artificial images."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from jbvbs.core.errors import InsufficientData
from jbvbs.core.models import Exposure
from jbvbs.engines import forensics as fx
from jbvbs.imaging import detector
from jbvbs.imaging.types import SOURCE_DTYPE, FrameProducts


def products(eid=1, **kw):
    base = dict(
        exposure_id=eid, plane="mono", scale=1, shape=(100, 200), bkg_median=100.0, bkg_rms=5.0,
        bkg_mesh=np.full((5, 5), 100.0), rms_mesh=np.full((5, 5), 5.0), sources=np.empty(0, SOURCE_DTYPE),
        fwhm_px=3.0, ellipticity=0.1, theta=math.nan, n_saturated_px=0, saturation_adu=math.inf,
    )  # fmt: skip
    return FrameProducts(**{**base, **kw})


def row(eid=1, exposure=None, **kw):
    e = Exposure(path=f"f{eid}.fit", id=eid, jd_utc_mid=2460000.0 + eid / 1440, exposure_s=60.0, **(exposure or {}))
    return fx._Row(e, products(eid, **kw))


def test_limits_work_in_both_directions():
    assert [fx.level_of(v, (1.3, 1.7)) for v in (1.0, 1.3, 2.0)] == [0, 1, 2]
    assert [fx.level_of(v, (0.7, 0.4)) for v in (1.0, 0.7, 0.1)] == [0, 1, 2]
    assert fx.level_of(math.nan, (1, 2)) == 0


def test_background_plane_and_radial_term():
    flat = fx.sky_shape(np.full((5, 5), 100.0), (100, 100))
    assert flat.gradient_pct == pytest.approx(0, abs=1e-9) and flat.corner_pct == 0
    # 100 on average, +10 from left to right edge
    ramp = fx.sky_shape(np.tile(np.array([95, 97.5, 100, 102.5, 105]), (5, 1)), (100, 200))
    assert ramp.gradient_pct == pytest.approx(10) and ramp.direction_deg == pytest.approx(0, abs=1e-6)
    assert ramp.corner_pct == pytest.approx(10) and ramp.radial_pct == pytest.approx(0, abs=1e-6)
    down = fx.sky_shape(np.tile(np.array([95, 97.5, 100, 102.5, 105])[:, None], (1, 5)), (100, 200))
    assert down.direction_deg == pytest.approx(90)  # towards higher row numbers
    assert math.isnan(fx.sky_shape(np.zeros((5, 5)), (100, 100)).gradient_pct)  # no level, no percentage
    assert math.isnan(fx.sky_shape(np.ones((2, 2)), (100, 100)).gradient_pct)


def test_field_offset_is_the_motion_of_the_stars():
    # The transform takes this frame to the reference: +3 there means the stars sit 3 px lower here.
    p = products(scale=2, transform=np.array([[1, 0, 3], [0, 1, -1], [0, 0, 1.0]]))
    assert fx.field_offset(p) == pytest.approx((-6.0, 2.0, 0.0))
    turn = products(transform=np.array([[-1, 0, 199], [0, -1, 99], [0, 0, 1.0]]))
    dx, dy, rotation = fx.field_offset(turn)
    assert (dx, dy) == pytest.approx((0, 0)) and abs(rotation) == pytest.approx(180)
    assert all(math.isnan(v) for v in fx.field_offset(products()))


def test_defect_classes():
    count, snr = np.array([10, 10, 2, 2, 5]), np.array([50.0, 6.0, 30.0, 4.5, 25.0])
    assert fx.classify_bright(count, 10, snr).tolist() == ["hot", "warm", "unstable", "warm", "hot"]
    kinds = fx.classify_dark(np.array([10, 10, 2, 2]), 10, np.array([0.1, 0.8, 0.1, 0.9]))
    assert kinds.tolist() == ["dead", "cold", "unstable", "unstable"]


def test_bad_lines_need_enough_frames():
    assert len(fx.bad_lines(np.zeros((2, 100)), 200)[0]) == 0
    assert len(fx.bad_lines(np.zeros((3, 100)), 200)[0]) == 0


def test_frame_rules_are_relative_to_the_group():
    rows = [row(i, fwhm_px=f, ellipticity=e, bkg_median=b, transform=np.eye(3))
            for i, (f, e, b) in enumerate([(3.0, 0.1, 100), (3.0, 0.1, 100), (3.0, 0.1, 100), (4.2, 0.25, 100), (6.0, 0.7, 400)], 1)]  # fmt: skip
    fx.ForensicsEngine._judge(rows, 1.0, True)
    assert [r.severity for r in rows] == [0, 0, 0, 1, 2]
    assert {k for _, k, _ in rows[3].problems} == {"focus", "elongation"}
    assert {k for _, k, _ in rows[4].problems} == {"focus", "elongation", "sky"}
    alone = row(1, fwhm_px=9.0, bkg_median=900.0)
    fx.ForensicsEngine._judge([alone], 1.0, False)
    assert alone.severity == 0  # nothing to compare with


def test_frames_table_keys():
    r = row(7, scale=2)
    r.add(1, "sky", "bright sky")
    t = r.table()
    assert list(t) == [
        "exposure_id", "file", "jd_utc_mid", "fwhm_px", "ellipticity", "sky_adu", "sky_rms", "n_sources", "saturated_px",
        "gradient_pct", "shift_x_px", "shift_y_px", "rotation_deg", "quality", "problems",
    ]  # fmt: skip
    assert t["fwhm_px"] == 6.0 and t["quality"] == "check" and t["shift_x_px"] is None  # raw pixels, no invented shift


def test_refusals():
    ctx = SimpleNamespace(exposures=[Exposure(path="s.fit", is_stack=True)], params={})
    with pytest.raises(InsufficientData):
        fx.ForensicsEngine().run(ctx)


def test_filters_are_not_different_fields():
    """Three filters of one target make three groups, which says nothing about movement on the sensor."""

    def group(name, ra):
        e = Exposure(f"{name}.fit", width=6000, height=4000, ra_deg=ra, dec_deg=0.0, focal_length_mm=500.0, pixel_size_um=3.76)
        return SimpleNamespace(exposures=[e])

    same = [group("L", 80.0), group("R", 80.01), group("G", 80.0)]
    assert not detector.fields_differ(same)
    assert detector.fields_differ([*same, group("other", 85.0)])
    assert not detector.fields_differ([group("a", None), group("b", 80.0)])  # unknown is not evidence
