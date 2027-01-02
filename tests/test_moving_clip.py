"""The moving picture of a found object. Places and averages worked out by hand on number patterns, not a made-up sky."""

import numpy as np
import pytest

from jbvbs.core.errors import InsufficientData
from jbvbs.core.models import Candidate, Category, Measurement, Sighting
from jbvbs.imaging import moving_clip as mc
from jbvbs.ui import moving_clip as page
from jbvbs.ui import names


def test_how_the_exposures_are_shared_out():
    assert mc.share_out(12, 20.0) == (1, list(range(12)))
    assert mc.share_out(12, None)[0] == 1
    each, starts = mc.share_out(45, 2.3)  # (5 / 2.3)^2 = 4.7
    assert each == 5 and starts[0] == 0 and starts[-1] == 40 and len(starts) == 17
    assert mc.share_out(45, 4.2)[0] == mc.ENOUGH  # hot pixels can be left out
    each, starts = mc.share_out(200, 20.0)
    assert each == 5 and len(starts) <= mc.MOST
    each, starts = mc.share_out(10, 0.5)
    assert each == 5 and starts[-1] == 5 and len(starts) >= mc.FEWEST


def test_a_number_lands_where_the_alignment_puts_it():
    raw = np.zeros((60, 80), np.uint16)
    raw[29:32, 49:52] = 400  # as wide as a star
    raw[30, 50] = 1000
    shift = np.array([[1.0, 0, 7], [0, 1, -4], [0, 0, 1]])  # reference -> raw: x + 7, y - 4
    out = mc.cut(raw, False, shift, 33.5, 24.5, 1.0, 20)  # the first picture pixel is at x 34, y 25 of the reference
    assert np.unravel_index(int(np.nanargmax(out)), out.shape) == (34 - 25, 43 - 34) and out[9, 9] == pytest.approx(1000)


def test_a_lone_bright_pixel_is_filled_in_and_a_wide_spot_is_not():
    raw = np.where(np.indices((20, 20)).sum(0) % 2, 101, 99).astype(np.uint16)
    raw[5, 5] = 5000
    raw[12:15, 12:15] = 2000
    raw[13, 13] = 5000
    out = mc.without_lone(raw, 1)
    assert out[5, 5] < 102 and out[13, 13] == 5000 and out[12, 12] == 2000 and out[4, 5] == raw[4, 5]
    assert mc.without_lone(raw, 2)[5, 5] < 102


def test_colour_pixels_are_joined_to_whole_cells():
    raw = np.tile(np.array([[10, 20], [20, 50]], np.uint16), (30, 30))
    out = mc.cut(raw, True, np.eye(3), 10, 10, 1.0, 20)
    assert np.allclose(out, 25)


def test_outside_the_exposure_is_nothing():
    assert np.isnan(mc.cut(np.zeros((60, 80), np.uint16), False, np.eye(3), 500, 500, 1.0, 20)).all()


def test_a_value_seen_once_is_left_out_of_the_average_and_one_seen_twice_is_not():
    pattern = np.where(np.indices((9, 9)).sum(0) % 2, 1.0, -1.0).astype(np.float32)
    cuts = [pattern.copy() for _ in range(5)]
    cuts[2][4, 4] = 500  # a hot pixel
    cuts[1][2, 2] = cuts[2][2, 2] = 500
    out = mc.average(cuts)
    assert out[4, 4] == pytest.approx(pattern[4, 4]) and out[2, 2] == pytest.approx((1000 + 3 * pattern[2, 2]) / 5)
    assert mc.average(cuts[:3])[4, 4] > 100  # too few to tell


def test_without_the_alignment_it_says_what_to_do():
    s = [Sighting(exposure_id=i, x=1.0, y=1.0, jd_utc_mid=2460000.0 + i) for i in range(5)]
    with pytest.raises(InsufficientData, match="Run Asteroids and comets again"):
        mc.make([], s, {}, lambda: True)


def candidate(*found):
    c = Candidate(Category.MOVING_OBJECT, "Possible moving object", "test", "low", [], [], "test")
    c.measurements = [Measurement("Speed", 0.6512, "arcsec/min")]
    c.measurements += [Measurement(f"Separation from {n}", 2.0, "arcsec", note="SkyBoT, seen from the Earth's centre.") for n in found]
    return c


def test_the_name_is_given_only_when_one_known_object_fits():
    assert names.asteroid_name(candidate()) == "" and page.headline(candidate()) == "Possible moving object, 0.651 arcsec/min"
    assert page.headline(candidate("Ceres")) == "Ceres (possible match), 0.651 arcsec/min"
    assert names.display_title(candidate("Ceres")) == "Ceres (possible match)"
    assert names.asteroid_name(candidate("Ceres", "Vesta")) == ""
