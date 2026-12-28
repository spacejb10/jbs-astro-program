"""Index arithmetic of the hot-pixel check. Plain numbers only, no images."""

import numpy as np

from jbvbs.imaging.detector import PIXEL_DTYPE
from jbvbs.photometry.hotpixels import HotPixels, in_plane, light_in_apertures, typical_excess


def rows(*pairs):
    out = np.zeros(len(pairs), PIXEL_DTYPE)
    out["index"], out["excess"] = zip(*pairs, strict=True)
    return out


def test_only_green_pixels_reach_the_green_plane():
    # Width 6, RGGB. Raw (x, y): (0,0) red, (1,0) green, (2,1) green, (3,1) blue.
    hot = in_plane(np.array([0, 1, 8, 9]), np.array([10.0, 20.0, 30.0, 40.0]), 6, 4, "RGGB", "G")
    assert hot.x.tolist() == [0, 1] and hot.y.tolist() == [0, 0]
    assert hot.excess.tolist() == [10, 15]


def test_mono_positions_are_unchanged():
    hot = in_plane(np.array([13]), np.array([5.0]), 6, 4, None, "mono")
    assert (hot.x[0], hot.y[0], hot.excess[0]) == (1, 2, 5)


def test_light_is_summed_within_each_radius():
    hot = HotPixels(np.array([10.0, 13.0, 50.0]), np.array([10.0, 10.0, 50.0]), np.array([1.0, 2.0, 4.0]))
    got = light_in_apertures(hot, np.array([10.0, np.nan, 90.0]), np.array([10.0, 5.0, 90.0]), np.array([1.0, 3.0]))
    assert got.tolist() == [[1, 0, 0], [3, 0, 0]]


def test_single_hot_pixel_and_none():
    one = HotPixels(np.array([1.0]), np.array([1.0]), np.array([7.0]))
    assert light_in_apertures(one, np.array([1.0]), np.array([1.0]), np.array([2.0])).tolist() == [[7]]
    none = HotPixels(np.empty(0), np.empty(0), np.empty(0))
    assert light_in_apertures(none, np.array([1.0]), np.array([1.0]), np.array([2.0])).tolist() == [[0]]


def test_typical_excess_is_the_median_of_repeating_pixels():
    lists = [rows((3, 1.0), (7, 9.0)), rows((3, 5.0)), rows((3, 2.0), (8, 1.0)), rows((3, 4.0), (7, 1.0))]
    pixel, excess = typical_excess(np.array([3, 7]), lists, 3)
    assert pixel.tolist() == [3] and excess.tolist() == [3.0]
    assert len(typical_excess(np.array([], int), lists, 1)[0]) == 0
