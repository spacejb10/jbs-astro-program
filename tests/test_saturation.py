"""Where a camera stops counting. Number patterns only, not pictures of anything."""

import numpy as np
import pytest

from jbvbs.ingest.reader import saturation_level

CLIP = 15617  # a DSLR stops here, and not at a round number


def pattern(clipped, above=0, seed_values=60):
    """A low, uneven ground, a ramp up to the limit, and ``clipped`` pixels spread over the four values at the limit."""
    raw = (2000 + np.arange(200_000) % 97).astype(np.uint16)
    raw[:seed_values] = np.linspace(4000, 15000, seed_values)
    raw[1000 : 1000 + clipped] = CLIP - np.arange(clipped) % 4
    raw[90_000 : 90_000 + above] = CLIP + 1 + np.arange(above) % 2
    return raw.reshape(400, 500)


@pytest.mark.parametrize("above", [0, 1, 2, 7, 12])
def test_a_few_pixels_above_the_limit_do_not_hide_it(above):
    level = saturation_level(pattern(3000, above), {})
    assert 0.98 * CLIP < level < CLIP - 3


def test_the_top_of_an_unclipped_peak_is_no_limit():
    # A round peak has as many pixels in the highest hundredth as in the one below it.
    y, x = np.mgrid[-200:200, -250:250]
    peak = (2000 + 11000 * np.exp(-(x**2 + y**2) / (2 * 40.0**2))).astype(np.uint16) + ((x + y) % 2).astype(np.uint16)
    assert saturation_level(peak, {}) > 60000


def test_an_even_ground_is_no_limit():
    raw = (2048 + np.arange(200_000) % 9).astype(np.uint16).reshape(400, 500)
    assert saturation_level(raw, {}) > 60000
