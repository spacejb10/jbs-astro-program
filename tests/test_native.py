"""The C loops must give what their numpy twins give. The arrays are plain numbers, not pictures of anything."""

import ctypes

import numpy as np
import pytest
import sep
from scipy.ndimage import gaussian_filter

from jbvbs import native
from jbvbs.core import threads
from jbvbs.engines import faint_movers
from jbvbs.imaging import master, warp
from jbvbs.native import stars
from jbvbs.photometry import measure

pytestmark = pytest.mark.skipif(native.lib is None, reason="the C library is not built")
RNG = np.random.default_rng(5)


def twice(monkeypatch, work):
    fast = work()
    monkeypatch.setattr(native, "lib", None)
    return fast, work()


def numbers(shape=(90, 110)):
    a = RNG.normal(1000, 30, shape).astype(np.float32)
    a[RNG.random(shape) < 0.01] = np.nan
    a[RNG.random(shape) < 0.01] = 60000
    return a


@pytest.mark.parametrize("angle, dx, dy", [(0, 0, 0), (0, 3, -2), (0.3, 0.25, 7.5), (180, 100, 80)])
def test_resampling(monkeypatch, angle, dx, dy):
    a, c, s = numbers(), np.cos(np.radians(angle)), np.sin(np.radians(angle))
    T = np.array([[c, -s, dx], [s, c, dy], [0, 0, 1]])
    fast, slow = twice(monkeypatch, lambda: warp.warp_to_reference(a, T, (95, 100)))
    np.testing.assert_array_equal(np.isnan(fast), np.isnan(slow))
    np.testing.assert_allclose(fast, slow, rtol=1e-6)


def test_running_sums(monkeypatch):
    frames = [numbers() for _ in range(9)]

    def work():
        first, second = master.RunningStats((90, 110)), master.RunningStats((90, 110))
        for total, others in ((first, None), (second, first)):
            for f in frames:
                for rows in master.bands(90):
                    master.add_frame(total, rows, f[rows], others, 30.0)
        return first, second

    for fast, slow in zip(*twice(monkeypatch, work), strict=True):
        np.testing.assert_array_equal(fast.count, slow.count)
        np.testing.assert_array_equal(fast.mean, slow.mean)
        np.testing.assert_array_equal(fast.m2, slow.m2)
    assert slow.count.min() < 9  # something was rejected


@pytest.mark.parametrize("step", [0, 16])  # 16: coarse values, whose typical deviation can be exactly zero
def test_measuring(monkeypatch, step):
    a = numbers()
    if step:
        a = np.rint(a / step) * np.float32(step)
    x, y = RNG.uniform(-3, 113, 60), RNG.uniform(-3, 93, 60)
    marked = RNG.random(a.shape) < 0.002

    def work():
        return measure.measure_frame(a, marked, x, y, 3.0, 1.0, 0.0, RNG_SHIFT)

    fast, slow = twice(monkeypatch, work)
    np.testing.assert_array_equal(fast.flags, slow.flags)
    np.testing.assert_allclose(fast.flux, slow.flux, rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(fast.err, slow.err, rtol=1e-9)


RNG_SHIFT = RNG.uniform(0.2, 1.5, 60)


def test_threads_pass_errors_on_and_keep_the_order():
    assert threads.each(lambda i: i * i, range(50)) == [i * i for i in range(50)]
    assert threads.each(lambda i: threads.each(lambda j: i + j, range(3)), range(9))[8] == [8, 9, 10]  # no deadlock
    with pytest.raises(ZeroDivisionError):
        threads.each(lambda i: 1 // (i - 3), range(9))


def lumps():
    """Smoothed random numbers: they have peaks that touch, which is what the search has to take apart."""
    a = gaussian_filter(RNG.normal(0, 1, (300, 260)), 2.0).astype(np.float32)
    noise = np.full(a.shape, 0.05, np.float32)
    noise[:, 100:120] *= 1.5
    noise[40:44, 40:44] = 0.0  # a pixel without noise must count for nothing, in both
    return a, noise, RNG.random(a.shape) < 0.001


@pytest.mark.parametrize("masked", [False, True])
def test_star_finder_is_that_of_sep(masked):
    a, noise, mask = lumps()
    mask = mask if masked else None
    ctypes.CDLL("ucrtbase").srand(1)  # SEP's module goes on from the last image; ours starts afresh every time
    theirs = sep.extract(a, 1.5, err=noise, mask=mask, minarea=5)
    ours = stars.extract(a, 1.5, noise, mask, 5)
    assert len(ours) > 50
    for name in ours.dtype.names:
        np.testing.assert_array_equal(ours[name], theirs[name], err_msg=name)
        assert ours[name].dtype == theirs[name].dtype or name == "flag"
    np.testing.assert_array_equal(ours, stars.extract(a, 1.5, noise, mask, 5))

    x, y, size = theirs["x"], theirs["y"], theirs["a"]
    r_max = np.clip(6 * size, 4, 40)
    pairs = [
        (stars.flux_radius(a, x, y, r_max, 0.5, mask, 5), sep.flux_radius(a, x, y, r_max, 0.5, mask=mask, subpix=5)),
        (stars.winpos(a, x, y, size, mask), sep.winpos(a, x, y, size, mask=mask)),
        (stars.sum_circle(a, x, y, 4.0, noise, mask, 1.3), sep.sum_circle(a, x, y, 4.0, err=noise, mask=mask, gain=1.3)),
        (stars.sum_circle(a, x, y, 4.0, subpix=0), sep.sum_circle(a, x, y, 4.0, subpix=0)),
    ]
    for mine, its in pairs:
        for u, v in zip(mine, its, strict=True):
            np.testing.assert_allclose(u, v, rtol=1e-9, atol=1e-9)


def test_star_finder_says_what_is_wrong_like_sep():
    a, noise, _ = lumps()
    before = sep.get_extract_pixstack()
    sep.set_extract_pixstack(100)
    try:
        with pytest.raises(Exception) as theirs:
            sep.extract(a, 0.5, err=noise)
        with pytest.raises(Exception) as ours:
            stars.extract(a, 0.5, noise, None, 5)
    finally:
        sep.set_extract_pixstack(before)
    assert "pixel buffer full" in str(theirs.value) and "pixel buffer full" in str(ours.value)


@pytest.mark.parametrize("limit", [60, 150, 30000])
def test_shifted_sums(monkeypatch, limit):
    images = [RNG.integers(-60, 60, (40, 55)).astype(np.int16) for _ in range(7)]
    dx, dy = [0, 3, -4, 54, 55, -60, 1], [0, -2, 5, 0, 1, 2, 39]  # the last ones hardly or never overlap
    (y, x, v), (y2, x2, v2) = twice(monkeypatch, lambda: faint_movers._peaks(images, dx, dy, limit, [5]))
    for a, b in ((y, y2), (x, x2), (v, v2)):
        np.testing.assert_array_equal(a, b)
    assert (len(x) > 5) == (limit < 30000)
    assert limit == 30000 or ((v > 0).any() and (v < 0).any())


def test_values_along_a_path(monkeypatch):
    z = [RNG.integers(-60, 60, (40, 55)).astype(np.int16) for _ in range(50)]
    m = faint_movers.Maps(z, 0.1, RNG.uniform(0.5, 1, 50), np.linspace(-40, 40, 50), 1, 2.0)
    for path in ((20.3, 15.7, 0.3, -0.2), (3.0, 4.0, 1.5, 1.0), (200.0, 15.0, 0.1, 0.1)):  # inside, leaving, never there
        fast, slow = twice(monkeypatch, lambda path=path: m.series(*path))
        np.testing.assert_array_equal(fast, slow)
        monkeypatch.undo()


@pytest.mark.parametrize("wait", [False, True])
def test_reading_ahead_keeps_the_order_and_passes_errors_on(wait):
    assert list(threads.ahead(lambda i: i * i, 5, wait)) == [0, 1, 4, 9, 16]
    assert list(threads.ahead(lambda i: i, 0, wait)) == []
    got = []
    with pytest.raises(ZeroDivisionError):
        for v in threads.ahead(lambda i: 1 / (2 - i), 5, wait):
            got.append(v)
    assert got == [0.5, 1.0]
