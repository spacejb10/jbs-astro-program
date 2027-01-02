"""Adding up exposures along motions. The maps hold plain number patterns with sums worked out by hand, not a made-up sky."""

import base64
import math

import numpy as np
import pytest

from jbvbs.core.errors import Cancelled
from jbvbs.engines import faint_movers as fm

N = 16
T = np.arange(N) * 4.0 - 30.0  # minutes from the middle


def maps(value=3.0, vx=0.5, vy=-0.25, shape=(80, 90), at=(45, 40), step=1, seen=range(N)):
    """Next to nothing with one number that moves along: its sum over 16 maps is four times itself."""
    weight = np.ones(N)
    unit = fm.unit_for(weight)
    z = []
    for i, t in enumerate(T):
        m = np.where(np.indices(shape).sum(0) % 2, 0.1, -0.1).astype(np.float32)  # exactly 0 would mean "covered"
        if i in seen:
            m[round(at[1] + vy * t) - 1 : round(at[1] + vy * t) + 2, round(at[0] + vx * t) - 1 : round(at[0] + vx * t) + 2] = value
        z.append(fm.whole(m, 1.0, unit))
    return fm.Maps(z, unit, weight, T, step, 2.0)


def test_a_moving_number_is_found_with_its_motion():
    out = fm.search(maps(), 0.1, 1.0)
    assert len(out.movers) == 1
    v = out.movers[0]
    assert (v.x, v.y) == pytest.approx((45, 40), abs=1) and (v.vx, v.vy) == pytest.approx((0.5, -0.25), abs=0.04)
    assert v.snr == pytest.approx(12, abs=0.2) and out.need < 12  # 3 x 16 / sqrt(16)
    assert len(v.each) == N and v.each == pytest.approx(np.full(N, 3.0), abs=0.2)


def test_the_result_is_given_in_pixels_of_the_image():
    v = fm.search(maps(step=2), 0.2, 2.0).movers[0]
    assert (v.x, v.y) == pytest.approx((90, 80), abs=2) and v.speed == pytest.approx(2 * math.hypot(0.5, 0.25), abs=0.08)


def test_what_stands_still_or_is_too_fast_is_not_reported():
    assert not fm.search(maps(vx=0.0, vy=0.0), 0.3, 1.0).movers
    assert not fm.search(maps(vx=0.6, vy=0.0), 0.05, 0.2).movers


def test_a_leftover_of_a_few_exposures_is_not_an_object():
    m = maps(value=4.0, seen=range(10))
    out = fm.search(m, 0.1, 1.0)
    assert not out.movers
    each = np.array([4.0, 4, 4, 4, 0.1, 0.2, -0.1, 0.3, 4, 4, -0.2, 0.1, 0.1, 0.2, -0.3, 0.1])
    assert not fm.steady(m, each)
    assert fm.steady(m, np.tile([1.0, 2.0], 8)) and fm.steady(m, np.linspace(2.2, 1.6, N))
    assert not fm.steady(m, np.where(np.arange(N) < 9, 0.0, 2.0))  # covered most of the time


def test_a_wide_glow_is_not_a_point():
    m = maps()
    flat = fm.Maps([fm.whole(np.full((80, 90), 1.0, np.float32), 1.0, m.unit)] * N, m.unit, m.weight, T, 1, 2.0)
    assert fm.around(flat, 45, 40, 0.1, 0.1) == pytest.approx(4, abs=0.05)
    assert abs(fm.around(m, 45, 40, 0.5, -0.25)) < 0.2


def test_one_exposure_alone_can_not_reach_the_limit():
    image = np.zeros((60, 60), np.float32)
    image[::2] = 1.0  # any pattern with some scatter
    image[30, 30] = 1e6
    ones = np.ones_like(image)
    z = fm.snr_map(image, 0 * ones, ones, np.zeros(image.shape, bool), 2.5)
    assert np.abs(z).max() <= fm.CLIP
    blocked = np.zeros(image.shape, bool)
    blocked[25:35, 25:35] = True
    assert not fm.snr_map(image, 0 * ones, ones, blocked, 2.5)[25:35, 25:35].any()


def test_whole_numbers_never_overflow():
    weight = np.linspace(0.5, 2, 200)
    unit = fm.unit_for(weight)
    top = sum(int(fm.whole(np.array([fm.CLIP], np.float32), w, unit)[0]) for w in weight)
    assert 31000 < top < 32767


def test_the_grid_fits_into_the_memory():
    assert fm.grid_step((3000, 4000), 4.0, 50, 32e9) == 2
    step = fm.grid_step((8000, 12000), 3.0, 200, 1e9)
    assert 8000 * 12000 / step**2 * 400 <= 0.4e9


def test_it_can_be_stopped():
    def stop():
        raise Cancelled()

    with pytest.raises(Cancelled):
        fm.search(maps(), 0.1, 1.0, stop)


def test_the_picture_shows_the_object_in_the_middle():
    m = maps()
    p = fm.picture(m, fm.search(m, 0.1, 1.0).movers[0])
    grey = np.frombuffer(base64.b64decode(p["grey"]), np.uint8).reshape(p["side"], p["side"])
    y, x = np.unravel_index(int(grey.argmax()), grey.shape)
    assert abs(x - 20) <= 2 and abs(y - 20) <= 2 and grey[0, 0] < 80 < grey.max()


def test_it_is_on_unless_switched_off():
    """It was off and hidden among the advanced settings: a night with 14 findings looked empty."""
    from jbvbs.engines.moving import MovingObjectEngine

    assert MovingObjectEngine.resolve_params(None)["deep"] is True
    assert MovingObjectEngine.resolve_params({"deep": False})["deep"] is False


class Context:
    def __init__(self, deep):
        self.params, self.warnings = {"deep": deep}, []

    def warn(self, text):
        self.warnings.append(text)


def fainter(monkeypatch, deep, work):
    from jbvbs.core.models import EngineResult
    from jbvbs.engines.moving import MovingObjectEngine

    monkeypatch.setattr(MovingObjectEngine, "_deep", work)
    ctx, out = Context(deep), EngineResult(candidates=["found before"])
    MovingObjectEngine()._fainter(ctx, None, None, None, None, None, [], "Night", out, [], lambda f, m="": None)
    return ctx, out


def test_the_result_says_when_it_was_left_out(monkeypatch):
    def never(*_):
        raise AssertionError("it is switched off")

    _, out = fainter(monkeypatch, False, never)
    assert len(out.notes) == 1 and "switched off" in out.notes[0] and "fainter" in out.notes[0]


def test_too_little_memory_does_not_cost_the_ordinary_findings(monkeypatch):
    def full(*_):
        raise MemoryError

    ctx, out = fainter(monkeypatch, True, full)
    assert out.candidates == ["found before"] and "memory" in ctx.warnings[0]


def test_stopping_is_not_taken_for_a_lack_of_memory(monkeypatch):
    def stop(*_):
        raise Cancelled()

    with pytest.raises(Cancelled):
        fainter(monkeypatch, True, stop)


def test_what_the_ordinary_search_found_is_not_listed_twice():
    from jbvbs.core.models import Candidate, Category
    from jbvbs.engines.moving import MovingObjectEngine

    v = fm.Mover(100.0, 50.0, 0.5, 0.0, 9.0, np.ones(3))
    # The same path, written down for an hour earlier.
    path = {"jd": 2461000.0, "x": 70.0, "y": 50.0, "vx": 0.5, "vy": 0.0}

    def same(**changes):
        c = Candidate(category=Category.MOVING_OBJECT, title="", method="", quality="low", quality_reasons=[], sightings=[], dedupe_key="", extra={"path_reference_px": path | changes})
        return MovingObjectEngine._same_object(c, v, 2461000.0 + 1 / 24, 3.0)

    assert same() and not same(x=100.0) and not same(vx=-0.5, x=130.0)


def test_the_grid_is_only_coarser_without_memory():
    full = fm.grid_step((8000, 12000), 3.0, 1, math.inf)
    assert full == 2 < fm.grid_step((8000, 12000), 3.0, 200, 1e9)


def test_a_finding_must_be_clearer_than_what_can_not_be_real():
    bright, dark = maps(at=(25, 25)), maps(at=(65, 60), value=-3.0, vx=-0.4, vy=0.3)
    both = [a + b for a, b in zip(bright.z, dark.z, strict=True)]
    before = [z.copy() for z in both]
    out = fm.search(fm.Maps(both, bright.unit, bright.weight, T, 1, 2.0), 0.1, 1.0)
    assert out.control == pytest.approx(12, abs=0.4) and not out.movers and out.weak >= 1
    assert all((a == b).all() for a, b in zip(both, before, strict=True))  # turned back afterwards


def test_paths_that_touch():
    a, b = np.array([0.0, 0, 1, 0]), np.array([20.0, 0, 0, 0])
    assert fm._cross(a, b, 2.0, 60) and not fm._cross(a, b + (0, 10, 0, 0), 2.0, 60)


def test_piece_by_piece_gives_the_same_sums(tmp_path):
    """With little memory the maps lie in a file and are added up in strips."""
    m = maps(at=(45, 40))
    whole, dark, count = fm.scan(m, m.t, 0.1, 1.0, lambda: None, lambda f: None)
    z = fm.shelf(tmp_path / "maps", N, m.z[0].shape)
    for a, b in zip(z, m.z, strict=True):
        a[:] = b
    for strip in (1, 90, 70):  # too few rows for the reach, more than there are, and in between
        n = fm.Maps(z, m.unit, m.weight, T, 1, 2.0, strip)
        rows, low, tried = fm.scan(n, n.t, 0.1, 1.0, lambda: None, lambda f: None)
        assert tried == count and len(rows) and sorted(map(tuple, rows)) == sorted(map(tuple, whole))
        assert sorted(map(tuple, low)) == sorted(map(tuple, dark))


def test_how_much_is_added_up_at_a_time():
    assert fm.strip_rows((1000, 1000), 45, 8e9) == 0
    assert fm.strip_rows((1000, 1000), 100, 1e9) == 0
    assert fm.strip_rows((3000, 1000), 100, 1e9) == 2000
