"""Formulas and decision rules of the transient module, with explicit numbers. No image is made or searched."""

import math

import numpy as np
import pytest

from jbvbs.core.errors import InsufficientData
from jbvbs.core.models import Dataset, Exposure, Quality
from jbvbs.core.settings import Settings
from jbvbs.engines import transient as tra
from jbvbs.engines.base import AnalysisContext
from jbvbs.engines.registry import get_engine
from jbvbs.imaging.types import FrameGroup


def test_block_chance():
    # 3 of 5 frames, all within a run of 3: 3 possible runs among 10 combinations
    assert tra.block_chance(5, 3, 3) == pytest.approx(0.3)
    assert tra.block_chance(60, 4, 4) == pytest.approx(57 / math.comb(60, 4))
    assert tra.block_chance(5, 3, 5) == 1.0
    assert tra.block_chance(5, 0, 0) == 1.0


def flags(text):
    return np.array([c == "1" for c in text])


def test_time_pattern():
    every = np.ones(12, bool)
    p = tra.time_pattern(flags("000011110000"), every)
    assert p.kind == "present for part" and p.on.tolist() == [4, 5, 6, 7] and len(p.off) == 8
    assert p.chance == pytest.approx(2 * 9 / math.comb(12, 4))
    p = tra.time_pattern(flags("111100001111"), every)
    assert p.kind == "missing for part" and p.off.tolist() == [4, 5, 6, 7] and len(p.on) == 8
    p = tra.time_pattern(flags("000000111111"), every)  # appears and stays
    assert p.kind == "present for part" and p.on.tolist() == [6, 7, 8, 9, 10, 11]
    assert tra.time_pattern(flags("111111111100"), every) is None  # missing twice only
    # frames that could not have shown it carry no information
    assert tra.time_pattern(flags("111111000000"), flags("111111110000")) is None


def test_mean_level():
    mean, err, n = tra.mean_level(np.array([1.0, 3.0, np.nan]), np.array([1.0, 1.0, 1.0]))
    assert (mean, n) == (2.0, 2)
    assert err == pytest.approx(1 / math.sqrt(2) * math.sqrt(2))  # scatter larger than the errors
    assert tra.mean_level(np.array([2.0, 2.0]), np.array([1.0, 1.0]))[1] == pytest.approx(1 / math.sqrt(2))
    assert tra.mean_level(np.array([np.nan]), np.array([1.0]))[2] == 0


def test_isolated():
    x, y = np.array([0.0, 3.0, 50.0]), np.zeros(3)
    assert tra.isolated(x, y, np.array([100.0, 10.0, 5.0]), 5.0, 0.3).tolist() == [True, False, True]
    assert tra.isolated(x[:1], y[:1], np.array([1.0]), 5.0, 0.3).tolist() == [True]


@pytest.mark.parametrize(
    ("flux", "host_a", "host_b", "wings", "width", "verdict"),
    [
        (100, 0, 100, 0, 1.0, "new"),
        (100, 5000, 5100, 0, 1.0, "star residual"),
        (100, 200, 300, 0, 1.0, "brightness change"),
        (100, 200, 300, 0, 2.0, "on extended source"),
        (100, 10, 110, 0, 1.0, "new"),  # ten times fainter before
        (100, 0, 100, 10_000, 1.0, "star residual"),  # in the wings of a bright star
        (100, 0, 100, 1000, 1.0, "new"),
    ],
)
def test_residual_table(flux, host_a, host_b, wings, width, verdict):
    assert tra.judge_residual(flux, host_a, host_b, wings, width) == verdict


@pytest.mark.parametrize(
    ("changes", "quality"),
    [
        ({}, Quality.HIGH),
        ({"snr": 7.0}, Quality.MEDIUM),
        ({"n_on": 0}, Quality.MEDIUM),
        ({"sensor_separable": False}, Quality.MEDIUM),
        ({"moving": True}, Quality.LOW),
        ({"opposite": 1, "same": 3}, Quality.MEDIUM),
        ({"opposite": 5, "same": 2}, Quality.LOW),
        ({"snr": 7.0, "n_on": 1, "weak_night": True}, Quality.LOW),
    ],
)
def test_grades(changes, quality):
    base = dict(snr=20.0, limit=6.0, n_on=8)
    assert tra.grade(tra.Finding(**{**base, **changes}))[0] == quality


class Groups:
    failures: dict = {}
    notes: dict = {}

    def __init__(self, groups):
        self._groups = groups

    def groups(self, exposures):
        return self._groups


@pytest.mark.parametrize(
    "exposures",
    [
        [Exposure(str(i), id=i) for i in range(9)],  # no times
        [Exposure(str(i), id=i, jd_utc_mid=2460000 + i / 1440) for i in range(5)],  # one short night
        [Exposure("stack", id=1, jd_utc_mid=2460000.0, is_stack=True)],
    ],
)
def test_refusals(tmp_path, exposures):
    group = FrameGroup("G", "G", exposures, None, None)
    ctx = AnalysisContext(
        Dataset(1, "d", ""), exposures, Groups([group]), tra.TransientEngine.resolve_params(None), Settings(), None, tmp_path,
        lambda f, m: None, lambda: False,
    )  # fmt: skip
    with pytest.raises(InsufficientData, match="two nights"):
        tra.TransientEngine().run(ctx)
    assert get_engine("transient") is tra.TransientEngine


def test_wording_never_claims_a_discovery():
    texts = " ".join([*tra.ALTERNATIVES, *tra.FOLLOW_UP, tra.TransientEngine.description]).lower()
    assert "discover" not in texts and "confirmed" not in texts


def test_forced_flux_of_a_level_image_is_zero():
    level = np.full((60, 60), 1000.0, np.float32)  # a high sky shows any error of the aperture's area
    flux, _ = tra.forced_flux(level, np.array([30.0, 30.3, 1.0]), np.array([30.0, 29.6, 30.0]), 4.0, 3.0)
    assert flux[:2] == pytest.approx([0, 0], abs=0.05) and np.isnan(flux[2])  # the last is too close to the border


def test_detection_flux():
    # sigma 1 px: peak F / 2 pi, fifth pixel lower by exp(-2.5 / 2)
    assert tra.detection_flux(2.0, 2.3548) == pytest.approx(5 * 2 * 2 * math.pi * math.exp(1.25))


def test_no_source_in_the_frames():
    match = tra.look_in_frames([], {}, 5.0, 5.0, 2.0)
    assert match.n_seen == 0 and not match.moving() and tra._sightings(match, {}) == []
    assert tra._width_ratio(match) == 1.0
