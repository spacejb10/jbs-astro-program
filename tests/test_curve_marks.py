"""What the light-curve graph marks. The curves are plain numbers, not measurements of anything."""

from jbvbs.core.models import LightCurve
from jbvbs.imaging.types import PhotFlag
from jbvbs.reporting import curves as cv


def curve(values, highlighted=(), flags=None):
    n = len(values)
    return LightCurve(key="k", label="Number row", exposure_ids=list(range(n)), jd_utc_mid=[float(i) for i in range(n)], rel_flux=list(values),
                      rel_flux_err=[0.1] * n, flags=list(flags or [0] * n), highlighted=list(highlighted))  # fmt: skip


def test_a_few_odd_points_are_marked():
    assert cv.points(curve([1.0] * 28 + [5.0, 6.0], [28, 29])).unusual.sum() == 2
    assert cv.odd_points(curve([1.0, 1.0, 1.0, 9.0], [3])) == {3}


def test_two_levels_are_a_change_and_not_many_odd_points():
    lc = curve([2.0] * 12 + [1.0] * 18, range(12))
    assert cv.odd_points(lc) == set() and not cv.points(lc).unusual.any()


def test_missing_points_say_why():
    lost = int(PhotFlag.NOT_REGISTERED)
    assert cv.missing_text([curve([1.0, 2.0])]) == ""
    assert cv.missing_text([curve([1.0, None, None], flags=[0, lost, lost])]).endswith("They could not be aligned with the others.")
    assert "2 exposures" in cv.missing_text([curve([1.0, None, None], flags=[0, lost, 64])])
