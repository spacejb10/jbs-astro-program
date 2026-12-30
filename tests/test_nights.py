"""Joining nights. The numbers are small hand-worked examples of the arithmetic, not observations.

On real data: the WASP-12 night cut in two halves was put back with the right step for 135 stars (worst error 0.03 %).
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from jbvbs.core.models import LightCurve
from jbvbs.imaging.types import PhotometrySet
from jbvbs.photometry import nights


def measured(levels, day=0.0, first_id=1, n=6, filter="V", **changes):
    """Stars in a row 36 arcsec apart whose light is exactly ``levels`` in every exposure. All but the first compare."""
    m = len(levels)
    frame = np.ones(n)
    flux = np.tile(np.array(levels, float)[:, None], (1, n))
    s = PhotometrySet(
        group_key="G1", plane="G", scale=1, filter=filter, reference_id=first_id, exposure_ids=np.arange(first_id, first_id + n),
        jd_utc_mid=2460000.5 + day + np.arange(n) / 100, bjd_tdb=frame * np.nan, time_note="note", exptime=frame, airmass=frame,
        fwhm=frame, sky=frame, zero_point=frame, zero_point_err=frame, dx=frame, dy=frame, star_ids=np.arange(m),
        x_ref=np.arange(m) * 10.0, y_ref=np.arange(m) * 10.0, ra=100 + np.arange(m) * 0.01, dec=np.zeros(m), flux=flux,
        flux_err=flux * 0.01, flags=np.zeros((m, n), int), rel_flux=np.ones((m, n)), rel_flux_err=np.full((m, n), 0.01),
        comp_weight=np.array([0.0] + [1.0] * (m - 1)), rms=np.full(m, 0.01), expected_rms=np.full(m, 0.01), aperture_px=frame,
    )  # fmt: skip
    return replace(s, **changes)


def curve(ids, days, flux, **changes):
    n = len(ids)
    return LightCurve("G1:star0", "Star 0", list(ids), [2460000.5 + d for d in days], list(flux), [0.01] * n, [0] * n, **changes)


def test_a_fading_star_is_seen_although_each_night_is_relative_to_itself():
    a = measured([1000, 500, 600, 700, 800])
    b = measured([450, 250, 300, 350, 400], day=3)  # half the light through thin cloud, and the star itself lost 10 % more
    t = nights.tie(a, 0, b, 0)
    assert t.ratio == pytest.approx(0.9) and t.n_stars == 4 and t.error == pytest.approx(0)


def test_no_tie_with_too_few_or_disagreeing_comparison_stars():
    a = measured([1000, 500, 600])
    assert nights.tie(a, 0, a, 0) is None
    a, b = measured([1000, 500, 600, 700, 800]), measured([1000, 300, 600, 1000, 800])
    assert nights.tie(a, 0, b, 0) is None


def test_the_star_is_found_by_its_place():
    s = measured([1, 2, 3])
    assert nights.find_star(s, 100.01, 0.0005) == 1
    assert nights.find_star(s, 100.005, 0.0) is None
    assert nights.find_star(replace(s, ra=np.array([359.9999, 10, 20.0])), 0.0001, 0.0) == 0  # across RA 0
    close = replace(s, ra=np.array([100.0003, 99.9997, 101]))
    assert nights.find_star(close, 100.0, 0.0) is None  # two stars equally near: no guess
    assert nights.find_star(replace(s, ra=np.full(3, np.nan)), 100, 0) is None


def test_points_are_joined_in_order_of_time_and_gaps_stay():
    later, earlier = curve([1, 2], [5, 5.1], [1.0, None], highlighted=[0]), curve([8, 9], [0, 0.1], [1.0, 1.02], highlighted=[1])
    j = nights.join(later, [(earlier, nights.Tie(0.5, 0.0, 9))])
    assert j.exposure_ids == [8, 9, 1, 2] and j.rel_flux == [0.5, 0.51, 1.0, None]
    assert j.rel_flux_err == [0.005, 0.005, 0.01, 0.01] and j.highlighted == [1, 2]
    assert nights.count_nights(j.jd_utc_mid) == 2
    assert nights.join(later, [(earlier, None)]).rel_flux[:2] == [1.0, 1.02]


def test_filters_are_not_mixed():
    a = measured([1, 2])
    assert nights.same_light(a, measured([1, 2], filter="v"))
    assert not nights.same_light(a, measured([1, 2], filter="R"))
    assert not nights.same_light(a, replace(a, plane="R"))


def test_repeated_dips_give_an_upper_value_only():
    def dip(day, depth=0.015):
        return nights.NightDip(2460000 + day, None, depth, "TRN-1", "a")

    assert nights.possible_periods([dip(1)]) == ""
    text = nights.possible_periods([dip(9.8229), dip(1), dip(5)])
    assert "3 nights" in text and "4.0000 days" in text and "whole fraction" in text
    assert "speaks against" in nights.possible_periods([dip(1), dip(4, 0.03)])


def test_looking_through_the_datasets(tmp_path):
    sets = {1: measured([1000, 500, 600, 700, 800]), 2: measured([900, 500, 600, 700, 800], day=3, first_id=11),
            3: measured([900, 500, 600, 700, 800], day=3, first_id=21), 4: measured([1, 2], day=9, first_id=31, filter="R")}  # fmt: skip
    for k, s in sets.items():
        s.save(tmp_path / f"{k}.npz")

    class Shelf:
        def datasets(self):
            return [SimpleNamespace(id=k, name=f"night {k}") for k in sets]

        def photometry_sets(self, ds):
            return [("G1", tmp_path / f"{ds}.npz")]

        def exposures(self, ds):
            twin = 2 if ds == 3 else ds  # the third dataset holds the same exposures as the second
            return [SimpleNamespace(id=int(i), content_id=f"{twin}-{n}", site_lat_deg=None, site_lon_deg=None, site_elev_m=None)
                    for n, i in enumerate(sets[ds].exposure_ids)]  # fmt: skip

        def candidates(self, ds):
            return []

    base = curve(range(1, 7), np.arange(6) / 100, [1.0] * 6, ra_deg=100.0, dec_deg=0.0)
    from jbvbs.core.settings import Settings

    j = nights.look_for_nights(Shelf(), 1, base, Settings())
    assert j.nights == 2 and j.sets == ["night 1", "night 2"] and len(j.curve.jd_utc_mid) == 12
    assert j.curve.rel_flux[-1] == pytest.approx(0.9)
    assert "another filter" in " ".join(j.text)
    assert "Find sky positions" in nights.look_for_nights(Shelf(), 1, replace(base, ra_deg=None), Settings())
    alone = Shelf()
    alone.datasets = lambda: [SimpleNamespace(id=1, name="night 1")]
    assert "No other night" in nights.look_for_nights(alone, 1, base, Settings())
