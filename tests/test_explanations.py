"""The list of ordinary causes. The numbers are worked by hand, not observations; no light curve is simulated."""

import json

import numpy as np
import pytest
from test_transit import clean
from test_variable import unmeasured_set

from jbvbs.photometry import explanations as ex
from jbvbs.photometry import transit_model as tm
from jbvbs.photometry.explanations import Cause, Concerns, Surroundings
from jbvbs.photometry.variability import Correlation, SplitCheck

STAR = Surroundings(hot_points=0, border_px=300.0, peak_share=0.4, full_scale_known=True)
ALL_LEFT = {name: 0.97 for name in ex.QUANTITY}


def by_cause(rows):
    assert [r["cause"] for r in rows] == [str(c) for c in Cause]  # every cause once, always in the same order
    assert all(r["result"] in ("unlikely", "possible", "not_tested") and len(r["why"]) > 10 for r in rows)
    json.dumps(rows)
    return {Cause(r["cause"]): (r["result"], r["why"]) for r in rows}


def transit(star=STAR, **changes):
    c = clean(**{"nuisance": ALL_LEFT, "transparency_drop": 0.004, **changes})
    return by_cause(ex.transit_checks(c, tm.judge(c).concerns, star))


def test_a_clean_single_dip_still_cannot_exclude_a_binary():
    rows = transit()
    result, why = rows.pop(Cause.BINARY)
    assert result == "not_tested" and "only one dip" in why.lower()
    assert {r for r, _ in rows.values()} == {"unlikely"}
    assert (
        "-0.4%" in rows[Cause.CLOUD][1]
        and "97%" in rows[Cause.FOCUS][1]
        and "300 pixels" in rows[Cause.BORDER][1]
    )


def test_binary_is_unlikely_only_after_both_comparisons():
    assert transit(events=4, odd_even_sigma=0.5, secondary_sigma=0.2)[Cause.BINARY][0] == "unlikely"
    assert transit(events=4, odd_even_sigma=0.5)[Cause.BINARY][0] == "not_tested"
    assert (
        transit(events=4, odd_even_sigma=0.5, secondary_sigma=0.2, ingress=None)[Cause.BINARY][0]
        == "not_tested"
    )
    assert "4.0 sigma" in transit(events=4, odd_even_sigma=4.0, secondary_sigma=0.2)[Cause.BINARY][1]


@pytest.mark.parametrize(
    ("changes", "cause", "number"),
    [
        ({"others_dipping": 9}, Cause.CLOUD, "9 of 100"),
        ({"transparency_drop": 0.2}, Cause.CLOUD, "20%"),
        ({"nuisance": {"sky brightness": 0.6}}, Cause.SKY, "60%"),
        ({"nuisance": {"airmass": 0.3}}, Cause.AIRMASS, "30%"),
        ({"nuisance": {"star width (FWHM)": -0.1}}, Cause.FOCUS, "0%"),
        ({"nuisance": {"y position on the sensor": 0.7}}, Cause.TRACKING, "70%"),
        ({"half_depths": (0.002, 0.012)}, Cause.COMPARISON, "0.20%"),
        ({"flip_near_edge": True}, Cause.FLIP, "meridian flip"),
        ({"saturated": True}, Cause.SATURATION, "saturated"),
        ({"near_border": True, "border_px": 12.0}, Cause.BORDER, "12 pixels"),
        ({"blended": True}, Cause.BLEND, "neighbouring"),
        ({"bumps_as_strong": 3, "dips_as_strong": 4}, Cause.NOISE, "3 stars"),
        ({"depth": 0.04, "half_depths": (0.04, 0.04)}, Cause.BINARY, "4.0%"),
        ({"ingress": 0.5, "ingress_err": None}, Cause.BINARY, "V-shaped"),
        ({"n_after": 2}, Cause.COVERAGE, "only 2 exposures"),
        ({"gap_at_edge": True}, Cause.COVERAGE, "gap"),
    ],
)
def test_a_failed_test_makes_its_cause_possible(changes, cause, number):
    rows = transit(**changes)
    assert rows[cause][0] == "possible" and number.lower() in rows[cause][1].lower()


def test_missing_measurements_are_never_called_unlikely():
    unknown = Surroundings()
    rows = transit(unknown, nuisance={}, transparency_drop=None, half_depths=None)
    for cause in (Cause.CLOUD, Cause.SKY, Cause.AIRMASS, Cause.COMPARISON, Cause.TRACKING, Cause.FOCUS, Cause.DEFECT,
                  Cause.SATURATION, Cause.BORDER, Cause.BINARY):  # fmt: skip
        assert rows[cause][0] == "not_tested", cause


def test_reasons_of_the_rating_are_unchanged_by_the_list():
    v = tm.judge(clean(half_depths=None, saturated=True))
    assert v.severe == v.concerns.severe == ["the star is saturated in some exposures"]
    assert v.minor == ["there are too few comparison stars to repeat the measurement with separate halves"]


def variable(concerns=None, star=STAR, **changes):
    values = dict(correlations=[Correlation(n, 0.1, 0.5, 40) for n in ex.QUANTITY], split=SplitCheck(1.0, 0.9, 0.2),
                  within=None, runs=1, flips=0, n=40, hours=3.0, chance=1e-9, limit=1e-4, fades=0.02, brightens=0.02)  # fmt: skip
    return by_cause(ex.variable_checks(concerns or Concerns(), star, **{**values, **changes}))


def test_variable_star_list():
    rows = variable()
    assert rows.pop(Cause.BINARY)[0] == "not_tested"
    assert {r for r, _ in rows.values()} == {"unlikely"}
    assert variable(fades=0.09, brightens=0.01)[Cause.BINARY][0] == "possible"
    assert variable(correlations=[])[Cause.AIRMASS][0] == "not_tested"
    # 0.6 with a chance of 2 % passes the limit of the test, but is no evidence against airmass
    assert variable(correlations=[Correlation("airmass", 0.6, 0.02, 40)])[Cause.AIRMASS][0] == "not_tested"
    assert variable(star=Surroundings(hot_points=3))[Cause.DEFECT][0] == "possible"
    against = Concerns()
    against.add(Cause.AIRMASS, "brightness follows airmass (+0.95)", severe=True)
    against.missing(Cause.FLIP, "the effect of the meridian flip could not be separated")
    rows = variable(against, flips=1)
    assert (
        rows[Cause.AIRMASS] == ("possible", "Brightness follows airmass (+0.95).")
        and rows[Cause.FLIP][0] == "not_tested"
    )
    assert len(against.severe) == len(against.minor) == 1


def test_surroundings():
    phot = unmeasured_set()
    x, y = np.array([5.0, 9.0, np.nan]), np.array([50.0, 40.0, 1.0])
    s = ex.surroundings(phot, 0, np.ones(3, bool), x, y, (100, 60), None, False)
    assert (
        s.border_px == 5.0 and s.hot_points is None
    )  # nothing in the notes says that hot pixels were looked for
    phot.notes.append(f"12 {ex.HOT_PIXELS_FOUND}. 1 of 2 stars had one.")
    assert ex.surroundings(phot, 0, np.ones(3, bool), x, y, (0, 0), None, False) == Surroundings(
        0, None, None, False
    )


def test_the_correction_is_described():
    phot = unmeasured_set()
    phot.comp_weight = np.array([0.5, 0.5])
    text = ex.describe_correction(phot, 0)
    assert "1 comparison stars" in text and "2 x 2 raw pixels" in text and "raw_flux" in text
